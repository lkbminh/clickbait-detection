"""
Fine-tuned pretrained transformer (RoBERTa) on titles.

    title -> RoBERTa tokenizer (subword pieces, case kept)
          -> pretrained roberta-base (12 layers) -> vector of the <s> token
          -> classification head (new) -> softmax = [p(not clickbait), p(clickbait)]

RoBERTa is used rather than BERT because it is case-sensitive (ALL CAPS is a
clickbait signal), its byte-level tokenizer keeps emojis, and it was
pretrained on web text closer to YouTube titles.

fit(train, val):
    1. Load the pretrained model with a new, random classification head.
    2. Fine-tune all weights for `epochs` epochs with a small learning rate
       (linear warmup over the first 10% of steps, then linear decay).
    3. After each epoch, measure the loss on the validation part; keep the
       weights of the best epoch.
About 1.5 minutes per fold for roberta-base on an RTX 3060 Ti.
Run name: the Hugging Face model name (roberta-base). Saved in Hugging Face
format (config.json, model.safetensors, tokenizer files, about 500 MB) plus
predict_config.json.
"""

import json
import os
import time
from functools import lru_cache
from pathlib import Path

# transformers 5 asks the Hugging Face Hub for optimised GPU kernels every
# time the model switches between train() and eval(). Over 5 folds that hits
# the Hub's rate limit (HTTP 429) and crashes the run. The kernels only speed
# up the activation function, so switching them off doesn't change results.
os.environ.setdefault("USE_HUB_KERNELS", "NO")

import numpy as np
import torch
import torch.nn.functional as F
from huggingface_hub import snapshot_download
from torch.utils.data import DataLoader, TensorDataset
from transformers import (AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup,
                          set_seed)
from transformers.utils import logging as hf_logging

from models.base import BaseModel, fixed_epochs
from utils.data import LABEL, TEXT

hf_logging.set_verbosity_error()   # hide the expected "newly initialized classifier" load report
hf_logging.disable_progress_bar()   # no "Loading weights" bar every time a fold's model is loaded


@lru_cache(maxsize=4)
def local_model_path(model_name):
    """Download (or find in the cache) the pretrained files once; every fold then
    loads from that local folder and makes no Hub requests. Only the files
    PyTorch needs (the repo also holds TensorFlow/Flax/ONNX weights)."""
    needed = ["*.json", "*.txt", "*.model", "*.safetensors"]
    try:
        return snapshot_download(model_name, allow_patterns=needed, local_files_only=True)
    except Exception:   # not in the cache yet: download it
        return snapshot_download(model_name, allow_patterns=needed)


def make_loader(tok, texts, labels, max_len, batch_size, shuffle):
    """Tokenize all titles at once. RoBERTa gets the cleaned title as is: no lowercasing, no <caps> token."""
    enc = tok(list(texts), truncation=True, max_length=max_len, padding=True, return_tensors="pt")
    ds = TensorDataset(enc["input_ids"], enc["attention_mask"], torch.tensor(np.asarray(labels), dtype=torch.long))
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)


def run_epoch(net, loader, device, use_bf16, optimizer=None, scheduler=None):
    """One pass over a loader. Trains when an optimizer is given. Returns the mean loss and p(clickbait)."""
    train = optimizer is not None
    net.train(train)
    total, n, probs = 0.0, 0, []
    for ids, mask, y in loader:
        ids, mask, y = ids.to(device), mask.to(device), y.to(device)
        with torch.set_grad_enabled(train), torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
            logits = net(input_ids=ids, attention_mask=mask).logits
        logits = logits.float()
        per_example = F.cross_entropy(logits, y, reduction="none")
        if train:
            loss = per_example.mean()
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
        total += per_example.sum().item()
        n += len(y)
        probs.append(logits.softmax(-1)[:, 1].detach().cpu())
    return total / n, torch.cat(probs).numpy()


class TransformerModel(BaseModel):
    results_file = "transformer"
    verbose = True

    def __init__(self, model_name="roberta-base", max_len=64, batch_size=32, lr=2e-5, epochs=3):
        super().__init__()
        self.model_name, self.max_len, self.batch_size, self.lr, self.epochs = model_name, max_len, batch_size, lr, epochs
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        # bfloat16 mixed precision: about 2x faster on GPUs that support it, practically no accuracy loss
        self.use_bf16 = self.device.type == "cuda" and torch.cuda.is_bf16_supported()

    @property
    def name(self):
        return self.model_name

    @staticmethod
    def add_args(parser):
        parser.add_argument("--model-name", default="roberta-base", help="any Hugging Face model, e.g. distilroberta-base")
        parser.add_argument("--max-len", type=int, default=64, help="titles are cut to this many subword tokens")
        parser.add_argument("--batch-size", type=int, default=32)
        parser.add_argument("--lr", type=float, default=2e-5)
        parser.add_argument("--epochs", type=int, default=3)

    def fit(self, train, val):
        set_seed(self.seed)
        path = local_model_path(self.model_name)
        self.tok = AutoTokenizer.from_pretrained(path)
        train_loader = make_loader(self.tok, train[TEXT], train[LABEL], self.max_len, self.batch_size, True)
        final = val is None   # the final model: stop after a fixed epoch of the usual schedule
        val_loader = None if final else make_loader(self.tok, val[TEXT], val[LABEL], self.max_len, 128, False)

        net = AutoModelForSequenceClassification.from_pretrained(path, num_labels=2).to(self.device)
        # AdamW with weight decay; a small learning rate nudges the pretrained weights instead of overwriting them
        optimizer = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=0.01)
        total_steps = len(train_loader) * self.epochs
        scheduler = get_linear_schedule_with_warmup(optimizer, int(0.1 * total_steps), total_steps)

        best_loss, best_state, best_epoch = float("inf"), None, 0
        # The learning-rate schedule always spans self.epochs, as in the fold runs, so stopping after
        # epoch k gives the same kind of weights the fold runs kept when their best epoch was k.
        for epoch in range(1, (fixed_epochs(self) if final else self.epochs) + 1):
            start = time.time()
            train_loss, _ = run_epoch(net, train_loader, self.device, self.use_bf16, optimizer, scheduler)
            if final:
                print(f"  epoch {epoch} | train loss {train_loss:.3f} | {time.time() - start:.0f}s", flush=True)
                best_loss, best_epoch, best_state = float("nan"), epoch, None
                continue
            val_loss, _ = run_epoch(net, val_loader, self.device, self.use_bf16)
            print(f"  epoch {epoch} | train loss {train_loss:.3f} | val loss {val_loss:.3f} | "
                  f"{time.time() - start:.0f}s", flush=True)
            if val_loss < best_loss:
                best_loss, best_epoch = val_loss, epoch
                best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

        if best_state is not None:   # final model: keep the last epoch's weights as they are
            net.load_state_dict(best_state)
        del optimizer, scheduler, best_state   # free GPU memory before predicting
        torch.cuda.empty_cache()
        self.net = net
        self.info = {"best_epoch": best_epoch, "val_loss": round(best_loss, 4),
                     "n_params": sum(p.numel() for p in net.parameters())}
        return self

    def predict(self, data):
        titles = self.inputs(data)
        loader = make_loader(self.tok, titles, np.zeros(len(titles), dtype=int), self.max_len, 128, False)
        _, prob = run_epoch(self.net, loader, self.device, self.use_bf16)
        return prob

    def save(self, folder):
        self.net.save_pretrained(folder)
        self.tok.save_pretrained(folder)
        (Path(folder) / "predict_config.json").write_text(
            json.dumps({"model_name": self.model_name, "max_len": self.max_len}))

    @classmethod
    def load(cls, folder):
        config = json.loads((Path(folder) / "predict_config.json").read_text())
        model = cls(model_name=config.get("model_name", "roberta-base"), max_len=config["max_len"])
        model.net = AutoModelForSequenceClassification.from_pretrained(folder).to(model.device)
        model.tok = AutoTokenizer.from_pretrained(folder)
        return model
