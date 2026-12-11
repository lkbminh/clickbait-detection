"""
Bidirectional LSTM on title tokens.

    token ids -> Embedding -> BiLSTM (hidden 128 per direction)
              -> masked max + mean pooling over the tokens -> dropout
              -> Linear -> sigmoid = p(clickbait)

fit(train, val):
    1. Build the vocabulary from the training titles only.
    2. Train for up to `epochs` epochs. After each one, measure the loss on
       the validation part and keep the weights of the best epoch. Stop when
       it has not improved for `patience` epochs (early stopping).
With `vectors` (GloVe / fastText) the embeddings start from the pretrained
vectors and are fine-tuned; otherwise they are learned from scratch.
Run name: lstm, or lstm_pretrained with vectors. Saved as model.pt
(weights + vocabulary + sizes, plain tensors and lists).
"""

import random
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence, pad_sequence
from torch.utils.data import DataLoader, Dataset

from models.base import BaseModel, fixed_epochs
from utils.data import LABEL, SEED, TEXT
from utils.text import dataset_vectors, tokenize

PAD, UNK = 0, 1


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def default_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------- data

class Vocab:
    """Token <-> id. Built from training titles only, so nothing leaks from validation or test."""

    def __init__(self, texts, min_count=2, max_len=40):
        counts = Counter(tok for t in texts for tok in tokenize(t))
        # <pad> = 0 fills short titles in a batch, <unk> = 1 stands for any token not in the vocabulary
        self.itos = ["<pad>", "<unk>"] + [tok for tok, n in counts.most_common() if n >= min_count]
        self.stoi = {tok: i for i, tok in enumerate(self.itos)}
        self.max_len = max_len

    @classmethod
    def from_itos(cls, itos, max_len):
        """Rebuild a saved vocabulary from its token list."""
        vocab = cls([], max_len=max_len)
        vocab.itos = list(itos)
        vocab.stoi = {tok: i for i, tok in enumerate(vocab.itos)}
        return vocab

    def __len__(self):
        return len(self.itos)

    def encode(self, text):
        ids = [self.stoi.get(tok, UNK) for tok in tokenize(text)][: self.max_len]
        return ids or [UNK]   # never an empty sequence


class TitleDataset(Dataset):
    """Encoded titles with their 0/1 labels."""

    def __init__(self, texts, vocab, labels):
        self.x = [torch.tensor(vocab.encode(t)) for t in texts]
        self.y = torch.tensor(np.asarray(labels), dtype=torch.float32)

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        return self.x[i], self.y[i]


def collate(batch):
    """Pad the titles of a batch to the same length and keep their real lengths."""
    seqs, y = zip(*batch)
    lengths = torch.tensor([len(s) for s in seqs])
    return pad_sequence(seqs, batch_first=True, padding_value=PAD), lengths, torch.stack(y)


# ---------------------------------------------------------------- network

class LSTMClassifier(nn.Module):
    def __init__(self, vocab_size, emb_dim=128, hidden_dim=128, dropout=0.4, pretrained=None):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=PAD)
        if pretrained is not None:
            self.embedding.weight.data.copy_(pretrained)
        self.lstm = nn.LSTM(emb_dim, hidden_dim, batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(dropout)
        # max pooling and mean pooling of the 2 directions: 2 * 2 * hidden numbers
        self.fc = nn.Linear(4 * hidden_dim, 1)

    def forward(self, x, lengths):
        emb = self.dropout(self.embedding(x))
        # packing makes the LSTM stop at each title's last real token instead of reading the padding
        packed = pack_padded_sequence(emb, lengths.cpu(), batch_first=True, enforce_sorted=False)
        out, _ = self.lstm(packed)
        out, _ = pad_packed_sequence(out, batch_first=True, total_length=x.shape[1])   # (batch, seq, 2*hidden)

        # Pool over all token positions, not just the last state, so a strong
        # word in the middle ("SHOCKING") counts as much as one at the end.
        # The mask hides padding: it must not win the max or lower the mean.
        mask = (torch.arange(x.shape[1], device=x.device)[None, :] < lengths.to(x.device)[:, None]).unsqueeze(-1)
        max_pool = out.masked_fill(~mask, float("-inf")).max(dim=1).values
        mean_pool = (out * mask).sum(dim=1) / lengths.to(x.device).unsqueeze(1)
        h = torch.cat([max_pool, mean_pool], dim=1)                                      # (batch, 4*hidden)
        return self.fc(self.dropout(h)).squeeze(1)                                       # logits


def pretrained_matrix(vocab, vectors, emb_dim, seed):
    """Embedding matrix with pretrained vectors where available, small random values elsewhere."""
    rng = np.random.default_rng(seed)
    m = rng.normal(0, 0.1, size=(len(vocab), emb_dim)).astype(np.float32)
    m[PAD] = 0
    found = 0
    for i, tok in enumerate(vocab.itos):
        v = vectors.get(tok)
        if v is not None and len(v) == emb_dim:
            m[i] = v
            found += 1
    return torch.from_numpy(m), found


def run_epoch(net, loader, device, optimizer=None):
    """One pass over a loader. Trains when an optimizer is given. Returns the mean loss and p(clickbait)."""
    train = optimizer is not None
    net.train(train)
    total, n, probs = 0.0, 0, []
    with torch.set_grad_enabled(train):
        for x, lengths, y in loader:
            x, y = x.to(device), y.to(device)
            logits = net(x, lengths)
            per_example = nn.functional.binary_cross_entropy_with_logits(logits, y, reduction="none")
            if train:
                loss = per_example.mean()
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.0)   # LSTMs can produce huge gradients
                optimizer.step()
            total += per_example.sum().item()
            n += len(y)
            probs.append(torch.sigmoid(logits).detach().cpu())
    return total / n, torch.cat(probs).numpy()


# ---------------------------------------------------------------- the model

class LSTMModel(BaseModel):
    results_file = "lstm"
    verbose = True

    def __init__(self, vectors=None, emb_dim=None, hidden_dim=128, dropout=0.4, max_len=40, min_count=2,
                 batch_size=64, lr=1e-3, epochs=20, patience=3):
        super().__init__()
        self.vectors, self.emb_dim, self.hidden_dim, self.dropout = vectors, emb_dim, hidden_dim, dropout
        self.max_len, self.min_count = max_len, min_count
        self.batch_size, self.lr, self.epochs, self.patience = batch_size, lr, epochs, patience
        self.device = default_device()

    @property
    def name(self):
        return "lstm_pretrained" if self.vectors else "lstm"

    @staticmethod
    def add_args(parser):
        parser.add_argument("--vectors", help="GloVe / fastText text file to initialise the embeddings")
        parser.add_argument("--emb-dim", type=int, default=None,
                            help="embedding size (default: the vectors' size, or 128 without vectors)")
        parser.add_argument("--hidden-dim", type=int, default=128)
        parser.add_argument("--dropout", type=float, default=0.4)
        parser.add_argument("--max-len", type=int, default=40, help="titles are cut to this many tokens")
        parser.add_argument("--min-count", type=int, default=2, help="tokens seen fewer times become <unk>")
        parser.add_argument("--batch-size", type=int, default=64)
        parser.add_argument("--lr", type=float, default=1e-3)
        parser.add_argument("--epochs", type=int, default=20)
        parser.add_argument("--patience", type=int, default=3)

    def _config(self):
        return {"emb_dim": self.emb_dim, "hidden_dim": self.hidden_dim, "dropout": self.dropout,
                "max_len": self.max_len}

    def fit(self, train, val):
        set_seed(self.seed)
        vocab = Vocab(train[TEXT], min_count=self.min_count, max_len=self.max_len)
        pretrained = None
        if self.vectors:
            vectors = dataset_vectors(str(self.vectors))
            dim = len(next(iter(vectors.values())))
            if self.emb_dim not in (None, dim):
                raise ValueError(f"emb_dim {self.emb_dim} doesn't match the vectors' size {dim}")
            self.emb_dim = dim
            pretrained, found = pretrained_matrix(vocab, vectors, dim, SEED)
            print(f"  pretrained vectors for {found} of {len(vocab)} vocabulary tokens")
        self.emb_dim = self.emb_dim or 128

        train_loader = DataLoader(TitleDataset(train[TEXT], vocab, train[LABEL]), batch_size=self.batch_size,
                                  shuffle=True, collate_fn=collate)
        final = val is None   # the final model: a fixed number of epochs, no early stopping
        val_loader = None if final else DataLoader(TitleDataset(val[TEXT], vocab, val[LABEL]), batch_size=256,
                                                   collate_fn=collate)
        net = LSTMClassifier(len(vocab), self.emb_dim, self.hidden_dim, self.dropout, pretrained).to(self.device)
        optimizer = torch.optim.Adam(net.parameters(), lr=self.lr)

        best_loss, best_state, best_epoch, bad = float("inf"), None, 0, 0
        for epoch in range(1, (fixed_epochs(self) if final else self.epochs) + 1):
            train_loss, _ = run_epoch(net, train_loader, self.device, optimizer)
            if final:
                print(f"  epoch {epoch:2d} | train loss {train_loss:.3f}", flush=True)
                best_epoch, best_loss = epoch, float("nan")
                best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
                continue
            val_loss, _ = run_epoch(net, val_loader, self.device)
            print(f"  epoch {epoch:2d} | train loss {train_loss:.3f} | val loss {val_loss:.3f}", flush=True)
            if val_loss < best_loss:
                best_loss, best_epoch, bad = val_loss, epoch, 0
                best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            else:
                bad += 1
                if bad >= self.patience:
                    break

        net.load_state_dict(best_state)
        self.net, self.vocab = net, vocab
        self.info = {"best_epoch": best_epoch, "val_loss": round(best_loss, 4), "vocab_size": len(vocab),
                     "n_params": sum(p.numel() for p in net.parameters())}
        return self

    def predict(self, data):
        titles = self.inputs(data)
        loader = DataLoader(TitleDataset(titles, self.vocab, np.zeros(len(titles))), batch_size=256,
                            collate_fn=collate)
        _, prob = run_epoch(self.net, loader, self.device)
        return prob

    def save(self, folder):
        torch.save({"state_dict": {k: v.detach().cpu() for k, v in self.net.state_dict().items()},
                    "itos": self.vocab.itos, "config": self._config(), "vectors": self.vectors},
                   Path(folder) / "model.pt")

    @classmethod
    def load(cls, folder):
        saved = torch.load(Path(folder) / "model.pt", map_location="cpu", weights_only=True)
        c = saved["config"]
        model = cls(vectors=saved.get("vectors"), emb_dim=c["emb_dim"], hidden_dim=c["hidden_dim"],
                    dropout=c["dropout"], max_len=c["max_len"])
        net = LSTMClassifier(len(saved["itos"]), c["emb_dim"], c["hidden_dim"], c["dropout"])
        net.load_state_dict(saved["state_dict"])
        model.net, model.vocab = net.to(model.device), Vocab.from_itos(saved["itos"], c["max_len"])
        return model
