"""Shared frozen encoders, paired inputs and content-addressed feature caching.

Only public pretrained weights or the SAME round's saved models are accepted
by the training entry point. Neither encoder is updated by the fusion loss.
"""

import hashlib
import json
import os
import tempfile
import time
from pathlib import Path

import torch
from torch import nn

from utils.data import IMAGE, TEXT, dataset_sha256
from utils.paths import WEIGHTS
from utils.text import clean_title


def atomic_torch_save(value, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as f:
        temp = Path(f.name)
    try:
        torch.save(value, temp)
        # On Windows the target can be briefly locked (antivirus or the search indexer reading the
        # file just written): retry for about half a minute before giving up.
        for attempt in range(12):
            try:
                os.replace(temp, path)
                break
            except PermissionError:
                if attempt == 11:
                    raise
                time.sleep(min(0.5 * 2 ** attempt, 5))
    finally:
        temp.unlink(missing_ok=True)


def paired_inputs(data):
    """DataFrame columns title_clean/thumbnail_path, or (title, image_path) pairs.

    Explicit relative paths are first resolved from cwd, then from data/ like
    the existing ViT. Missing/blank inputs fail before any model download.
    """
    from models.vit import image_file

    if hasattr(data, "columns"):
        missing = {TEXT, IMAGE} - set(data.columns)
        if missing:
            raise ValueError(f"multimodal input requires columns {TEXT!r} and {IMAGE!r}; missing {missing}")
        records = data[[TEXT, IMAGE]].itertuples(index=False, name=None)
    else:
        records = data
    rows = []
    for record in records:
        if not isinstance(record, (tuple, list)) or len(record) != 2:
            raise ValueError("give (title, image_path) pairs; a title or image alone is insufficient")
        title, path = record
        if not isinstance(title, str) or not title.strip() or not isinstance(path, (str, Path)) or not str(path):
            raise ValueError("each example needs a nonempty title and thumbnail path")
        candidate = Path(path)
        resolved = candidate.resolve() if candidate.is_file() else image_file(path).resolve()
        rows.append((clean_title(title), str(resolved)))
    return rows


def saved_encoder_folder(run_name, scheme, fold):
    """Never substitute 'best_fold' for the requested fold."""
    if Path(run_name).name != run_name or run_name in (".", "..") or "/" in run_name or "\\" in run_name:
        raise ValueError("encoder run names must be single folder names")
    root = WEIGHTS / scheme / run_name
    manifest = root / "run.json"
    if not manifest.is_file():
        raise FileNotFoundError(f"missing {manifest}; train the encoder with --keep all first")
    info = json.loads(manifest.read_text(encoding="utf-8"))
    if info.get("scheme") != scheme or info.get("dataset_sha256") != dataset_sha256():
        raise ValueError(f"{manifest}: scheme/dataset differs from the current experiment")
    if fold not in info.get("folds", []):
        raise ValueError(f"{manifest}: fold {fold} was not kept; train this encoder with --keep all. "
                         "Using another fold's weights would leak data.")
    return root / ("" if fold < 0 else f"fold{fold}")


class FrozenEncoders(nn.Module):
    """RoBERTa last hidden states and the existing PartialViT's pre-head tokens."""

    def __init__(self, text, vision, tokenizer, max_len=64):
        super().__init__()
        self.text, self.vision, self.tokenizer, self.max_len = text, vision, tokenizer, max_len
        # The image classifier is never used; removing it makes the pretrained
        # feature identity independent of that randomly initialised head.
        self.vision.head = nn.Identity()
        self.dim = text.config.hidden_size
        if self.dim != vision.class_token.shape[-1]:
            raise ValueError("these fusion heads require matching text/image hidden dimensions")
        self.requires_grad_(False)
        self.eval()
        self._fingerprint = None

    def train(self, mode=True):
        # Calling train() on a containing module must not enable encoder dropout.
        super().train(False)
        return self

    @classmethod
    def create(cls, source="pretrained", max_len=64, scheme=None, fold=None,
               text_run="roberta-base", image_run="vit_b16"):
        from transformers import AutoTokenizer, RobertaModel
        from models.transformer import local_model_path
        from models.vit import PartialViT

        if source == "pretrained":
            text_path = local_model_path("roberta-base")
            vision = PartialViT(pretrained=True)
        elif source == "saved":
            if scheme is None or fold is None:
                raise ValueError("saved encoders need a split context; use src/train.py")
            text_path = saved_encoder_folder(text_run, scheme, fold)
            image_path = saved_encoder_folder(image_run, scheme, fold)
            # Load the original state format without allocating a second GPU model.
            saved = torch.load(image_path / "model.pt", map_location="cpu", weights_only=True)
            if saved["config"].get("size") != 384:
                raise ValueError("saved ViT must use 384x384 images")
            vision = PartialViT(tail_blocks=saved["config"]["tail_blocks"], pretrained=False)
            vision.load_state_dict(saved["state_dict"])
        else:
            raise ValueError("encoder_source must be pretrained or saved")
        text = RobertaModel.from_pretrained(text_path, add_pooling_layer=False)
        tokenizer = AutoTokenizer.from_pretrained(text_path)
        return cls(text, vision, tokenizer, max_len)

    def fingerprint(self):
        """Hash actual weights + tokenizer + preprocessing, not a mutable run name."""
        if self._fingerprint is None:
            digest = hashlib.sha256()
            digest.update(f"fusion-features-v1;max_len={self.max_len};384-letterbox;fp16".encode())
            token_config = json.loads(self.tokenizer.backend_tokenizer.to_str())
            # Fast tokenizers mutate these runtime settings during batch calls;
            # they are fixed explicitly by encode() and must not change identity.
            token_config.pop("padding", None)
            token_config.pop("truncation", None)
            digest.update(json.dumps(token_config, sort_keys=True).encode())
            digest.update(json.dumps(self.tokenizer.special_tokens_map, sort_keys=True).encode())
            for name, value in self.state_dict().items():
                digest.update(name.encode())
                tensor = value.detach().cpu().contiguous()
                digest.update(str((tuple(tensor.shape), tensor.dtype)).encode())
                digest.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
            self._fingerprint = digest.hexdigest()
        return self._fingerprint

    @torch.no_grad()
    def encode(self, rows, mode):
        from models.vit import load_image

        device = next(self.text.parameters()).device
        self.eval()
        tokens = self.tokenizer([title for title, _ in rows], padding="max_length", truncation=True,
                                max_length=self.max_len, return_tensors="pt")
        mask = tokens["attention_mask"].to(device).bool()
        attention_mask = mask
        if hasattr(self.text, "_create_attention_masks"):
            # Transformers 5 accepts a ready-made additive 4D mask. This also
            # avoids its automatic mask helper probing CUDA graphs on CPU-only
            # Windows hosts with a CUDA PyTorch wheel. Older RoBERTa uses 2D.
            dtype = next(self.text.parameters()).dtype
            attention_mask = torch.zeros(mask.shape[0], 1, 1, mask.shape[1], device=device, dtype=dtype)
            attention_mask.masked_fill_(~mask[:, None, None, :], torch.finfo(dtype).min)
        text = self.text(input_ids=tokens["input_ids"].to(device), attention_mask=attention_mask).last_hidden_state
        images = torch.stack([load_image(path, augment=False) for _, path in rows]).to(device)
        vit = self.vision
        patches = vit.conv_proj(images).flatten(2).transpose(1, 2)
        image = torch.cat((vit.class_token.expand(len(rows), -1, -1), patches), dim=1) + vit.pos_embedding
        image = vit.norm(vit.tail(vit.prefix(image)))
        if mode == "pooled":
            text, image, mask = text[:, :1], image[:, :1], mask[:, :1]
        elif mode != "tokens":
            raise ValueError(f"unknown feature mode: {mode}")
        # Same rounding for cached and uncached paths; trainable heads run FP32
        # or CUDA BF16. No inference_mode tensors enter the trainable network.
        features = {"text": text.cpu().half(), "image": image.cpu().half(), "mask": mask.cpu()}
        if not all(torch.isfinite(features[k]).all() for k in ("text", "image")):
            raise ValueError("non-finite frozen features")
        return features

    def save(self, folder):
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        self.text.save_pretrained(folder / "text")
        self.tokenizer.save_pretrained(folder / "text")
        atomic_torch_save({"state_dict": {k: v.detach().cpu() for k, v in self.vision.state_dict().items()},
                           "tail_blocks": len(self.vision.tail), "max_len": self.max_len}, folder / "vision.pt")

    @classmethod
    def load(cls, folder):
        from transformers import AutoTokenizer, RobertaModel
        from models.vit import PartialViT

        folder = Path(folder)
        saved = torch.load(folder / "vision.pt", map_location="cpu", weights_only=True)
        vision = PartialViT(tail_blocks=saved["tail_blocks"], pretrained=False)
        vision.head = nn.Identity()
        vision.load_state_dict(saved["state_dict"])
        return cls(RobertaModel.from_pretrained(folder / "text", add_pooling_layer=False), vision,
                   AutoTokenizer.from_pretrained(folder / "text"), saved["max_len"])


class FeatureCache:
    """One atomic file per (encoder weights, mode, title, image bytes).

    Labels are intentionally absent. Cached pretrained features may be shared
    across folds; fine-tuned encoder weights automatically get a separate key.
    """

    def __init__(self, folder, encoders, mode):
        self.root = Path(folder) / encoders.fingerprint() / mode
        self.mode = mode
        self.root.mkdir(parents=True, exist_ok=True)

    def path_for(self, row):
        title, image_path = row
        digest = hashlib.sha256(title.encode("utf-8"))
        digest.update(b"\0")
        with open(image_path, "rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                digest.update(chunk)
        key = digest.hexdigest()
        return self.root / key[:2] / f"{key}.pt"

    def prepare(self, rows, encoders, batch_size):
        paths = [self.path_for(row) for row in rows]
        missing = [i for i, path in enumerate(paths) if not path.is_file()]
        for start in range(0, len(missing), batch_size):
            indices = missing[start:start + batch_size]
            features = encoders.encode([rows[i] for i in indices], self.mode)
            for j, i in enumerate(indices):
                atomic_torch_save({key: value[j].clone() for key, value in features.items()}, paths[i])
            if start == 0 or (start // batch_size + 1) % 50 == 0 or start + batch_size >= len(missing):
                print(f"  cached {min(start + batch_size, len(missing))}/{len(missing)} new examples", flush=True)
        return paths


def feature_batch(paths):
    records = [torch.load(path, map_location="cpu", weights_only=True) for path in paths]
    return {key: torch.stack([record[key] for record in records]) for key in ("text", "image", "mask")}
