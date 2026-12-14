"""Shared train/save/predict lifecycle for the frozen-encoder fusion models.

The existing late fusion in src/fusion.py is independent and unchanged.
"""

import hashlib
import json
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from models.base import BaseModel, fixed_epochs
from models.fusion_encoders import (FeatureCache, FrozenEncoders, atomic_torch_save,
                                   feature_batch, paired_inputs)
from utils.data import IMAGE, LABEL, TEXT


class FrozenFusionModel(BaseModel):
    encoder_type = FrozenEncoders
    input_column = (TEXT, IMAGE)
    verbose = True
    # Old models retain their legacy selection policy; new models use validation.
    selection_metric = "val_f1"

    def __init__(self, encoder_source="pretrained", text_run="roberta-base", image_run="vit_b16",
                 max_len=64, hidden_dim=256, dropout=0.3, batch_size=64, encode_batch_size=8,
                 lr=1e-3, epochs=30, patience=5, weight_decay=0.01, accumulation_steps=1,
                 cache_dir=None, checkpoint_dir=None, resume=False, device="auto", run_name=None,
                 clear_cache=False):
        super().__init__()
        if encoder_source not in ("pretrained", "saved"):
            raise ValueError("encoder_source must be pretrained or saved")
        if not 2 <= max_len <= 512:
            raise ValueError("max_len must be between 2 and 512")
        if min(hidden_dim, batch_size, encode_batch_size, epochs, patience, accumulation_steps) < 1:
            raise ValueError("dimensions, batch sizes, epochs, patience and accumulation_steps must be positive")
        if lr <= 0 or weight_decay < 0 or not 0 <= dropout < 1:
            raise ValueError("invalid learning rate, weight decay or dropout")
        if resume and checkpoint_dir is None:
            raise ValueError("--resume requires --checkpoint-dir")
        if device not in ("auto", "cpu", "cuda"):
            raise ValueError("device must be auto, cpu or cuda")
        if device == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA requested but unavailable")
        if run_name is not None:
            if not run_name or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in run_name):
                raise ValueError("run_name must contain only letters, digits, underscores or hyphens")
            # Prefix every custom run so old unimodal weights cannot be overwritten.
            self.name = f"{type(self).name}_{run_name}"
        self.encoder_source, self.text_run, self.image_run = encoder_source, text_run, image_run
        self.max_len, self.hidden_dim, self.dropout = max_len, hidden_dim, dropout
        self.batch_size, self.encode_batch_size = batch_size, encode_batch_size
        self.lr, self.epochs, self.patience, self.weight_decay = lr, epochs, patience, weight_decay
        self.accumulation_steps = accumulation_steps
        self.cache_dir = str(cache_dir) if cache_dir is not None else None
        self.clear_cache = bool(clear_cache)
        self.checkpoint_dir = str(checkpoint_dir) if checkpoint_dir is not None else None
        self.resume, self.device_option, self.run_name = resume, device, run_name
        self.device = torch.device("cuda" if device == "auto" and torch.cuda.is_available()
                                   else "cpu" if device == "auto" else device)
        self.use_bf16 = self.device.type == "cuda" and torch.cuda.is_bf16_supported()
        self.encoders = self.head = None
        self.split_context = None

    @staticmethod
    def add_args(parser, include_text_encoder=True):
        parser.set_defaults(keep="all")
        parser.add_argument("--encoder-source", choices=("pretrained", "saved"), default="pretrained",
                            help="public pretrained weights, or same-fold saved project checkpoints")
        if include_text_encoder:
            parser.add_argument("--text-run", default="roberta-base", help="saved text run, with --encoder-source saved")
        parser.add_argument("--image-run", default="vit_b16", help="saved image run, with --encoder-source saved")
        if include_text_encoder:
            parser.add_argument("--max-len", type=int, default=64)
        parser.add_argument("--hidden-dim", type=int, default=256)
        parser.add_argument("--dropout", type=float, default=0.3)
        parser.add_argument("--batch-size", type=int, default=64, help="fusion microbatch size")
        parser.add_argument("--encode-batch-size", type=int, default=8)
        parser.add_argument("--lr", type=float, default=1e-3)
        parser.add_argument("--epochs", type=int, default=30)
        parser.add_argument("--patience", type=int, default=5)
        parser.add_argument("--weight-decay", type=float, default=0.01)
        parser.add_argument("--accumulation-steps", type=int, default=1)
        parser.add_argument("--cache-dir", help="optional frozen feature cache; see docs/fusion_models.md for disk use")
        parser.add_argument("--clear-cache", action="store_true",
                            help="delete each round's cached features once the round is scored (saves disk "
                                 "when every round has its own encoders, e.g. --encoder-source saved)")
        parser.add_argument("--checkpoint-dir", help="optional per-epoch resumable training checkpoints")
        parser.add_argument("--resume", action="store_true", help="resume matching epoch checkpoints when present")
        parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
        parser.add_argument("--run-name", help="suffix for an isolated experiment, e.g. saved or seed42")

    def config(self):
        names = ("encoder_source", "text_run", "image_run", "max_len", "hidden_dim", "dropout", "batch_size",
                 "encode_batch_size", "lr", "epochs", "patience", "weight_decay", "accumulation_steps",
                 "cache_dir", "clear_cache", "checkpoint_dir", "resume", "run_name")
        return {**{key: getattr(self, key) for key in names}, "device": self.device_option}

    def set_split(self, scheme, fold):
        self.split_context = {"scheme": scheme, "fold": int(fold)}

    def _create_encoders(self, train_rows=None):
        context = self.split_context or {}
        return self.encoder_type.create(self.encoder_source, self.max_len,
                                        text_run=self.text_run, image_run=self.image_run, **context)

    def _ensure_encoders(self, train_rows=None):
        if self.encoders is None:
            self.encoders = self._create_encoders(train_rows)
        self.encoders.to(self.device).eval()

    def _loss(self, logits, targets):
        return nn.functional.binary_cross_entropy_with_logits(logits.float(), targets, reduction="sum")

    def _probabilities(self, logits):
        return logits.float().sigmoid()

    def _prepare(self, rows):
        if self.cache_dir is None:
            return None
        cache = FeatureCache(self.cache_dir, self.encoders, self.feature_mode)
        return cache.prepare(rows, self.encoders, self.encode_batch_size)

    def _features(self, rows, paths, indices):
        if paths is not None:
            batch = feature_batch([paths[i] for i in indices])
        else:
            pieces = []
            for start in range(0, len(indices), self.encode_batch_size):
                piece = indices[start:start + self.encode_batch_size]
                pieces.append(self.encoders.encode([rows[i] for i in piece], self.feature_mode))
            batch = {key: torch.cat([p[key] for p in pieces]) for key in ("text", "image", "mask")}
        return (batch["text"].to(self.device, dtype=torch.float32),
                batch["image"].to(self.device, dtype=torch.float32), batch["mask"].to(self.device))

    def _autocast(self):
        return torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.use_bf16)

    @staticmethod
    def _labels(frame):
        if LABEL not in frame:
            raise ValueError(f"training DataFrame needs {LABEL}")
        y = np.asarray(frame[LABEL], dtype=np.float32)
        if len(y) == 0 or not np.isin(y, [0, 1]).all():
            raise ValueError("training/validation labels must be a nonempty binary array")
        return y

    def _checkpoint_path(self, train_rows, y_train, val_rows, y_val):
        if self.checkpoint_dir is None:
            return None
        config = self.config()
        for key in ("resume", "checkpoint_dir", "cache_dir", "clear_cache", "device"):
            config.pop(key)
        identity = {"config": config, "model": type(self).__name__, "seed": self.seed,
                    "split": self.split_context, "encoders": self.encoders.fingerprint(),
                    "train": train_rows, "y_train": y_train.tolist(), "val": val_rows, "y_val": y_val.tolist()}
        # Include image bytes so resumed training cannot silently use changed data.
        digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode("utf-8"))
        for _, path in train_rows + val_rows:
            with open(path, "rb") as f:
                for chunk in iter(lambda: f.read(1024 * 1024), b""):
                    digest.update(chunk)
        return Path(self.checkpoint_dir) / self.name / f"{digest.hexdigest()}.pt"

    def fit(self, train, val):
        # val=None: the final model (train.py --final). No validation part, so it trains a fixed
        # number of epochs (model.fixed["epochs"], the channel-fold runs' median best epoch) at a
        # constant learning rate and keeps the last epoch's head.
        final = val is None
        epochs = fixed_epochs(self) if final else self.epochs
        train_rows, val_rows = paired_inputs(train), ([] if final else paired_inputs(val))
        y_train = self._labels(train)
        y_val = np.empty(0, dtype=np.float32) if final else self._labels(val)
        if not final and "video_id" in train and "video_id" in val and set(train.video_id) & set(val.video_id):
            raise ValueError("train and validation video IDs overlap")
        torch.manual_seed(self.seed)
        self._ensure_encoders(train_rows)
        train_paths, val_paths = self._prepare(train_rows), (None if final else self._prepare(val_rows))
        if train_paths is not None:
            # Frozen encoders are not needed while the cached fusion head trains.
            self.encoders.cpu()
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
        self.head = self.make_head(self.encoders.dim).to(self.device)
        optimizer = torch.optim.AdamW(self.head.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=1)
        generator = torch.Generator().manual_seed(self.seed)
        checkpoint = self._checkpoint_path(train_rows, y_train, val_rows, y_val)
        best_state, best_loss, best_epoch, stale, start_epoch = None, float("inf"), 0, 0, 1
        if self.resume and checkpoint.is_file():
            state = torch.load(checkpoint, map_location="cpu", weights_only=True)
            self.head.load_state_dict(state["head"])
            optimizer.load_state_dict(state["optimizer"])
            scheduler.load_state_dict(state["scheduler"])
            best_state, best_loss, best_epoch, stale = (state[k] for k in ("best", "best_loss", "best_epoch", "stale"))
            start_epoch = state["epoch"] + 1
            generator.set_state(state["shuffle_rng"])
            torch.set_rng_state(state["torch_rng"])
            if self.device.type == "cuda" and state["cuda_rng"]:
                torch.cuda.set_rng_state_all(state["cuda_rng"])
            print(f"  resumed after epoch {state['epoch']} from {checkpoint}", flush=True)

        for epoch in range(start_epoch, epochs + 1):
            if stale >= self.patience:
                break
            started = time.time()
            self.head.train()
            optimizer.zero_grad(set_to_none=True)
            order = torch.randperm(len(train_rows), generator=generator).tolist()
            total_loss, pending_samples, pending_batches = 0.0, 0, 0
            for start in range(0, len(order), self.batch_size):
                indices = order[start:start + self.batch_size]
                inputs = self._features(train_rows, train_paths, indices)
                target = torch.as_tensor(y_train[indices], device=self.device)
                with self._autocast():
                    logits = self.head(*inputs)
                loss = self._loss(logits, target)
                if not torch.isfinite(loss):
                    raise FloatingPointError("non-finite fusion loss")
                loss.backward()
                total_loss += loss.item()
                pending_samples += len(indices)
                pending_batches += 1
                if pending_batches == self.accumulation_steps or start + self.batch_size >= len(order):
                    # Sum/actual count also handles the final partial microbatch.
                    for parameter in self.head.parameters():
                        if parameter.grad is not None:
                            parameter.grad.div_(pending_samples)
                    nn.utils.clip_grad_norm_(self.head.parameters(), 1.0)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    pending_samples = pending_batches = 0
            if final:   # nothing to choose on: keep the latest epoch
                val_loss = best_loss = float("nan")
                best_epoch = epoch
                best_state = {k: v.detach().cpu().clone() for k, v in self.head.state_dict().items()}
            else:
                val_loss = self._validation_loss(val_rows, val_paths, y_val)
                scheduler.step(val_loss)
                if val_loss < best_loss:
                    best_loss, best_epoch, stale = val_loss, epoch, 0
                    best_state = {k: v.detach().cpu().clone() for k, v in self.head.state_dict().items()}
                else:
                    stale += 1
            if checkpoint is not None:
                atomic_torch_save({"head": self.head.state_dict(), "optimizer": optimizer.state_dict(),
                                   "scheduler": scheduler.state_dict(), "best": best_state,
                                   "best_loss": best_loss, "best_epoch": best_epoch, "stale": stale, "epoch": epoch,
                                   "shuffle_rng": generator.get_state(), "torch_rng": torch.get_rng_state(),
                                   "cuda_rng": torch.cuda.get_rng_state_all() if self.device.type == "cuda" else []}, checkpoint)
            print(f"  epoch {epoch} | train loss {total_loss / len(train_rows):.4f} | "
                  f"val loss {val_loss:.4f} | {time.time() - started:.0f}s", flush=True)
        if best_state is None:
            raise RuntimeError("training produced no valid checkpoint")
        self.head.load_state_dict(best_state)
        self.head.eval()
        self.info = {"best_epoch": best_epoch, "val_loss": round(best_loss, 6),
                     "trainable_params": sum(p.numel() for p in self.head.parameters()),
                     "encoder_source": self.encoder_source, "encoder_params_frozen": True}
        return self

    def release_cache(self):
        """With --clear-cache: delete the cached features of this model's encoders, once the
        round is scored. Called by utils.experiment; a no-op otherwise."""
        if not (self.clear_cache and self.cache_dir and self.encoders is not None):
            return
        folder = Path(self.cache_dir) / self.encoders.fingerprint()
        if folder.is_dir():
            shutil.rmtree(folder / self.feature_mode, ignore_errors=True)
            if not any(folder.iterdir()):
                folder.rmdir()
            print(f"  cleared feature cache {folder / self.feature_mode}", flush=True)

    @torch.no_grad()
    def _validation_loss(self, rows, paths, labels):
        self.head.eval()
        total = 0.0
        for start in range(0, len(rows), self.batch_size):
            indices = list(range(start, min(start + self.batch_size, len(rows))))
            with self._autocast():
                logits = self.head(*self._features(rows, paths, indices))
            loss = self._loss(logits, torch.as_tensor(labels[indices], device=self.device))
            total += loss.item()
        if not np.isfinite(total):
            raise FloatingPointError("non-finite validation loss")
        return total / len(rows)

    @torch.no_grad()
    def predict(self, data):
        if self.head is None:
            raise RuntimeError("fit or load the model before predicting")
        rows = paired_inputs(data)
        if not rows:
            return np.empty(0, dtype=np.float32)
        self._ensure_encoders()
        paths = self._prepare(rows)
        if paths is not None:
            self.encoders.cpu()
        self.head.eval()
        probabilities = []
        for start in range(0, len(rows), self.batch_size):
            indices = list(range(start, min(start + self.batch_size, len(rows))))
            with self._autocast():
                logits = self.head(*self._features(rows, paths, indices))
            probabilities.append(self._probabilities(logits).cpu().numpy())
        return np.concatenate(probabilities)

    def save(self, folder):
        if self.head is None:
            raise RuntimeError("cannot save an untrained fusion model")
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        self.encoders.save(folder / "encoders")
        atomic_torch_save({"state_dict": {k: v.detach().cpu() for k, v in self.head.state_dict().items()},
                           "dim": self.encoders.dim, "config": self.config(), "info": self.info,
                           "class": type(self).__name__, "split": self.split_context}, folder / "fusion.pt")

    @classmethod
    def _upgrade_config(cls, config):
        """Fill in settings that checkpoints saved before they existed don't record."""
        return config

    @classmethod
    def load(cls, folder, device="auto"):
        folder = Path(folder)
        saved = torch.load(folder / "fusion.pt", map_location="cpu", weights_only=True)
        if saved["class"] != cls.__name__:
            raise ValueError("checkpoint belongs to a different fusion architecture")
        config = {**cls._upgrade_config(dict(saved["config"])),
                  "device": device, "resume": False, "checkpoint_dir": None, "cache_dir": None}
        model = cls(**config)
        model.encoders = cls.encoder_type.load(folder / "encoders").to(model.device)
        model.head = model.make_head(saved["dim"]).to(model.device)
        model.head.load_state_dict(saved["state_dict"])
        model.head.eval()
        model.info, model.split_context = saved["info"], saved["split"]
        return model
