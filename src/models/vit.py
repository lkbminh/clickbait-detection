"""
Vision Transformer on video thumbnails.

    thumbnail -> letterbox to 384x384 -> ViT-B/16 (SWAG weights, pretrained on Instagram + ImageNet)
              -> the first 11 transformer blocks frozen, the last block + final norm fine-tuned
              -> the CLS token -> new linear head -> sigmoid = p(clickbait)

Rewritten from the team's earlier ViT script (clickbait_amd_finetune.py) for the shared
pipeline (same data, folds, outputs and saved weights as the text models).
The method is the same:
    - torchvision ViT-B/16, IMAGENET1K_SWAG_E2E_V1 weights, 384x384 input
    - images kept whole: scaled to fit and padded (letterbox), EXIF rotation applied
    - only the last `tail_blocks` block(s), the final LayerNorm and the new head train
    - epoch 1 trains the head only (warm-up), then the tail too
    - AdamW: learning rate 1e-5 for the tail, 1e-4 for the head, weight decay 0.01
    - training images get a random brightness and contrast change (+-10%)
    - learning rate halved when the validation loss stops improving; stop after
      `patience` epochs without improvement; keep the epoch with the lowest validation loss
What changed:
    - CUDA instead of DirectML, so the standard torchvision attention, bfloat16
      and batches of `batch_size` instead of 1 image x 8 accumulation steps
    - thumbnails read from data/Thumbnail/ (path in dataset.csv) instead of a ZIP
    - dataset.csv's 5 channel folds instead of shared_split.csv + its 3 folds
    - the threshold is 0.5 like every other model (was tuned on out-of-fold scores)

Run name: vit_b16. Saved whole as model.pt (about 350 MB), so loading needs
no download.
"""

import random
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageOps
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision.models import ViT_B_16_Weights, vit_b_16
from torchvision.transforms import functional as TF

from models.base import BaseModel, fixed_epochs
from utils.data import IMAGE, LABEL
from utils.paths import DATA

SIZE = 384
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]   # ImageNet statistics
PADDING_RGB = (124, 116, 104)                              # letterbox colour, about the ImageNet mean


# ---------------------------------------------------------------- images

def image_file(path):
    """A thumbnail on disk: path relative to data/ (as in dataset.csv) or absolute.
    Thumbnails are .jpg or .webp, so the other extension is tried when needed."""
    p = Path(path)
    p = p if p.is_absolute() else DATA / p
    if p.exists():
        return p
    for ext in (".jpg", ".webp", ".jpeg", ".png"):
        if p.with_suffix(ext).exists():
            return p.with_suffix(ext)
    raise FileNotFoundError(p)


def load_image(path, augment=False):
    """Thumbnail -> normalised 3 x 384 x 384 tensor, the whole image visible (letterbox)."""
    with Image.open(image_file(path)) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
    if augment:
        image = ImageEnhance.Brightness(image).enhance(random.uniform(0.9, 1.1))
        image = ImageEnhance.Contrast(image).enhance(random.uniform(0.9, 1.1))
    image = ImageOps.pad(image, (SIZE, SIZE), method=Image.Resampling.BICUBIC, color=PADDING_RGB)
    return TF.normalize(TF.to_tensor(image), MEAN, STD)


class Thumbnails(Dataset):
    def __init__(self, paths, labels=None, augment=False):
        self.paths = list(paths)
        self.labels = np.zeros(len(self.paths), np.float32) if labels is None else np.asarray(labels, np.float32)
        self.augment = augment

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return load_image(self.paths[i], self.augment), self.labels[i]


def make_loader(paths, labels, batch_size, workers, augment=False, shuffle=False, generator=None, persistent=False):
    return DataLoader(Thumbnails(paths, labels, augment), batch_size=batch_size, shuffle=shuffle,
                      generator=generator, num_workers=workers, pin_memory=torch.cuda.is_available(),
                      persistent_workers=persistent and workers > 0)


# ---------------------------------------------------------------- network

class PartialViT(nn.Module):
    """ViT-B/16 split into a frozen prefix (patch embedding + the first blocks)
    and a trainable tail (the last blocks + final LayerNorm + a new head)."""

    def __init__(self, tail_blocks=1, pretrained=True):
        super().__init__()
        vit = vit_b_16(weights=ViT_B_16_Weights.IMAGENET1K_SWAG_E2E_V1 if pretrained else None, image_size=SIZE)
        layers = list(vit.encoder.layers)
        if not 1 <= tail_blocks <= len(layers):
            raise ValueError(f"tail_blocks must be between 1 and {len(layers)}")
        self.conv_proj, self.class_token, self.pos_embedding = vit.conv_proj, vit.class_token, vit.encoder.pos_embedding
        self.prefix = nn.Sequential(*layers[:-tail_blocks])
        self.tail = nn.Sequential(*layers[-tail_blocks:])
        self.norm = vit.encoder.ln
        self.head = nn.Linear(vit.hidden_dim, 1)
        self.requires_grad_(False)
        self.head.requires_grad_(True)

    def set_tail_trainable(self, trainable):
        self.tail.requires_grad_(trainable)
        self.norm.requires_grad_(trainable)

    def trainable_state(self):
        return {name: module.state_dict() for name, module in
                (("tail", self.tail), ("norm", self.norm), ("head", self.head))}

    def forward(self, images):
        with torch.no_grad():   # the frozen prefix never needs gradients
            x = self.conv_proj(images).flatten(2).transpose(1, 2)               # (batch, 576 patches, 768)
            x = torch.cat([self.class_token.expand(len(x), -1, -1), x], dim=1) + self.pos_embedding
            x = self.prefix(x)
        return self.head(self.norm(self.tail(x))[:, 0]).squeeze(-1)             # logit from the CLS token


def autocast(device):
    return torch.autocast(device.type, dtype=torch.bfloat16,
                          enabled=device.type == "cuda" and torch.cuda.is_bf16_supported())


@torch.no_grad()
def predict_loader(net, loader, device):
    net.eval()
    probs = []
    for images, _ in loader:
        with autocast(device):
            logits = net(images.to(device, non_blocking=True))
        probs.append(torch.sigmoid(logits.float()).cpu())
    return torch.cat(probs).numpy()


def log_loss(y, p):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


# ---------------------------------------------------------------- the model

class ViTModel(BaseModel):
    input_column = IMAGE   # predict() reads thumbnail paths, not titles
    results_file = "vit"
    name = "vit_b16"
    verbose = True

    def __init__(self, tail_blocks=1, epochs=8, warmup_epochs=1, patience=3, batch_size=32,
                 lr_tail=1e-5, lr_head=1e-4, weight_decay=0.01, augment=True, workers=6):
        super().__init__()
        self.tail_blocks, self.epochs, self.warmup_epochs, self.patience = tail_blocks, epochs, warmup_epochs, patience
        self.batch_size, self.lr_tail, self.lr_head, self.weight_decay = batch_size, lr_tail, lr_head, weight_decay
        self.augment, self.workers = augment, workers
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    @staticmethod
    def add_args(parser):
        parser.add_argument("--tail-blocks", type=int, default=1, help="how many of the last ViT blocks are fine-tuned")
        parser.add_argument("--epochs", type=int, default=8)
        parser.add_argument("--warmup-epochs", type=int, default=1, help="epochs that train the head only")
        parser.add_argument("--patience", type=int, default=3)
        parser.add_argument("--batch-size", type=int, default=32)
        parser.add_argument("--lr-tail", type=float, default=1e-5)
        parser.add_argument("--lr-head", type=float, default=1e-4)
        parser.add_argument("--weight-decay", type=float, default=0.01)
        parser.add_argument("--no-augment", dest="augment", action="store_false")
        parser.add_argument("--workers", type=int, default=6, help="processes decoding images")

    def fit(self, train, val):
        random.seed(self.seed)
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)

        net = PartialViT(self.tail_blocks).to(self.device)
        optimizer = torch.optim.AdamW([
            {"params": [*net.tail.parameters(), *net.norm.parameters()], "lr": self.lr_tail},
            {"params": net.head.parameters(), "lr": self.lr_head}], weight_decay=self.weight_decay)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", patience=1, factor=0.5)
        trainable = [p for group in optimizer.param_groups for p in group["params"]]

        train_loader = make_loader(train[IMAGE], train[LABEL], self.batch_size, self.workers, augment=self.augment,
                                   shuffle=True, generator=torch.Generator().manual_seed(self.seed), persistent=True)
        final = val is None   # the final model: a fixed number of epochs, no early stopping
        val_loader = None if final else make_loader(val[IMAGE], val[LABEL], 64, self.workers, persistent=True)
        y_val = None if final else val[LABEL].to_numpy()

        best_loss, best_state, best_epoch, stale = float("inf"), None, 0, 0
        for epoch in range(1, (fixed_epochs(self) if final else self.epochs) + 1):
            start = time.time()
            warm = epoch <= self.warmup_epochs
            net.set_tail_trainable(not warm)   # warm-up: only the new head learns
            net.train()
            total, n = 0.0, 0
            for images, y in train_loader:
                images, y = images.to(self.device, non_blocking=True), y.to(self.device, non_blocking=True)
                with autocast(self.device):
                    logits = net(images)
                loss = nn.functional.binary_cross_entropy_with_logits(logits.float(), y)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(trainable, 1.0)
                optimizer.step()
                total += loss.item() * len(y)
                n += len(y)

            if final:   # no validation loss, so the plateau schedule never lowers the learning rate
                print(f"  epoch {epoch} {'(head only) ' if warm else ''}| train loss {total / n:.3f} | "
                      f"{time.time() - start:.0f}s", flush=True)
                best_loss, best_epoch = float("nan"), epoch
                best_state = {name: {k: v.detach().cpu().clone() for k, v in sd.items()}
                              for name, sd in net.trainable_state().items()}
                continue
            val_loss = log_loss(y_val, predict_loader(net, val_loader, self.device))
            scheduler.step(val_loss)
            print(f"  epoch {epoch} {'(head only) ' if warm else ''}| train loss {total / n:.3f} | "
                  f"val loss {val_loss:.3f} | {time.time() - start:.0f}s", flush=True)
            if val_loss < best_loss:
                best_loss, best_epoch, stale = val_loss, epoch, 0
                best_state = {name: {k: v.detach().cpu().clone() for k, v in sd.items()}
                              for name, sd in net.trainable_state().items()}
            else:
                stale += 1
                if stale >= self.patience:
                    break

        for name, sd in best_state.items():
            getattr(net, name).load_state_dict(sd)
        del optimizer, scheduler, train_loader, val_loader
        torch.cuda.empty_cache()
        self.net = net.eval()
        self.info = {"best_epoch": best_epoch, "val_loss": round(best_loss, 4)}
        return self

    def predict(self, data):
        return predict_loader(self.net, make_loader(self.inputs(data), None, 64, self.workers), self.device)

    def save(self, folder):
        torch.save({"state_dict": {k: v.detach().cpu() for k, v in self.net.state_dict().items()},
                    "config": {"tail_blocks": self.tail_blocks, "weights": "IMAGENET1K_SWAG_E2E_V1", "size": SIZE}},
                   Path(folder) / "model.pt")

    @classmethod
    def load(cls, folder, workers=4):
        saved = torch.load(Path(folder) / "model.pt", map_location="cpu", weights_only=True)
        model = cls(tail_blocks=saved["config"]["tail_blocks"], workers=workers)
        net = PartialViT(model.tail_blocks, pretrained=False)
        net.load_state_dict(saved["state_dict"])
        model.net = net.to(model.device).eval()
        return model
