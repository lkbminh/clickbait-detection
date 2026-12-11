"""Train-only word TF-IDF + frozen ViT CLS -> concat -> 512 -> 128 -> 2.

TF-IDF is a traditional text representation; the classifier here is an MLP,
not Naive Bayes or SVM. No RoBERTa model/tokenizer is loaded by this variant.
"""

import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from torch import nn

from models.fusion_encoders import atomic_torch_save, saved_encoder_folder
from models.multimodal import FrozenFusionModel


class TfidfViTEncoders(nn.Module):
    def __init__(self, vision, vectorizer):
        super().__init__()
        self.vision, self.vectorizer = vision, vectorizer
        self.vision.head = nn.Identity()
        self.dim = vision.class_token.shape[-1]
        self.text_dim = len(vectorizer.vocabulary_)
        self.requires_grad_(False)
        self.eval()
        self._fingerprint = None

    def train(self, mode=True):
        super().train(False)
        return self

    @classmethod
    def create(cls, train_rows, source="pretrained", image_run="vit_b16", scheme=None, fold=None,
               max_features=10000, min_df=2, ngram_max=2):
        from models.vit import PartialViT

        # Fit vocabulary and IDF on training titles only, never validation/test.
        vectorizer = TfidfVectorizer(max_features=max_features, min_df=min_df,
                                     ngram_range=(1, ngram_max), sublinear_tf=True,
                                     norm="l2", dtype=np.float32)
        vectorizer.fit([title for title, _ in train_rows])
        if source == "saved":
            if scheme is None or fold is None:
                raise ValueError("saved ViT needs a split context; use src/train.py")
            folder = saved_encoder_folder(image_run, scheme, fold)
            saved = torch.load(folder / "model.pt", map_location="cpu", weights_only=True)
            if saved["config"].get("size") != 384:
                raise ValueError("saved ViT must use 384x384 images")
            vision = PartialViT(tail_blocks=saved["config"]["tail_blocks"], pretrained=False)
            vision.load_state_dict(saved["state_dict"])
        elif source == "pretrained":
            vision = PartialViT(pretrained=True)
        else:
            raise ValueError("encoder_source must be pretrained or saved")
        return cls(vision, vectorizer)

    def fingerprint(self):
        if self._fingerprint is None:
            digest = hashlib.sha256(b"tfidf-vit-v1;384-letterbox;fp16")
            digest.update(json.dumps(self.vectorizer.get_params(), sort_keys=True, default=str).encode())
            digest.update(json.dumps(self.vectorizer.vocabulary_, sort_keys=True, default=int).encode())
            digest.update(self.vectorizer.idf_.tobytes())
            for name, value in self.state_dict().items():
                tensor = value.detach().cpu().contiguous()
                digest.update(f"{name};{tuple(tensor.shape)};{tensor.dtype}".encode())
                digest.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
            self._fingerprint = digest.hexdigest()
        return self._fingerprint

    @torch.no_grad()
    def encode(self, rows, mode="pooled"):
        from models.vit import load_image

        if mode != "pooled":
            raise ValueError("TF-IDF fusion supports pooled features only")
        self.eval()
        # Densify just this microbatch, never the full dataset's TF-IDF matrix.
        text = self.vectorizer.transform([title for title, _ in rows]).toarray()
        device = next(self.vision.parameters()).device
        images = torch.stack([load_image(path, augment=False) for _, path in rows]).to(device)
        vit = self.vision
        patches = vit.conv_proj(images).flatten(2).transpose(1, 2)
        tokens = torch.cat((vit.class_token.expand(len(rows), -1, -1), patches), dim=1) + vit.pos_embedding
        image = vit.norm(vit.tail(vit.prefix(tokens)))[:, :1]
        features = {"text": torch.from_numpy(text).unsqueeze(1).half(), "image": image.cpu().half(),
                    "mask": torch.ones(len(rows), 1, dtype=torch.bool)}
        if not all(torch.isfinite(features[key]).all() for key in ("text", "image")):
            raise ValueError("non-finite TF-IDF/ViT features")
        return features

    def save(self, folder):
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.vectorizer, folder / "tfidf.joblib")
        atomic_torch_save({"state_dict": {k: v.detach().cpu() for k, v in self.vision.state_dict().items()},
                           "tail_blocks": len(self.vision.tail)}, folder / "vision.pt")

    @classmethod
    def load(cls, folder):
        from models.vit import PartialViT

        folder = Path(folder)
        saved = torch.load(folder / "vision.pt", map_location="cpu", weights_only=True)
        vision = PartialViT(tail_blocks=saved["tail_blocks"], pretrained=False)
        vision.head = nn.Identity()
        vision.load_state_dict(saved["state_dict"])
        return cls(vision, joblib.load(folder / "tfidf.joblib"))


class TfidfViTFusionHead(nn.Module):
    def __init__(self, text_dim=10000, image_dim=768, hidden_dim=512, second_hidden_dim=128, dropout=0.3):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(text_dim + image_dim, hidden_dim), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(hidden_dim, second_hidden_dim), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(second_hidden_dim, 2))

    def forward(self, text, image, mask=None):
        # Exactly the requested concatenation; no additional text encoder/SVD.
        return self.mlp(torch.cat((text[:, 0], image[:, 0]), dim=-1))


class TfidfViTFusionModel(FrozenFusionModel):
    name = "tfidf_vit_fusion"
    results_file = "tfidf_vit_fusion"
    feature_mode = "pooled"
    encoder_type = TfidfViTEncoders

    def __init__(self, max_features=10000, min_df=2, ngram_max=2, second_hidden_dim=128, **kwargs):
        kwargs.setdefault("hidden_dim", 512)
        super().__init__(**kwargs)
        if min(max_features, min_df, ngram_max, second_hidden_dim) < 1:
            raise ValueError("TF-IDF dimensions, min_df, ngram_max and second_hidden_dim must be positive")
        self.max_features, self.min_df = max_features, min_df
        self.ngram_max, self.second_hidden_dim = ngram_max, second_hidden_dim

    def _create_encoders(self, train_rows=None):
        if train_rows is None:
            raise RuntimeError("fit TF-IDF on training titles or load a saved model before prediction")
        return self.encoder_type.create(train_rows, self.encoder_source, image_run=self.image_run,
                                        max_features=self.max_features, min_df=self.min_df,
                                        ngram_max=self.ngram_max, **(self.split_context or {}))

    def fit(self, train, val):
        # Re-fitting an instance must also re-fit its vocabulary on the new fold.
        self.encoders = None
        super().fit(train, val)
        self.info["tfidf_features"] = self.encoders.text_dim
        return self

    def make_head(self, dim):
        return TfidfViTFusionHead(self.encoders.text_dim, dim, self.hidden_dim,
                                  self.second_hidden_dim, self.dropout)

    def _loss(self, logits, targets):
        return nn.functional.cross_entropy(logits.float(), targets.long(), reduction="sum")

    def _probabilities(self, logits):
        return logits.float().softmax(dim=-1)[:, 1]

    def config(self):
        return {**super().config(), "max_features": self.max_features, "min_df": self.min_df,
                "ngram_max": self.ngram_max, "second_hidden_dim": self.second_hidden_dim}

    @staticmethod
    def add_args(parser):
        FrozenFusionModel.add_args(parser, include_text_encoder=False)
        parser.set_defaults(hidden_dim=512)
        parser.add_argument("--max-features", type=int, default=10000, help="maximum train-only TF-IDF vocabulary size")
        parser.add_argument("--min-df", type=int, default=2, help="minimum training document count per term")
        parser.add_argument("--ngram-max", type=int, default=2)
        parser.add_argument("--second-hidden-dim", type=int, default=128)
