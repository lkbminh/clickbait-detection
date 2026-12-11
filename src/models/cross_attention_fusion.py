"""Heavy fusion: four bidirectional cross-attention blocks on frozen tokens.

Each block uses simultaneous text->image and image->text updates, followed by
separate feed-forward networks. There is no new within-modality self-attention.
With d=768, 12 heads, FFN=3072 and 4 blocks the trainable head has about 57M params.
"""

import torch
from torch import nn

from models.mlp_fusion import MLPFusionHead
from models.multimodal import FrozenFusionModel


class BidirectionalCrossAttention(nn.Module):
    def __init__(self, dim=768, heads=12, ffn_dim=3072, dropout=0.1):
        super().__init__()
        self.text_norm = nn.LayerNorm(dim)
        self.image_norm = nn.LayerNorm(dim)
        self.text_to_image = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.image_to_text = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.text_ffn_norm = nn.LayerNorm(dim)
        self.image_ffn_norm = nn.LayerNorm(dim)
        self.text_ffn = self._ffn(dim, ffn_dim, dropout)
        self.image_ffn = self._ffn(dim, ffn_dim, dropout)
        self.dropout = nn.Dropout(dropout)

    @staticmethod
    def _ffn(dim, hidden, dropout):
        return nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, dim))

    def forward(self, text, image, text_mask):
        # Padding must not become a key/value in the image->text direction.
        text = text.masked_fill(~text_mask.unsqueeze(-1), 0)
        tn, vn = self.text_norm(text), self.image_norm(image)
        dt = self.text_to_image(tn, vn, vn, need_weights=False)[0]
        dv = self.image_to_text(vn, tn, tn, key_padding_mask=~text_mask, need_weights=False)[0]
        text, image = text + self.dropout(dt), image + self.dropout(dv)
        text = text + self.dropout(self.text_ffn(self.text_ffn_norm(text)))
        image = image + self.dropout(self.image_ffn(self.image_ffn_norm(image)))
        return text.masked_fill(~text_mask.unsqueeze(-1), 0), image


class CrossAttentionFusionHead(nn.Module):
    def __init__(self, dim=768, hidden_dim=256, dropout=0.3, layers=4,
                 heads=12, ffn_dim=3072, attention_dropout=0.1):
        super().__init__()
        if layers < 1 or heads < 1 or dim % heads:
            raise ValueError("layers/heads must be positive and heads must divide the encoder dimension")
        self.blocks = nn.ModuleList([
            BidirectionalCrossAttention(dim, heads, ffn_dim, attention_dropout) for _ in range(layers)
        ])
        self.classifier = MLPFusionHead(dim, hidden_dim, dropout)

    def forward(self, text, image, text_mask):
        if text_mask.dtype != torch.bool or not text_mask[:, 0].all():
            raise ValueError("text_mask must be boolean with a valid <s> token in every row")
        for block in self.blocks:
            text, image = block(text, image, text_mask)
        return self.classifier(text, image, text_mask)


class CrossAttentionFusionModel(FrozenFusionModel):
    name = "cross_attention_fusion"
    results_file = "cross_attention_fusion"
    feature_mode = "tokens"

    def __init__(self, layers=4, heads=12, ffn_dim=3072, attention_dropout=0.1, **kwargs):
        kwargs.setdefault("batch_size", 4)
        kwargs.setdefault("lr", 1e-4)
        kwargs.setdefault("epochs", 20)
        super().__init__(**kwargs)
        if layers < 1 or heads < 1 or ffn_dim < 1 or not 0 <= attention_dropout < 1:
            raise ValueError("invalid cross-attention configuration")
        self.layers, self.heads, self.ffn_dim = layers, heads, ffn_dim
        self.attention_dropout = attention_dropout

    def make_head(self, dim):
        return CrossAttentionFusionHead(dim, self.hidden_dim, self.dropout, self.layers,
                                       self.heads, self.ffn_dim, self.attention_dropout)

    def config(self):
        return {**super().config(), "layers": self.layers, "heads": self.heads,
                "ffn_dim": self.ffn_dim, "attention_dropout": self.attention_dropout}

    @staticmethod
    def add_args(parser):
        FrozenFusionModel.add_args(parser)
        parser.set_defaults(batch_size=4, lr=1e-4, epochs=20, patience=5)
        parser.add_argument("--layers", type=int, default=4)
        parser.add_argument("--heads", type=int, default=12)
        parser.add_argument("--ffn-dim", type=int, default=3072)
        parser.add_argument("--attention-dropout", type=float, default=0.1)
