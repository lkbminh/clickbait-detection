"""Light fusion: frozen RoBERTa <s> + frozen ViT CLS -> concat -> MLP."""

import torch
from torch import nn

from models.multimodal import FrozenFusionModel


class MLPFusionHead(nn.Module):
    def __init__(self, dim=768, hidden_dim=256, dropout=0.3):
        super().__init__()
        self.text_norm = nn.LayerNorm(dim)
        self.image_norm = nn.LayerNorm(dim)
        self.classifier = nn.Sequential(
            nn.Linear(2 * dim, hidden_dim), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, text, image, text_mask):
        features = torch.cat((self.text_norm(text[:, 0]), self.image_norm(image[:, 0])), dim=-1)
        return self.classifier(features).squeeze(-1)


class MLPFusionModel(FrozenFusionModel):
    name = "mlp_fusion"
    results_file = "mlp_fusion"
    feature_mode = "pooled"

    def make_head(self, dim):
        return MLPFusionHead(dim, self.hidden_dim, self.dropout)

    @staticmethod
    def add_args(parser):
        FrozenFusionModel.add_args(parser)
        parser.set_defaults(batch_size=64, lr=1e-3, epochs=30, patience=5)
