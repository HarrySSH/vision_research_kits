import torch.nn as nn
from ..layers.mhsa import MHSA
from ..layers.droppath import DropPath
from ..registries import BLOCKS


@BLOCKS.register("TransformerEncoder")
class TransformerEncoder(nn.Module):
    def __init__(self, dim, heads=6, mlp_ratio=4.0, drop=0.0, drop_path=0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = MHSA(dim, heads)
        self.drop_path = DropPath(drop_path) if drop_path > 0 else nn.Identity()
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
        nn.Linear(dim, int(dim * mlp_ratio)),
        nn.GELU(),
        nn.Dropout(drop),
        nn.Linear(int(dim * mlp_ratio), dim),
        )
    def forward(self, x):
        x = x + self.drop_path(self.attn(self.norm1(x)))
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x