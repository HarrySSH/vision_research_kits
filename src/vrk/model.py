import torch.nn as nn
from .registries import MODELS, BACKBONES, HEADS


@MODELS.register("BackboneHead")
class BackboneHead(nn.Module):
    def __init__(self, backbone: str, head: str, head_kwargs: dict):
        super().__init__()
        self.backbone = BACKBONES.get(backbone)(**{})
        in_dim = getattr(self.backbone, "out_channels", head_kwargs.get("in_dim"))
        head_kwargs = {**head_kwargs, "in_dim": in_dim}
        self.head = HEADS.get(head)(**head_kwargs)
    def forward(self, x):
        x = self.backbone(x)
        return self.head(x)