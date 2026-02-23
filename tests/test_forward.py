import torch
from src.vrk.factory import build_from_dict


CFG = {
"model": {
"name": "BackboneHead",
"params": {
"backbone": "ViT",
"head": "ClsHead",
"head_kwargs": {"num_classes": 1000, "in_dim": 192}
}
}
}


def test_forward_vit():
    model = build_from_dict(CFG)
    x = torch.randn(2,3,224,224)
    y = model(x)
    assert y.shape == (2, 1000)