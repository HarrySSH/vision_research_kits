import yaml
from src.vrk.factory import build_from_dict


CFG = {
"model": {
"name": "BackboneHead",
"params": {
"backbone": "ResNeXt",
"head": "ClsHead",
"head_kwargs": {"num_classes": 1000, "in_dim": 2048}
}
}
}


def test_build_resnext():
    build_from_dict(CFG)