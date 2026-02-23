import yaml
from .registries import MODELS


def build_from_dict(cfg: dict):
    model_name = cfg["model"]["name"]
    mcfg = cfg["model"]["params"]
    return MODELS.get(model_name)(**mcfg)


def build_from_yaml(path: str):
    with open(path, "r") as f:
    cfg = yaml.safe_load(f)
    return build_from_dict(cfg)