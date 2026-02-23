from typing import Callable, Dict


class Registry:
def __init__(self):
self._map: Dict[str, Callable] = {}
def register(self, name: str):
def deco(fn: Callable):
assert name not in self._map, f"Duplicate key {name}"
self._map[name] = fn
return fn
return deco
def get(self, name: str) -> Callable:
if name not in self._map:
raise KeyError(f"{name} not found. Available: {list(self._map)}")
return self._map[name]


LAYERS = Registry()
BLOCKS = Registry()
BACKBONES = Registry()
HEADS = Registry()
MODELS = Registry()`
