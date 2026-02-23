import torch.nn as nn
from ..registries import HEADS


@HEADS.register("ClsHead")
class ClassificationHead(nn.Module):
def __init__(self, in_dim, num_classes, bias=True):
super().__init__()
self.fc = nn.Linear(in_dim, num_classes, bias=bias)
def forward(self, x):
return self.fc(x)
