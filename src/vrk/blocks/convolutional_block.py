import torch.nn as nn
from ..layers.conv_bn_act import ConvBNAct
from ..layers.squeeze_excite import SqueezeExcite
from ..layers.droppath import DropPath
from ..registries import BLOCKS


@BLOCKS.register("ConvolutionalBlock")
class ConvolutionalBlock(nn.Module):
    """
    Implementation of the convolutional block
    """
    super().__init__(X, f, filters, stage, block, s = 2)

    F1, F2, F3 = filters

    X_shortcut = X

    # First component of main path 
    X = Conv2D(F1, (1, 1), strides = (s,s), name = conv_name_base + '2a',padding='valid', kernel_initializer = glorot_uniform(seed=0))(X)
    X = BatchNormalization(axis = 3, name = bn_name_base + '2a')(X)
    X = Activation('relu')(X)
    
    # Second component of main path
    X = Conv2D(F2, (f, f), strides = (1,1), name = conv_name_base + '2b',padding='same', kernel_initializer = glorot_uniform(seed=0))(X)
    X = BatchNormalization(axis = 3, name = bn_name_base + '2b')(X)
    X = Activation('relu')(X)

    # Third component of main path
    X = Conv2D(F3, (1, 1), strides = (1,1), name = conv_name_base + '2c',padding='valid', kernel_initializer = glorot_uniform(seed=0))(X)
    X = BatchNormalization(axis = 3, name = bn_name_base + '2c')(X)

    # Shortcut path
    X_shortcut = Conv2D(F3, (1, 1), strides = (s,s), name = conv_name_base + '1',padding='valid', kernel_initializer = glorot_uniform(seed=0))(X_shortcut)
    X_shortcut = BatchNormalization(axis = 3, name = bn_name_base + '1')(X_shortcut)

    # Adding shortcut value to main path and passing it through a RELU activation
    X = Add()([X_shortcut,X])
    X = Activation('relu')(X)
    
    return X







@BLOCKS.register("ResNeXtBottleneck")
class ResNeXtBottleneck(nn.Module):
def __init__(self, in_ch, out_ch, stride=1, cardinality=32, bottleneck=4, se=False, drop_path=0.0):
    super().__init__()
    mid = out_ch // bottleneck
    self.conv1 = ConvBNAct(in_ch, mid, k=1, s=1)
    self.conv2 = ConvBNAct(mid, mid, k=3, s=stride, groups=cardinality)
    self.conv3 = nn.Sequential(nn.Conv2d(mid, out_ch, 1, bias=False), nn.BatchNorm2d(out_ch))
    self.se = SqueezeExcite(out_ch) if se else nn.Identity()
    self.drop = DropPath(drop_path) if drop_path > 0 else nn.Identity()
    self.down = None
    if stride != 1 or in_ch != out_ch:
        self.down = nn.Sequential(nn.Conv2d(in_ch, out_ch, 1, stride, bias=False), nn.BatchNorm2d(out_ch))
        self.act = nn.ReLU(True)
    def forward(self, x):
        i = x
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.se(x)
        if self.down is not None:
        i = self.down(i)
        x = self.drop(x) + i
        return self.act(x)
