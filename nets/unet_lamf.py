"""LAMF prototype for the VGG16 U-Net in ly3638/unet-pytorch-voc.
Place this file under the project's nets/ directory.
mode: lite (one scale), multi (uniform 3-scale), adaptive (spatial scale weights).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from nets.unet import Unet as BaseUnet


class LAMFUp(nn.Module):
    def __init__(self, in_size, out_size, mode='adaptive'):
        super().__init__()
        if mode not in ('lite', 'multi', 'adaptive'):
            raise ValueError('Unsupported LAMF mode: ' + mode)
        self.mode = mode
        hidden = out_size // 2
        self.reduce = nn.Sequential(
            nn.Conv2d(in_size, hidden, 1, bias=False),
            nn.GroupNorm(8, hidden), nn.ReLU(inplace=True))
        rates = (1,) if mode == 'lite' else (1, 2, 3)
        self.branches = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(hidden, hidden, 3, padding=d, dilation=d,
                          groups=hidden, bias=False),
                nn.GroupNorm(8, hidden), nn.ReLU(inplace=True))
            for d in rates])
        if mode == 'adaptive':
            self.scale_gate = nn.Conv2d(hidden, 3, 1)
        self.expand = nn.Sequential(
            nn.Conv2d(hidden, out_size, 1, bias=False),
            nn.GroupNorm(8, out_size), nn.ReLU(inplace=True))

    def forward(self, inputs1, inputs2):
        deep = F.interpolate(inputs2, size=inputs1.shape[-2:],
                             mode='bilinear', align_corners=True)
        x = self.reduce(torch.cat([inputs1, deep], dim=1))
        if self.mode == 'adaptive':
            w = torch.softmax(self.scale_gate(x), dim=1)
            y = self.branches[0](x) * w[:, 0:1]
            for i in range(1, 3):
                y = y + self.branches[i](x) * w[:, i:i+1]
        elif self.mode == 'multi':
            y = (self.branches[0](x) + self.branches[1](x)
                 + self.branches[2](x)) / 3.0
        else:
            y = self.branches[0](x)
        return self.expand(x + y)


class Unet(BaseUnet):
    def __init__(self, num_classes=21, pretrained=False, backbone='vgg',
                 mode='adaptive'):
        if backbone != 'vgg':
            raise ValueError('This prototype supports only the VGG16 backbone.')
        super().__init__(num_classes=num_classes, pretrained=pretrained,
                         backbone=backbone)
        self.up_concat4 = LAMFUp(1024, 512, mode)
        self.up_concat3 = LAMFUp(768, 256, mode)
        self.up_concat2 = LAMFUp(384, 128, mode)
        self.up_concat1 = LAMFUp(192, 64, mode)
