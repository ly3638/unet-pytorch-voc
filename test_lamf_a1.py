
import torch

from nets.unet import Unet as BaseUnet
from nets.unet_lamf import Unet as LAMFUnet


def count_params(model):
    return sum(p.numel() for p in model.parameters())


# 原始 U-Net
baseline = BaseUnet(
    num_classes=2,
    pretrained=False,
    backbone="vgg"
)

# LAMF-Adaptive
lamf = LAMFUnet(
    num_classes=2,
    pretrained=False,
    backbone="vgg",
    mode="adaptive"
)

base_params = count_params(baseline)
lamf_params = count_params(lamf)

print("=" * 50)
print("Baseline Params: %.4f M" % (base_params / 1e6))
print("LAMF Params: %.4f M" % (lamf_params / 1e6))

reduction = (1 - lamf_params / base_params) * 100

print("Params Reduction: %.2f%%" % reduction)

# 检查输出尺寸
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

lamf = lamf.to(device)
lamf.eval()

x = torch.randn(1, 3, 512, 512).to(device)

with torch.no_grad():
    y = lamf(x)

print("=" * 50)
print("Input shape:", x.shape)
print("Output shape:", y.shape)

assert y.shape == (1, 2, 512, 512)

print("LAMF network test passed!")
