
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet50


class ConvBNReLU(nn.Sequential):
    def __init__(self, in_channels, out_channels,
                 kernel_size=3, padding=1, dilation=1):
        super().__init__(
            nn.Conv2d(
                in_channels, out_channels,
                kernel_size=kernel_size,
                padding=padding,
                dilation=dilation,
                bias=False
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )


class ASPP(nn.Module):
    def __init__(self, in_channels=2048, out_channels=256):
        super().__init__()

        self.branches = nn.ModuleList([
            ConvBNReLU(in_channels, out_channels, 1, 0),
            ConvBNReLU(in_channels, out_channels, 3, 6, 6),
            ConvBNReLU(in_channels, out_channels, 3, 12, 12),
            ConvBNReLU(in_channels, out_channels, 3, 18, 18),
        ])

        self.global_pool = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            ConvBNReLU(in_channels, out_channels, 1, 0)
        )

        self.project = nn.Sequential(
            ConvBNReLU(out_channels * 5, out_channels, 1, 0),
            nn.Dropout2d(0.1)
        )

    def forward(self, x):
        size = x.shape[2:]

        features = [branch(x) for branch in self.branches]

        pooled = self.global_pool(x)
        pooled = F.interpolate(
            pooled, size=size,
            mode="bilinear", align_corners=False
        )

        features.append(pooled)
        return self.project(torch.cat(features, dim=1))


class DeepLabV3Plus(nn.Module):
    def __init__(self, num_classes=2, pretrained=False):
        super().__init__()

        # Torchvision 0.14.1 compatible
        # Output stride = 16
        backbone = resnet50(
            weights=None,
            replace_stride_with_dilation=[False, False, True]
        )

        self.stem = nn.Sequential(
            backbone.conv1,
            backbone.bn1,
            backbone.relu,
            backbone.maxpool
        )

        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3
        self.layer4 = backbone.layer4

        self.aspp = ASPP(2048, 256)

        self.low_level = ConvBNReLU(256, 48, 1, 0)

        self.decoder = nn.Sequential(
            ConvBNReLU(304, 256, 3, 1),
            ConvBNReLU(256, 256, 3, 1)
        )

        self.classifier = nn.Conv2d(
            256, num_classes, kernel_size=1
        )

        if pretrained:
            raise ValueError(
                "This implementation currently supports "
                "random initialization only."
            )

    def forward(self, x):
        input_size = x.shape[2:]

        x = self.stem(x)

        low_level_features = self.layer1(x)

        x = self.layer2(low_level_features)
        x = self.layer3(x)
        x = self.layer4(x)

        x = self.aspp(x)

        low_level_features = self.low_level(
            low_level_features
        )

        x = F.interpolate(
            x,
            size=low_level_features.shape[2:],
            mode="bilinear",
            align_corners=False
        )

        x = torch.cat([x, low_level_features], dim=1)
        x = self.decoder(x)
        x = self.classifier(x)

        return F.interpolate(
            x,
            size=input_size,
            mode="bilinear",
            align_corners=False
        )

    def freeze_backbone(self):
        for module in [
            self.stem, self.layer1, self.layer2,
            self.layer3, self.layer4
        ]:
            for param in module.parameters():
                param.requires_grad = False

    def unfreeze_backbone(self):
        for module in [
            self.stem, self.layer1, self.layer2,
            self.layer3, self.layer4
        ]:
            for param in module.parameters():
                param.requires_grad = True
