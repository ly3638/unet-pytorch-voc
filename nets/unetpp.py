
import torch
import torch.nn as nn
import torch.nn.functional as F

from nets.vgg import VGG16


class ConvBlock(nn.Module):
    """两个卷积层组成的特征提取模块"""

    def __init__(self, in_channels, out_channels):
        super(ConvBlock, self).__init__()

        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),

            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.conv(x)


class UNetPlusPlus(nn.Module):
    """
    U-Net++ with VGG16 encoder.
    输入:  [B, 3, 512, 512]
    输出:  [B, num_classes, 512, 512]
    """

    def __init__(self, num_classes=2, pretrained=False):
        super(UNetPlusPlus, self).__init__()

        # VGG16 编码器
        self.vgg = VGG16(pretrained=pretrained)

        # 五层特征通道
        filters = [64, 128, 256, 512, 512]

        # U-Net++ 嵌套解码节点
        self.conv0_1 = ConvBlock(filters[0] + filters[1], 64)
        self.conv1_1 = ConvBlock(filters[1] + filters[2], 128)
        self.conv2_1 = ConvBlock(filters[2] + filters[3], 256)
        self.conv3_1 = ConvBlock(filters[3] + filters[4], 512)

        self.conv0_2 = ConvBlock(filters[0] + 64 + 128, 64)
        self.conv1_2 = ConvBlock(filters[1] + 128 + 256, 128)
        self.conv2_2 = ConvBlock(filters[2] + 256 + 512, 256)

        self.conv0_3 = ConvBlock(filters[0] + 64 + 64 + 128, 64)
        self.conv1_3 = ConvBlock(filters[1] + 128 + 128 + 256, 128)

        self.conv0_4 = ConvBlock(filters[0] + 64 + 64 + 64 + 128, 64)

        self.final = nn.Conv2d(64, num_classes, kernel_size=1)

        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

    def forward(self, inputs):

        # 编码器特征
        x0_0, x1_0, x2_0, x3_0, x4_0 = self.vgg(inputs)

        # 第一列嵌套连接
        x0_1 = self.conv0_1(torch.cat([
            x0_0,
            F.interpolate(x1_0, size=x0_0.shape[2:], mode="bilinear",
                          align_corners=True)
        ], dim=1))

        x1_1 = self.conv1_1(torch.cat([
            x1_0,
            F.interpolate(x2_0, size=x1_0.shape[2:], mode="bilinear",
                          align_corners=True)
        ], dim=1))

        x2_1 = self.conv2_1(torch.cat([
            x2_0,
            F.interpolate(x3_0, size=x2_0.shape[2:], mode="bilinear",
                          align_corners=True)
        ], dim=1))

        x3_1 = self.conv3_1(torch.cat([
            x3_0,
            F.interpolate(x4_0, size=x3_0.shape[2:], mode="bilinear",
                          align_corners=True)
        ], dim=1))

        # 第二列嵌套连接
        x0_2 = self.conv0_2(torch.cat([
            x0_0, x0_1,
            F.interpolate(x1_1, size=x0_0.shape[2:], mode="bilinear",
                          align_corners=True)
        ], dim=1))

        x1_2 = self.conv1_2(torch.cat([
            x1_0, x1_1,
            F.interpolate(x2_1, size=x1_0.shape[2:], mode="bilinear",
                          align_corners=True)
        ], dim=1))

        x2_2 = self.conv2_2(torch.cat([
            x2_0, x2_1,
            F.interpolate(x3_1, size=x2_0.shape[2:], mode="bilinear",
                          align_corners=True)
        ], dim=1))

        # 第三列嵌套连接
        x0_3 = self.conv0_3(torch.cat([
            x0_0, x0_1, x0_2,
            F.interpolate(x1_2, size=x0_0.shape[2:], mode="bilinear",
                          align_corners=True)
        ], dim=1))

        x1_3 = self.conv1_3(torch.cat([
            x1_0, x1_1, x1_2,
            F.interpolate(x2_2, size=x1_0.shape[2:], mode="bilinear",
                          align_corners=True)
        ], dim=1))

        # 第四列嵌套连接
        x0_4 = self.conv0_4(torch.cat([
            x0_0, x0_1, x0_2, x0_3,
            F.interpolate(x1_3, size=x0_0.shape[2:], mode="bilinear",
                          align_corners=True)
        ], dim=1))

        return self.final(x0_4)

    def freeze_backbone(self):
        for param in self.vgg.parameters():
            param.requires_grad = False

    def unfreeze_backbone(self):
        for param in self.vgg.parameters():
            param.requires_grad = True
