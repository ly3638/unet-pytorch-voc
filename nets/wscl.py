#道路断裂
import cv2
import numpy as np
import torch
import torch.nn.functional as F

from skimage.morphology import skeletonize


def make_skeleton_weight(mask, alpha=2.0):
    """
    根据道路标签生成宽度加权骨架图。
    mask: [H, W]，道路标签为1。
    """

    # 1. 提取道路区域
    road = (mask == 1).astype(np.uint8)

    # 2. 无道路时返回全零权重图
    if not road.any():
        return np.zeros_like(road, dtype=np.float32)

    # 3. 提取真实道路骨架
    skeleton = skeletonize(road.astype(bool))

    # 4. 距离变换，估计道路局部半径
    padded = np.pad(road, 1, mode="constant")

    distance = cv2.distanceTransform(
        padded,
        cv2.DIST_L2,
        cv2.DIST_MASK_PRECISE
    )[1:-1, 1:-1]

    # 5. 细小道路权重高，宽道路权重低
    radius = np.maximum(distance, 1.0)
    weight = 1.0 + alpha / radius

    # 6. 只保留骨架位置的权重
    skeleton_weight = weight * skeleton

    return skeleton_weight.astype(np.float32)


def WSCL_loss(outputs, skeleton_weights, eps=1e-6):
    """
    outputs: [B, 2, H, W]
    skeleton_weights: [B, H, W]
    """

    # 提取道路类别预测概率
    road_prob = torch.softmax(
        outputs.float(), dim=1
    )[:, 1]

    skeleton_weights = skeleton_weights.to(
        device=road_prob.device,
        dtype=road_prob.dtype
    )

    # 加权骨架漏检损失
    numerator = (
        skeleton_weights * (1.0 - road_prob)
    ).sum(dim=(1, 2))

    denominator = skeleton_weights.sum(
        dim=(1, 2)
    )

    # 无骨架样本不参与平均
    valid = denominator > 0

    loss = numerator / denominator.clamp_min(eps)

    return loss.sum() / valid.sum().clamp_min(1)
