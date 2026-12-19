
import numpy as np
import torch

from nets.wscl import (
    make_skeleton_weight,
    WSCL_loss
)

# 构造模拟道路标签
mask = np.zeros((64, 64), dtype=np.uint8)

# 细小道路
mask[15:18, 5:59] = 1

# 较宽道路
mask[35:46, 5:59] = 1

# 生成宽度加权骨架
weight = make_skeleton_weight(mask)

print("权重图尺寸:", weight.shape)
print("最大权重:", weight.max())
print("骨架像素数:", np.count_nonzero(weight))

weights = torch.from_numpy(weight).unsqueeze(0)

# 模拟正确预测
road_logits = torch.where(
    torch.from_numpy(mask) == 1,
    5.0,
    -5.0
)

outputs = torch.stack(
    [-road_logits, road_logits], dim=0
).unsqueeze(0)

perfect_loss = WSCL_loss(outputs, weights)

# 模拟细小道路断裂
broken_outputs = outputs.clone()
broken_outputs[:, 0, 15:18, 25:35] = 5.0
broken_outputs[:, 1, 15:18, 25:35] = -5.0

broken_outputs.requires_grad_(True)

broken_loss = WSCL_loss(
    broken_outputs, weights
)

print("完整道路损失:", perfect_loss.item())
print("断裂道路损失:", broken_loss.item())

# 检查反向传播
broken_loss.backward()

assert broken_loss > perfect_loss
assert torch.isfinite(
    broken_outputs.grad
).all()

# 检查无道路样本
empty_loss = WSCL_loss(
    outputs, torch.zeros_like(weights)
)

assert empty_loss.item() == 0

print("无道路样本损失:", empty_loss.item())
print("WSCL测试通过！")
