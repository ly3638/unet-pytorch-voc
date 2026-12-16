
import os
import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from PIL import Image

# 1. 数据集路径
dataset_path = (
    "/home/featurize/data/DeepGlobe_VOC_3078/VOC2007"
)

image_dir = os.path.join(dataset_path, "JPEGImages")
label_dir = os.path.join(dataset_path, "SegmentationClass")

# 2. DG-09 预测结果（58.23%）
pred09_dir = (
    "miou_out/deepglobe_vgg16_unet_50_pretrained_dice_lr2/"
    "detection-results"
)

# 3. DG-10 预测结果（58.53%）
pred10_dir = (
    "miou_out/deepglobe_vgg16_unet_50_pretrained_dice_lr2_aug/"
    "detection-results"
)

# 4. 对比图保存路径
save_dir = "miou_out/DG09_DG10_compare"
os.makedirs(save_dir, exist_ok=True)

# 5. 选择之前检查过的5张图片
image_ids = [
    "6281_01",
    "6281_03",
    "6281_04",
    "21009_02",
    "28606_02"
]

def road_iou(gt, pred):
    intersection = np.sum(gt & pred)
    union = np.sum(gt | pred)

    if union == 0:
        return float("nan")

    return intersection / union

def error_map(gt, pred):
    result = np.zeros(
        (*gt.shape, 3), dtype=np.uint8
    )

    # 绿色：正确识别
    result[gt & pred] = [0, 255, 0]

    # 红色：漏检
    result[gt & ~pred] = [255, 0, 0]

    # 蓝色：误检
    result[~gt & pred] = [0, 120, 255]

    return result

for name in image_ids:

    paths = [
        os.path.join(image_dir, name + ".jpg"),
        os.path.join(label_dir, name + ".png"),
        os.path.join(pred09_dir, name + ".png"),
        os.path.join(pred10_dir, name + ".png")
    ]

    if not all(os.path.isfile(p) for p in paths):
        print(name, "文件缺失")
        for p in paths:
            if not os.path.isfile(p):
                print("缺失路径:", p)
        continue

    image = np.array(
        Image.open(paths[0]).convert("RGB")
    )

    masks = [
        np.array(Image.open(p))
        for p in paths[1:]
    ]

    # 检查标签和预测图的类别编码
    if any(
        m.ndim != 2
        or m.shape != image.shape[:2]
        or not np.isin(m, [0, 1]).all()
        for m in masks
    ):
        print(name, "尺寸或像素值异常")
        continue

    gt, pred09, pred10 = [
        m == 1 for m in masks
    ]

    iou09 = road_iou(gt, pred09)
    iou10 = road_iou(gt, pred10)

    fig, axes = plt.subplots(
        1, 6, figsize=(21, 4)
    )

    axes[0].imshow(image)
    axes[0].set_title("Original Image")

    axes[1].imshow(
        gt, cmap="gray", vmin=0, vmax=1
    )
    axes[1].set_title("Ground Truth")

    axes[2].imshow(
        pred09, cmap="gray", vmin=0, vmax=1
    )
    axes[2].set_title(f"DG-09 IoU: {iou09:.2%}")

    axes[3].imshow(
        pred10, cmap="gray", vmin=0, vmax=1
    )
    axes[3].set_title(f"DG-10 IoU: {iou10:.2%}")

    axes[4].imshow(error_map(gt, pred09))
    axes[4].set_title("DG-09 Error")

    axes[5].imshow(error_map(gt, pred10))
    axes[5].set_title("DG-10 Error")

    for ax in axes:
        ax.axis("off")

    fig.suptitle(name)
    plt.tight_layout()

    plt.savefig(
        os.path.join(save_dir, name + "_compare.png"),
        dpi=150,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(
        f"{name}: "
        f"DG-09={iou09:.2%}, "
        f"DG-10={iou10:.2%}"
    )

print("检查完成！")
print("保存路径:", save_dir)
