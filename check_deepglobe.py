from pathlib import Path

root = Path(
    "/home/featurize/data/DeepGlobe_VOC_512/VOC2007"
)

for split in ["train", "val", "test"]:
    txt_path = root / "ImageSets" / "Segmentation" / f"{split}.txt"

    if not txt_path.exists():
        print(f"{split}.txt 不存在")
        continue

    names = txt_path.read_text().splitlines()
    names = [name.strip() for name in names if name.strip()]

    missing_images = []
    missing_masks = []

    for name in names:
        image = root / "JPEGImages" / f"{name}.jpg"
        mask = root / "SegmentationClass" / f"{name}.png"

        if not image.exists():
            missing_images.append(name)

        if not mask.exists():
            missing_masks.append(name)

    print(f"\n========== {split} ==========")
    print("样本总数:", len(names))
    print("缺失原图:", len(missing_images))
    print("缺失标签:", len(missing_masks))
    print("缺失原图示例:", missing_images[:10])
    print("缺失标签示例:", missing_masks[:10])