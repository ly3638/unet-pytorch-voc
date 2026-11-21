"""DeepLabV3+ validation for this repository (Massachusetts Roads, VOC layout).

Usage:
 python get_miou_deeplabv3plus.py --weights logs/<your-dir>/best_epoch_weights.pth
This script requires the exact nets/deeplabv3plus.py architecture used for training.
"""
import argparse
import csv
import os

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm

from nets.deeplabv3plus import DeepLabV3Plus
from utils.utils import cvtColor, preprocess_input, resize_image


def make_parser():
    parser = argparse.ArgumentParser(description="Evaluate DeepLabV3+ on VOC validation split")
    parser.add_argument("--weights", default="logs/logs_deeplabv3plus_resnet50_random_50/best_epoch_weights.pth")
    parser.add_argument("--voc-path", default="VOCdevkit/VOC2007")
    parser.add_argument("--out-dir", default="miou_out/deeplabv3plus_resnet50_random_50")
    parser.add_argument("--input-size", type=int, default=512)
    parser.add_argument("--num-classes", type=int, default=2)
    return parser


def predict(model, image, device, size):
    image = cvtColor(image)
    orig_w, orig_h = image.size
    resized, nw, nh = resize_image(image, (size, size))
    array = preprocess_input(np.asarray(resized, dtype=np.float32))
    array = np.ascontiguousarray(np.transpose(array, (2, 0, 1))[None])
    batch = torch.from_numpy(array).to(device)
    with torch.no_grad():
        output = model(batch)
        if isinstance(output, (tuple, list)):
            raise TypeError("Model returned multiple outputs; use the segmentation logits head explicitly.")
        if isinstance(output, dict):
            raise TypeError("Model returned a dict; adapt this evaluator to the actual training model.")
        if output.ndim != 4 or output.shape[0] != 1:
            raise ValueError("Expected logits in [1, C, H, W], got {}".format(tuple(output.shape)))
        logits = output[0]
        probabilities = F.softmax(logits.permute(1, 2, 0), dim=-1).cpu().numpy()

    # Match this repository's unet.py/get_miou_png inference preprocessing.
    top, left = (size - nh) // 2, (size - nw) // 2
    probabilities = probabilities[top:top + nh, left:left + nw]
    probabilities = cv2.resize(probabilities, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
    return probabilities.argmax(axis=-1).astype(np.uint8)


def main():
    args = make_parser().parse_args()
    if args.num_classes != 2:
        raise ValueError("This road/background evaluator expects --num-classes 2")
    if not os.path.isfile(args.weights):
        raise FileNotFoundError("Checkpoint not found: {}. Specify your actual path with --weights.".format(args.weights))

    split_file = os.path.join(args.voc_path, "ImageSets", "Segmentation", "val.txt")
    with open(split_file, "r", encoding="utf-8") as handle:
        image_ids = [line.strip() for line in handle if line.strip()]
    if not image_ids:
        raise ValueError("val.txt is empty: " + split_file)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DeepLabV3Plus(num_classes=args.num_classes, pretrained=False)

    state = torch.load(args.weights, map_location="cpu")
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    if not isinstance(state, dict):
        raise TypeError("Expected a model state_dict checkpoint")
    if state and all(key.startswith("module.") for key in state):
        state = {key[len("module."):]: value for key, value in state.items()}
    model.load_state_dict(state, strict=True)
    model.to(device).eval()

    pred_dir = os.path.join(args.out_dir, "detection-results")
    os.makedirs(pred_dir, exist_ok=True)
    hist = np.zeros((args.num_classes, args.num_classes), dtype=np.int64)

    for image_id in tqdm(image_ids, desc="DeepLabV3+ validation"):
        image_path = os.path.join(args.voc_path, "JPEGImages", image_id + ".jpg")
        label_path = os.path.join(args.voc_path, "SegmentationClass", image_id + ".png")
        with Image.open(image_path) as im:
            pred = predict(model, im, device, args.input_size)
        with Image.open(label_path) as mask:
            gt = np.asarray(mask)
        if gt.ndim != 2 or gt.shape != pred.shape:
            raise ValueError("Invalid mask shape for {}: GT {}, prediction {}".format(image_id, gt.shape, pred.shape))
        valid = (gt >= 0) & (gt < args.num_classes)
        if not np.any(valid):
            raise ValueError("No valid pixels in mask: " + label_path)
        count = np.bincount(
            args.num_classes * gt[valid].astype(np.int64) + pred[valid].astype(np.int64),
            minlength=args.num_classes ** 2
        ).reshape(args.num_classes, args.num_classes)
        hist += count
        Image.fromarray(pred).save(os.path.join(pred_dir, image_id + ".png"))

    tp = np.diag(hist).astype(np.float64)
    true_count = hist.sum(1)
    predicted_count = hist.sum(0)
    iou = tp / np.maximum(true_count + predicted_count - tp, 1)
    precision = tp / np.maximum(predicted_count, 1)
    recall = tp / np.maximum(true_count, 1)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    accuracy = tp.sum() / max(hist.sum(), 1)
    class_names = ["_background_", "road"]

    print("\nCheckpoint: {}".format(args.weights))
    print("Validation images: {}".format(len(image_ids)))
    for i, name in enumerate(class_names):
        print("{}: IoU {:.2f}%, Precision {:.2f}%, Recall {:.2f}%, F1 {:.2f}%".format(
            name, 100 * iou[i], 100 * precision[i], 100 * recall[i], 100 * f1[i]))
    print("mIoU {:.2f}%, mPA {:.2f}%, Accuracy {:.2f}%".format(
        100 * iou.mean(), 100 * recall.mean(), 100 * accuracy))

    with open(os.path.join(args.out_dir, "metrics.csv"), "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["class", "IoU_percent", "Precision_percent", "Recall_percent", "F1_percent"])
        for i, name in enumerate(class_names):
            writer.writerow([name, *["{:.4f}".format(100 * v[i]) for v in (iou, precision, recall, f1)]])
        writer.writerow(["mIoU", "{:.4f}".format(100 * iou.mean()), "", "", ""])
        writer.writerow(["mPA", "", "", "{:.4f}".format(100 * recall.mean()), ""])
        writer.writerow(["Accuracy", "{:.4f}".format(100 * accuracy), "", "", ""])
    with open(os.path.join(args.out_dir, "confusion_matrix.csv"), "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["GT / prediction"] + class_names)
        for i, row in enumerate(hist):
            writer.writerow([class_names[i]] + row.tolist())
    print("Saved validation results under: " + args.out_dir)


if __name__ == "__main__":
    main()
