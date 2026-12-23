"""Sliding-window inference, NMS merging, and AP evaluation on full-resolution H&E images."""

import argparse
import os
import re
from glob import glob

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
from tqdm import tqdm


def load_model(repo_dir, weight_path, device, conf=0.00002, iou=0.5, imgsz=640):
    """Load a local YOLOv5/TBDNet checkpoint via torch.hub."""
    model = torch.hub.load(repo_dir, "custom", path=weight_path, source="local")
    model.conf = conf
    model.iou = iou
    model.imgsz = imgsz
    model.to(device)
    return model


def split_image(image, patch_size=384, overlap=256):
    """Split a full image into overlapping square patches with zero-padding on borders."""
    stride = patch_size - overlap
    if stride <= 0:
        raise ValueError("patch_size must be strictly greater than overlap.")
    h, w = image.shape[:2]
    patches = []
    coordinates = []
    for y in range(0, h, stride):
        for x in range(0, w, stride):
            patch = image[y : y + patch_size, x : x + patch_size]
            if patch.shape[0] != patch_size or patch.shape[1] != patch_size:
                patch = cv2.copyMakeBorder(
                    patch,
                    0,
                    max(patch_size - patch.shape[0], 0),
                    0,
                    max(patch_size - patch.shape[1], 0),
                    cv2.BORDER_CONSTANT,
                    value=[0, 0, 0],
                )
            patches.append(patch)
            coordinates.append((x, y))
    return patches, coordinates


def run_detection_batch(
    model,
    patches,
    coordinates,
    img_shape,
    patch_size=384,
    central_ratio=1.0,
    target_class=0,
    batch_size=16,
):
    """Run batched detection on patches, map boxes back to full-image coordinates, and apply NMS."""
    all_detections = []
    central_size = int(patch_size * central_ratio)

    for i in range(0, len(patches), batch_size):
        batch_patches = patches[i : i + batch_size]
        batch_coords = coordinates[i : i + batch_size]
        batch_rgb = [cv2.cvtColor(patch, cv2.COLOR_BGR2RGB) for patch in batch_patches]
        results = model(batch_rgb)

        for patch_idx, result in enumerate(results.xyxy):
            detections = result.cpu().numpy()
            x_off, y_off = batch_coords[patch_idx]
            cx_min = x_off + (patch_size - central_size) // 2
            cy_min = y_off + (patch_size - central_size) // 2
            cx_max = cx_min + central_size
            cy_max = cy_min + central_size

            for x1, y1, x2, y2, conf, cls in detections:
                if int(cls) != target_class or conf < model.conf:
                    continue
                x1_f, y1_f = x1 + x_off, y1 + y_off
                x2_f, y2_f = x2 + x_off, y2 + y_off
                center_x = (x1_f + x2_f) / 2
                center_y = (y1_f + y2_f) / 2
                if cx_min <= center_x <= cx_max and cy_min <= center_y <= cy_max:
                    x1_f = max(0, min(x1_f, img_shape[1] - 1))
                    y1_f = max(0, min(y1_f, img_shape[0] - 1))
                    x2_f = max(0, min(x2_f, img_shape[1] - 1))
                    y2_f = max(0, min(y2_f, img_shape[0] - 1))
                    all_detections.append([x1_f, y1_f, x2_f, y2_f, conf, int(cls)])

    final_detections = []
    if all_detections:
        arr = np.array(all_detections)
        indices = cv2.dnn.NMSBoxes(arr[:, :4].tolist(), arr[:, 4].tolist(), model.conf, model.iou)
        if len(indices) > 0:
            for idx in np.array(indices).flatten():
                final_detections.append(arr[idx].tolist())
    return final_detections


def yolo_to_bbox(parts, img_w, img_h):
    _cls, xc, yc, w, h = map(float, parts[:5])
    x1 = (xc - w / 2) * img_w
    y1 = (yc - h / 2) * img_h
    x2 = (xc + w / 2) * img_w
    y2 = (yc + h / 2) * img_h
    return [x1, y1, x2, y2]


def compute_iou(box1, box2):
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area1 = max(0.0, box1[2] - box1[0]) * max(0.0, box1[3] - box1[1])
    area2 = max(0.0, box2[2] - box2[0]) * max(0.0, box2[3] - box2[1])
    union = area1 + area2 - inter
    return inter / union if union > 0 else 0.0


def compute_ap(recalls, precisions):
    """Compute interpolated Average Precision (all-point interpolation)."""
    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([max(precisions) if len(precisions) else 0.0], precisions, [0.0]))
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    indices = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[indices + 1] - mrec[indices]) * mpre[indices + 1]))


def draw_results(image, ground_truths, detections, gt_matched, iou_threshold):
    for gt in ground_truths:
        x1, y1, x2, y2 = map(int, gt)
        cv2.rectangle(image, (x1, y1), (x2, y2), (255, 0, 0), 2)
    for det in detections:
        x1, y1, x2, y2 = map(int, det[:4])
        conf = det[4]
        is_tp = any(
            compute_iou([x1, y1, x2, y2], gt) >= iou_threshold and matched
            for gt, matched in zip(ground_truths, gt_matched)
        )
        color = (0, 255, 0) if is_tp else (0, 0, 255)
        label = f"{'TP' if is_tp else 'FP'} {conf:.2f}"
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
        cv2.putText(image, label, (x1, max(12, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    for i, matched in enumerate(gt_matched):
        if not matched:
            x1, y1, x2, y2 = map(int, ground_truths[i])
            cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 255), 2)
    return image


def evaluate_weights(model, image_paths, labels_dir, output_dir, args):
    all_detections_info = []
    total_gts = 0

    for img_path in tqdm(image_paths, desc="Evaluating"):
        image = cv2.imread(img_path)
        if image is None:
            continue
        img_h, img_w = image.shape[:2]
        stem = os.path.splitext(os.path.basename(img_path))[0]
        txt_path = os.path.join(labels_dir, f"{stem}.txt")

        ground_truths = []
        if os.path.exists(txt_path):
            with open(txt_path, "r", encoding="utf-8") as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 5 and int(float(parts[0])) == args.target_class:
                        ground_truths.append(yolo_to_bbox(parts, img_w, img_h))

        patches, coords = split_image(image, patch_size=args.patch_size, overlap=args.overlap)
        dets = run_detection_batch(
            model,
            patches,
            coords,
            image.shape,
            patch_size=args.patch_size,
            central_ratio=args.central_ratio,
            target_class=args.target_class,
            batch_size=args.batch_size,
        )
        dets.sort(key=lambda d: d[4], reverse=True)

        gt_matched = [False] * len(ground_truths)
        for det in dets:
            max_iou = 0.0
            max_idx = -1
            for idx, gt in enumerate(ground_truths):
                if gt_matched[idx]:
                    continue
                iou = compute_iou(det[:4], gt)
                if iou > max_iou:
                    max_iou = iou
                    max_idx = idx
            if max_iou >= args.iou_threshold and max_idx != -1:
                gt_matched[max_idx] = True
                is_tp = 1
            else:
                is_tp = 0
            all_detections_info.append({"confidence": det[4], "is_tp": is_tp})

        total_gts += len(ground_truths)
        if args.save_vis:
            vis = draw_results(image.copy(), ground_truths, dets, gt_matched, args.iou_threshold)
            cv2.imwrite(os.path.join(output_dir, f"results_{os.path.basename(img_path)}"), vis)

    if total_gts == 0 or not all_detections_info:
        return 0.0

    all_detections_info.sort(key=lambda x: x["confidence"], reverse=True)
    tps = np.array([d["is_tp"] for d in all_detections_info], dtype=np.float64)
    fps = 1.0 - tps
    cum_tps = np.cumsum(tps)
    cum_fps = np.cumsum(fps)
    precisions = cum_tps / (cum_tps + cum_fps + 1e-16)
    recalls = cum_tps / (total_gts + 1e-16)
    return compute_ap(recalls, precisions)


def parse_args():
    parser = argparse.ArgumentParser(description="Sliding-window AP evaluation for TBDNet.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--weights", type=str, help="Path to a single .pt checkpoint")
    group.add_argument("--weights-dir", type=str, help="Directory of checkpoints (evaluates epoch*.pt or *.pt)")
    parser.add_argument("--images-dir", type=str, required=True, help="Directory of full-resolution test images")
    parser.add_argument("--labels-dir", type=str, required=True, help="Directory of YOLO .txt test labels")
    parser.add_argument("--output-dir", type=str, default="eval_results", help="Directory to save AP curve and visualizations")
    parser.add_argument("--repo-dir", type=str, default="tbdnet", help="Path to local YOLOv5/TBDNet repo directory")
    parser.add_argument("--patch-size", type=int, default=384, help="Sliding-window patch size")
    parser.add_argument("--overlap", type=int, default=256, help="Overlap pixels between adjacent patches")
    parser.add_argument("--central-ratio", type=float, default=1.0, help="Central crop retention ratio per patch")
    parser.add_argument("--target-class", type=int, default=0, help="Class ID to evaluate (0 = tumor budding)")
    parser.add_argument("--iou-threshold", type=float, default=0.2, help="IoU threshold for TP matching")
    parser.add_argument("--conf", type=float, default=0.00002, help="Confidence threshold")
    parser.add_argument("--nms-iou", type=float, default=0.5, help="NMS IoU threshold")
    parser.add_argument("--batch-size", type=int, default=16, help="Patch inference batch size")
    parser.add_argument("--device", type=str, default="", help="Device string (e.g. cuda:0 or cpu)")
    parser.add_argument("--save-vis", action="store_true", help="Save detection visualization images")
    return parser.parse_args()


def _sort_key(path):
    match = re.search(r"(\d+)", os.path.basename(path))
    return (0, int(match.group(1)), path) if match else (1, 0, path)


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"Using device: {device}")

    image_paths = []
    for ext in ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.tif", "*.tiff"):
        image_paths.extend(glob(os.path.join(args.images_dir, ext)))
    image_paths.sort()
    if not image_paths:
        raise FileNotFoundError(f"No images found in {args.images_dir}")

    if args.weights:
        weight_files = [args.weights]
    else:
        epoch_files = sorted(glob(os.path.join(args.weights_dir, "epoch*.pt")), key=_sort_key)
        weight_files = epoch_files if epoch_files else sorted(glob(os.path.join(args.weights_dir, "*.pt")), key=_sort_key)
        if not weight_files:
            raise FileNotFoundError(f"No .pt checkpoints found in {args.weights_dir}")

    ap_results = {}
    for weight_path in weight_files:
        name = os.path.splitext(os.path.basename(weight_path))[0]
        print(f"\n=== Evaluating {weight_path} ===")
        model = load_model(args.repo_dir, weight_path, device, conf=args.conf, iou=args.nms_iou)
        ap = evaluate_weights(model, image_paths, args.labels_dir, args.output_dir, args)
        ap_results[name] = ap
        print(f"{name} AP@{args.iou_threshold}: {ap:.4f}")

    if len(ap_results) > 1:
        plt.figure(figsize=(10, 6))
        plt.plot(range(len(ap_results)), list(ap_results.values()), marker="o")
        plt.xticks(range(len(ap_results)), list(ap_results.keys()), rotation=45, ha="right")
        plt.ylabel(f"AP@{args.iou_threshold}")
        plt.title("Sliding-Window Evaluation AP Across Checkpoints")
        plt.grid(True)
        plt.tight_layout()
        curve_path = os.path.join(args.output_dir, "ap_curve.png")
        plt.savefig(curve_path, dpi=150)
        print(f"Saved AP curve -> {curve_path}")

    print("\n=== Summary ===")
    for name, ap in ap_results.items():
        print(f"{name}: AP = {ap:.4f}")


if __name__ == "__main__":
    main()
