"""IDAR (Iteratively Distilled Annotation Relocation) script for TBDNet.

Runs a trained detector on the training images and replaces human annotations
with matched model predictions (when IoU >= --iou-threshold), while retaining
unmatched ground-truth annotations. Optionally generates negative-masked copies
(--mask-matched) by filling matched regions with their local neighborhood mean.
"""

import argparse
import os

import cv2
import torch
from tqdm import tqdm


def calculate_iou(box1, box2):
    """Compute IoU between two boxes in [x1, y1, x2, y2] format."""
    x1_min, y1_min, x1_max, y1_max = box1
    x2_min, y2_min, x2_max, y2_max = box2
    inter_x_min = max(x1_min, x2_min)
    inter_y_min = max(y1_min, y2_min)
    inter_x_max = min(x1_max, x2_max)
    inter_y_max = min(y1_max, y2_max)
    inter_area = max(0, inter_x_max - inter_x_min) * max(0, inter_y_max - inter_y_min)
    box1_area = max(0, x1_max - x1_min) * max(0, y1_max - y1_min)
    box2_area = max(0, x2_max - x2_min) * max(0, y2_max - y2_min)
    union_area = box1_area + box2_area - inter_area
    return inter_area / union_area if union_area > 0 else 0.0


def load_yolo_model(repo_dir, weights, imgsz=640, conf=0.05, device=""):
    """Load a local YOLOv5 checkpoint via torch.hub."""
    model = torch.hub.load(repo_dir, "custom", path=weights, source="local")
    model.conf = conf
    model.imgsz = imgsz
    if device:
        model.to(device)
    return model


def relocate_image(image_path, label_path, model, output_image_path, output_label_path, mask_matched, iou_threshold):
    """Relocate annotations for a single image (or save its masked negative counterpart)."""
    img = cv2.imread(image_path)
    if img is None or not os.path.exists(label_path):
        return
    height, width = img.shape[:2]

    with open(label_path, "r", encoding="utf-8") as f:
        original_labels = [line for line in f.readlines() if line.strip()]

    results = model(image_path)
    detected_boxes = results.xywh[0].cpu().numpy()

    new_labels = []
    updated_indices = set()

    for detected_box in detected_boxes:
        x_center, y_center, w, h, _conf, cls = detected_box
        x_min_det = int(x_center - w / 2)
        y_min_det = int(y_center - h / 2)
        x_max_det = int(x_center + w / 2)
        y_max_det = int(y_center + h / 2)

        matched_idx = -1
        for idx, original_label in enumerate(original_labels):
            parts = original_label.strip().split()
            x_c_orig, y_c_orig, w_orig, h_orig = map(float, parts[1:5])
            x_min_orig = int((x_c_orig - w_orig / 2) * width)
            y_min_orig = int((y_c_orig - h_orig / 2) * height)
            x_max_orig = int((x_c_orig + w_orig / 2) * width)
            y_max_orig = int((y_c_orig + h_orig / 2) * height)

            iou = calculate_iou([x_min_det, y_min_det, x_max_det, y_max_det], [x_min_orig, y_min_orig, x_max_orig, y_max_orig])
            if iou >= iou_threshold:
                matched_idx = idx
                updated_indices.add(idx)
                break

        if matched_idx != -1:
            if not mask_matched:
                new_labels.append(f"{int(cls)} {x_center / width} {y_center / height} {w / width} {h / height}\n")
            else:
                border = 5
                x0 = max(0, x_min_det)
                y0 = max(0, y_min_det)
                x1 = min(width, x_max_det)
                y1 = min(height, y_max_det)
                if x1 > x0 and y1 > y0:
                    nb = img[max(0, y0 - border) : min(height, y1 + border), max(0, x0 - border) : min(width, x1 + border)]
                    img[y0:y1, x0:x1] = nb.mean(axis=(0, 1))

    for idx, original_label in enumerate(original_labels):
        if idx not in updated_indices:
            new_labels.append(original_label if original_label.endswith("\n") else original_label + "\n")

    if new_labels:
        os.makedirs(os.path.dirname(output_label_path), exist_ok=True)
        with open(output_label_path, "w", encoding="utf-8") as f:
            f.writelines(new_labels)
        if mask_matched:
            os.makedirs(os.path.dirname(output_image_path), exist_ok=True)
            cv2.imwrite(output_image_path, img)


def parse_args():
    parser = argparse.ArgumentParser(description="IDAR: Iteratively Distilled Annotation Relocation.")
    parser.add_argument("--weights", type=str, required=True, help="Path to trained YOLOv5 checkpoint (.pt)")
    parser.add_argument("--images-dir", type=str, required=True, help="Directory of input images")
    parser.add_argument("--labels-dir", type=str, required=True, help="Directory of input YOLO .txt labels")
    parser.add_argument("--output-dir", type=str, required=True, help="Output directory for relocated labels/images")
    parser.add_argument("--repo-dir", type=str, default="tbdnet", help="Path to local YOLOv5/TBDNet repo directory")
    parser.add_argument("--imgsz", type=int, default=640, help="Inference image size")
    parser.add_argument("--conf", type=float, default=0.05, help="Detection confidence threshold")
    parser.add_argument("--iou-threshold", type=float, default=0.5, help="IoU threshold for matching predictions to GT")
    parser.add_argument("--mask-matched", action="store_true", help="Mask matched TB regions to create _neg copies")
    parser.add_argument("--device", type=str, default="", help="Device string (e.g. cuda:0 or cpu)")
    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    model = load_yolo_model(args.repo_dir, args.weights, imgsz=args.imgsz, conf=args.conf, device=args.device)

    image_exts = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")
    image_names = sorted(f for f in os.listdir(args.images_dir) if f.lower().endswith(image_exts))

    for image_name in tqdm(image_names, desc="IDAR relocating annotations"):
        stem, ext = os.path.splitext(image_name)
        image_path = os.path.join(args.images_dir, image_name)
        label_path = os.path.join(args.labels_dir, f"{stem}.txt")

        suffix = "_neg" if args.mask_matched else ""
        out_img = os.path.join(args.output_dir, f"{stem}{suffix}{ext}")
        out_lbl = os.path.join(args.output_dir, f"{stem}{suffix}.txt")
        relocate_image(image_path, label_path, model, out_img, out_lbl, args.mask_matched, args.iou_threshold)


if __name__ == "__main__":
    main()
