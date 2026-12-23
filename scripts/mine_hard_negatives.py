"""Construct 2-class annotations (positive tumor budding vs. hard-negative quasi-tumor budding).

Runs a trained detector in batches across the training set and compares predictions
against ground-truth boxes via IoU:
- Matched detections (IoU >= --iou-threshold) -> class 0 (tumor budding)
- Unmatched detections (IoU < --iou-threshold) -> class 1 (quasi-tumor budding hard negative)
- Unmatched ground-truth boxes are retained as class 0.
"""

import argparse
import os
from glob import glob
from math import ceil

import cv2
import torch


def load_annotations(txt_path):
    boxes = []
    if not os.path.exists(txt_path):
        return boxes
    with open(txt_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 5:
                boxes.append(list(map(float, parts[:5])))
    return boxes


def xywh2xyxy(xywh, img_width, img_height):
    x_center, y_center, w, h = xywh
    x1 = int((x_center - w / 2) * img_width)
    y1 = int((y_center - h / 2) * img_height)
    x2 = int((x_center + w / 2) * img_width)
    y2 = int((y_center + h / 2) * img_height)
    return [x1, y1, x2, y2]


def compute_iou(box1, box2):
    x_left = max(box1[0], box2[0])
    y_top = max(box1[1], box2[1])
    x_right = min(box1[2], box2[2])
    y_bottom = min(box1[3], box2[3])
    if x_right < x_left or y_bottom < y_top:
        return 0.0
    inter_area = (x_right - x_left) * (y_bottom - y_top)
    box1_area = max(0, box1[2] - box1[0]) * max(0, box1[3] - box1[1])
    box2_area = max(0, box2[2] - box2[0]) * max(0, box2[3] - box2[1])
    union = float(box1_area + box2_area - inter_area)
    return inter_area / union if union > 0 else 0.0


def parse_args():
    parser = argparse.ArgumentParser(description="Mine hard-negative quasi-tumor budding boxes for 2-class training.")
    parser.add_argument("--weights", type=str, required=True, help="Path to Stage 1 / IDAR YOLOv5 checkpoint (.pt)")
    parser.add_argument("--images-dir", type=str, required=True, help="Directory containing training images")
    parser.add_argument("--labels-dir", type=str, required=True, help="Directory containing ground-truth YOLO labels")
    parser.add_argument("--output-labels-dir", type=str, required=True, help="Output directory for 2-class .txt labels")
    parser.add_argument("--vis-dir", type=str, default="", help="Optional directory to save visualization images")
    parser.add_argument("--repo-dir", type=str, default="tbdnet", help="Path to local YOLOv5/TBDNet repo directory")
    parser.add_argument("--imgsz", type=int, default=640, help="Inference image size")
    parser.add_argument("--conf", type=float, default=0.05, help="Detection confidence threshold")
    parser.add_argument("--iou-threshold", type=float, default=0.2, help="IoU threshold separating positives from hard negatives")
    parser.add_argument("--batch-size", type=int, default=16, help="Inference batch size")
    parser.add_argument("--device", type=str, default="cuda", help="Device string (e.g. cuda, cuda:0, or cpu)")
    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.output_labels_dir, exist_ok=True)
    if args.vis_dir:
        os.makedirs(args.vis_dir, exist_ok=True)

    device = args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu"
    model = torch.hub.load(args.repo_dir, "custom", path=args.weights, source="local")
    model.conf = args.conf
    model.to(device)

    image_paths = []
    for ext in ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.tif", "*.tiff"):
        image_paths.extend(glob(os.path.join(args.images_dir, ext)))
    image_paths.sort()

    total_batches = ceil(len(image_paths) / args.batch_size) if image_paths else 0
    for batch_idx in range(total_batches):
        batch_paths = image_paths[batch_idx * args.batch_size : (batch_idx + 1) * args.batch_size]
        print(f"Processing batch {batch_idx + 1}/{total_batches} ({len(batch_paths)} images)")

        try:
            results = model(batch_paths, size=args.imgsz)
            detections_batch = results.xyxy

            for img_idx, image_path in enumerate(batch_paths):
                img = cv2.imread(image_path)
                if img is None:
                    continue
                img_h, img_w = img.shape[:2]
                image_name = os.path.splitext(os.path.basename(image_path))[0]
                gt_boxes = load_annotations(os.path.join(args.labels_dir, f"{image_name}.txt"))
                gt_boxes_xyxy = [xywh2xyxy(box[1:], img_w, img_h) for box in gt_boxes]
                gt_matched = [False] * len(gt_boxes_xyxy)
                new_annotations = []

                if args.vis_dir:
                    for x1, y1, x2, y2 in gt_boxes_xyxy:
                        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)

                for det in detections_batch[img_idx].cpu().numpy():
                    x1, y1, x2, y2, _conf, _cls = det
                    x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                    det_box = [x1, y1, x2, y2]

                    max_iou = 0.0
                    max_idx = -1
                    for gt_idx, gt_box in enumerate(gt_boxes_xyxy):
                        iou = compute_iou(det_box, gt_box)
                        if iou > max_iou:
                            max_iou = iou
                            max_idx = gt_idx

                    if max_iou >= args.iou_threshold and max_idx != -1:
                        label = 0
                        color = (255, 0, 0)
                        gt_matched[max_idx] = True
                    else:
                        label = 1
                        color = (0, 0, 255)

                    xc = ((x1 + x2) / 2) / img_w
                    yc = ((y1 + y2) / 2) / img_h
                    bw = (x2 - x1) / img_w
                    bh = (y2 - y1) / img_h
                    new_annotations.append([label, xc, yc, bw, bh])

                    if args.vis_dir:
                        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
                        cv2.putText(img, f"{label}", (x1, max(10, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

                for gt_idx, matched in enumerate(gt_matched):
                    if not matched:
                        x1, y1, x2, y2 = gt_boxes_xyxy[gt_idx]
                        xc = ((x1 + x2) / 2) / img_w
                        yc = ((y1 + y2) / 2) / img_h
                        bw = (x2 - x1) / img_w
                        bh = (y2 - y1) / img_h
                        new_annotations.append([0, xc, yc, bw, bh])
                        if args.vis_dir:
                            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 255), 2)

                out_txt = os.path.join(args.output_labels_dir, f"{image_name}.txt")
                with open(out_txt, "w", encoding="utf-8") as f:
                    for ann in new_annotations:
                        f.write(f"{ann[0]} {ann[1]} {ann[2]} {ann[3]} {ann[4]}\n")

                if args.vis_dir:
                    cv2.imwrite(os.path.join(args.vis_dir, os.path.basename(image_path)), img)

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception as exc:
            print(f"Error processing batch {batch_idx + 1}: {exc}")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
