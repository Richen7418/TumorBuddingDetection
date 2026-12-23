"""Extract per-target intermediate feature vectors and labels from a trained detector (Stage 3a)."""

import argparse
import sys
from pathlib import Path

import torch
import yaml
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
TBDNET_DIR = REPO_ROOT / "tbdnet"
if str(TBDNET_DIR) not in sys.path:
    sys.path.insert(0, str(TBDNET_DIR))


def parse_args():
    parser = argparse.ArgumentParser(description="Extract target-level detector features for RFDAR pretraining.")
    parser.add_argument("--weights", type=str, required=True, help="Path to 2-class YOLOv5 checkpoint (.pt)")
    parser.add_argument("--data", type=str, required=True, help="Path to YOLOv5 dataset YAML config")
    parser.add_argument("--output-dir", type=str, default="features", help="Directory to save extracted .pt tensors")
    parser.add_argument("--prefix", type=str, default="tbdd", help="Filename prefix for saved features and labels")
    parser.add_argument("--layer-idx", type=int, default=23, help="YOLOv5 backbone/neck layer index to hook")
    parser.add_argument("--imgsz", type=int, default=640, help="Input image size")
    parser.add_argument("--batch-size", type=int, default=16, help="DataLoader batch size")
    parser.add_argument("--workers", type=int, default=8, help="DataLoader worker count")
    parser.add_argument("--device", type=str, default="", help="Device string (e.g. cuda:0 or cpu)")
    return parser.parse_args()


def main():
    args = parse_args()

    from models.experimental import attempt_load
    from rfdar import FeatureExtractor
    from utils.dataloaders import create_dataloader
    from utils.general import check_dataset, check_img_size

    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    save_dir = Path(args.output_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    model = attempt_load(args.weights)
    model.to(device).eval()

    target_layer = model.model[args.layer_idx]
    extractor = FeatureExtractor(model, target_layer)

    with open(args.data, "r", encoding="utf-8") as f:
        data_dict = yaml.safe_load(f)
    data_dict = check_dataset(data_dict)
    train_path = data_dict["train"]

    gs = int(max(model.stride))
    imgsz = check_img_size(args.imgsz, gs)
    dataloader, _ = create_dataloader(
        train_path,
        imgsz,
        args.batch_size,
        gs,
        single_cls=False,
        hyp=None,
        augment=False,
        cache=False,
        rect=True,
        rank=-1,
        workers=args.workers,
        pad=0.5,
        prefix="",
    )

    all_features = []
    all_labels = []

    for imgs, targets, _paths, _ in tqdm(dataloader, desc="Extracting target features"):
        imgs = imgs.to(device).float() / 255.0
        with torch.no_grad():
            feature_maps = extractor(imgs)

        fmap_h, fmap_w = feature_maps.shape[2:]
        for target in targets:
            img_idx = int(target[0].item())
            cls = int(target[1].item())
            x_center = float(target[2].item())
            y_center = float(target[3].item())
            x_fmap = min(max(int(x_center * fmap_w), 0), fmap_w - 1)
            y_fmap = min(max(int(y_center * fmap_h), 0), fmap_h - 1)

            all_features.append(feature_maps[img_idx, :, y_fmap, x_fmap].cpu())
            all_labels.append(cls)

    if not all_features:
        raise RuntimeError("No target features were extracted; check dataset paths and labels.")

    features_tensor = torch.stack(all_features)
    labels_tensor = torch.tensor(all_labels, dtype=torch.long)

    feat_path = save_dir / f"{args.prefix}_features.pt"
    lbl_path = save_dir / f"{args.prefix}_labels.pt"
    torch.save(features_tensor, feat_path)
    torch.save(labels_tensor, lbl_path)
    print(f"Saved features {tuple(features_tensor.shape)} -> {feat_path}")
    print(f"Saved labels   {tuple(labels_tensor.shape)} -> {lbl_path}")


if __name__ == "__main__":
    main()
