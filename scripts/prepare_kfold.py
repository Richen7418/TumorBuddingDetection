"""Organize dataset images and labels into YOLOv5 train/val/test splits for a given k-fold."""

import argparse
import json
import os
import shutil


def clear_directory(directory):
    """Remove all files and subdirectories inside ``directory``."""
    if not os.path.exists(directory):
        return
    for filename in os.listdir(directory):
        file_path = os.path.join(directory, filename)
        if os.path.isfile(file_path) or os.path.islink(file_path):
            os.unlink(file_path)
        elif os.path.isdir(file_path):
            shutil.rmtree(file_path)


def get_file_prefix(filename, length=10):
    """Return the first ``length`` characters of ``filename`` as the grouping key."""
    return filename[:length]


def prepare_fold(index_file, data_dir, output_dir, fold, prefix_length=10):
    """Copy images and labels belonging to ``fold`` into YOLOv5 directory layout."""
    with open(index_file, "r", encoding="utf-8") as f:
        fold_indices = json.load(f)

    fold_key = str(fold)
    if fold_key not in fold_indices:
        raise ValueError(f"Fold {fold_key} not found in {index_file}. Available: {sorted(fold_indices.keys())}")

    data = fold_indices[fold_key]
    all_files = sorted(os.listdir(data_dir))
    image_exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

    for split in ("train", "val", "test"):
        img_out = os.path.join(output_dir, "images", split)
        lbl_out = os.path.join(output_dir, "labels", split)
        clear_directory(img_out)
        clear_directory(lbl_out)
        os.makedirs(img_out, exist_ok=True)
        os.makedirs(lbl_out, exist_ok=True)

        prefix_set = {
            get_file_prefix(fname, prefix_length)
            for file_group in data[split]
            for fname in file_group
        }

        copied_imgs = 0
        copied_lbls = 0
        for filename in all_files:
            if get_file_prefix(filename, prefix_length) not in prefix_set:
                continue
            source_path = os.path.join(data_dir, filename)
            if not os.path.isfile(source_path):
                continue
            ext = os.path.splitext(filename)[1].lower()
            if ext in image_exts:
                shutil.copy2(source_path, os.path.join(img_out, filename))
                copied_imgs += 1
            elif ext == ".txt":
                shutil.copy2(source_path, os.path.join(lbl_out, filename))
                copied_lbls += 1

        print(f"[fold {fold_key} | {split}] copied {copied_imgs} images, {copied_lbls} labels -> {output_dir}")


def parse_args():
    parser = argparse.ArgumentParser(description="Prepare YOLOv5 k-fold dataset split from a JSON index file.")
    parser.add_argument("--index-file", type=str, required=True, help="Path to cross-validation JSON index file")
    parser.add_argument("--data-dir", type=str, required=True, help="Directory containing paired images and .txt labels")
    parser.add_argument("--output-dir", type=str, required=True, help="Output YOLOv5 dataset root directory")
    parser.add_argument("--fold", type=int, required=True, help="Fold index to prepare")
    parser.add_argument("--prefix-length", type=int, default=10, help="Filename prefix length used for slide matching")
    return parser.parse_args()


def main():
    args = parse_args()
    prepare_fold(args.index_file, args.data_dir, args.output_dir, args.fold, args.prefix_length)


if __name__ == "__main__":
    main()
