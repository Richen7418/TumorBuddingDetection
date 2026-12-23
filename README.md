# TumorBuddingDetection (TBDNet)

[![MICCAI 2025](https://img.shields.io/badge/MICCAI-2025-blue.svg)](https://papers.miccai.org/)
[![License: GPL-3.0](https://img.shields.io/badge/License-GPL--3.0-green.svg)](LICENSE)

Official PyTorch implementation of **TBDNet** from the MICCAI 2025 paper:

> **Towards Accurate Tumor Budding Detection: A Benchmark Dataset and A Detection Approach Based on Implicit Annotation Standardization and Positive-Negative Feature Coupling**  
> Rui-Qing Sun, Zeng Fan, Boyang Dai, Yiyan Su, Qun Hao, Chuyang Ye, and Shaohui Zhang  
> *Beijing Institute of Technology & Shanxi Medical University*  
> Upstream repository: [J-F-AN/TumorBuddingDetection](https://github.com/J-F-AN/TumorBuddingDetection)

---

## Overview

Tumor budding (TB) is an independent adverse prognostic biomarker in colorectal cancer and related carcinomas, yet automated detection remains challenging due to inter-observer annotation inconsistencies and morphologically similar non-budding cell clusters.

This work introduces:

1. **TBDD (Tumor Budding Detection Dataset):** A public benchmark dataset of **410 H&E-stained histopathological images** with **3,968 expert bounding-box annotations** for tumor budding.
2. **TBDNet Framework**, built on YOLOv5 with two core components:
   - **IDAR (Iteratively Distilled Annotation Relocation):** Implicitly standardizes inconsistent expert bounding-box boundaries through iterative model-guided annotation relocation.
   - **RFDAR (Rotational Feature Decoupling and Recoupling):** Decouples positive tumor budding and hard-negative quasi-tumor budding representations into class-specific and shared subspaces via a frozen orthogonal QR rotation matrix with cross-reconstruction pretraining, then applies pairwise margin contrastive regularization during detector optimization.

---

## Repository Structure

```text
TumorBuddingDetection/
├── configs/
│   ├── tbdd_stage1.yaml          # 1-class dataset config (tumor budding)
│   └── tbdd_stage2.yaml          # 2-class dataset config (TB vs. quasi-TB)
├── scripts/
│   ├── prepare_kfold.py          # Build YOLOv5 train/val/test splits from fold JSON
│   ├── idar_relocate.py          # Stage 2a: IDAR iterative annotation relocation
│   ├── mine_hard_negatives.py    # Stage 2b: Construct 2-class positive/hard-negative labels
│   ├── extract_features.py       # Stage 3a: Extract intermediate target features
│   ├── train_rfdar.py            # Stage 3b: Pretrain RFDAR decomposition network
│   ├── eval_sliding_window.py    # Sliding-window full-image inference, NMS, and AP evaluation
│   └── visualize_tsne.py         # t-SNE feature distribution visualization
├── tbdnet/
│   ├── rfdar.py                  # Unified RFDAR module, FeatureExtractor, ContrastiveLoss
│   ├── train.py                  # Detector training (supports optional --rfdar-weights)
│   ├── val.py                    # YOLOv5 validation with per-class metric logging
│   ├── detect.py                 # Standard YOLOv5 inference
│   ├── export.py                 # Model export utility
│   ├── hubconf.py                # Local torch.hub entrypoint
│   ├── data/hyps/hyp.scratch-low.yaml
│   ├── models/                   # YOLOv5 architectures (yolov5s.yaml configured for nc=2)
│   └── utils/                    # YOLOv5 utilities
├── CITATION.cff
├── LICENSE                       # GNU GPL-3.0
├── README.md
└── requirements.txt
```

---

## Installation

Python 3.8+ and a CUDA-capable GPU are recommended.

```bash
conda create -n tbdnet python=3.10 -y
conda activate tbdnet
pip install -r requirements.txt
```

---

## Dataset Preparation

Organize each cross-validation fold in standard YOLOv5 layout:

```text
datasets/tbdd_stage1/
├── images/{train,val,test}/*.jpg
└── labels/{train,val,test}/*.txt
```

If starting from a flat directory of paired patches/images and a cross-validation JSON index file:

```bash
python scripts/prepare_kfold.py \
  --index-file path/to/cross_validation_index.json \
  --data-dir path/to/raw_patches \
  --output-dir datasets/tbdd_stage1 \
  --fold 0
```

Edit `configs/tbdd_stage1.yaml` and `configs/tbdd_stage2.yaml` so `path:` points to your prepared fold directories.

---

## Training Pipeline

### Stage 1: Train Baseline Single-Class Detector

Without `--rfdar-weights`, `tbdnet/train.py` runs standard YOLOv5 training:

```bash
python tbdnet/train.py \
  --weights yolov5s.pt \
  --cfg tbdnet/models/yolov5s.yaml \
  --data configs/tbdd_stage1.yaml \
  --epochs 100 \
  --batch-size 16 \
  --imgsz 640 \
  --project runs/stage1 \
  --name tbdd_fold0
```

### Stage 2: IDAR Relocation & Hard-Negative Mining

1. **IDAR iterative annotation relocation** (repeat iteratively across rounds as described in the paper):

```bash
python scripts/idar_relocate.py \
  --weights runs/stage1/tbdd_fold0/weights/best.pt \
  --images-dir datasets/tbdd_stage1/images/train \
  --labels-dir datasets/tbdd_stage1/labels/train \
  --output-dir datasets/tbdd_idar/labels/train \
  --iou-threshold 0.5
```

Pass `--mask-matched` to additionally generate neighborhood-mean masked negative copies (`_neg`).

2. **Mine hard-negative quasi-tumor budding boxes** (creates class `0`: tumor budding, class `1`: quasi-tumor budding):

```bash
python scripts/mine_hard_negatives.py \
  --weights runs/stage1/tbdd_fold0/weights/best.pt \
  --images-dir datasets/tbdd_stage1/images/train \
  --labels-dir datasets/tbdd_idar/labels/train \
  --output-labels-dir datasets/tbdd_stage2/labels/train \
  --iou-threshold 0.2 \
  --conf 0.05
```

Copy or symlink the corresponding `images/` and validation/test labels into `datasets/tbdd_stage2/`, then train a 2-class detector (`--data configs/tbdd_stage2.yaml`) to produce `runs/stage2/tbdd_fold0/weights/best.pt`.

### Stage 3: Extract Features & Pretrain RFDAR

```bash
python scripts/extract_features.py \
  --weights runs/stage2/tbdd_fold0/weights/best.pt \
  --data configs/tbdd_stage2.yaml \
  --output-dir features \
  --prefix fold0 \
  --layer-idx 23 \
  --imgsz 640

python scripts/train_rfdar.py \
  --features features/fold0_features.pt \
  --labels features/fold0_labels.pt \
  --output features/fold0_rfdar.pth \
  --hidden-dim 128 \
  --latent-dim 64 \
  --new-dim 256 \
  --epochs 100 \
  --batch-size 128 \
  --lr 1e-5
```

### Stage 4: Joint TBDNet Training with Positive-Negative Feature Coupling

```bash
python tbdnet/train.py \
  --weights yolov5s.pt \
  --cfg tbdnet/models/yolov5s.yaml \
  --data configs/tbdd_stage2.yaml \
  --rfdar-weights features/fold0_rfdar.pth \
  --feature-layer 23 \
  --contrastive-margin 1.2 \
  --contrastive-weight 1.5 \
  --epochs 100 \
  --batch-size 16 \
  --imgsz 640 \
  --project runs/tbdnet \
  --name tbdd_fold0
```

---

## Evaluation & Visualization

### Sliding-Window Full-Image AP Evaluation

Evaluate a single checkpoint or sweep across all checkpoints in a weights directory:

```bash
python scripts/eval_sliding_window.py \
  --weights runs/tbdnet/tbdd_fold0/weights/best.pt \
  --images-dir datasets/tbdd_stage2/images/test \
  --labels-dir datasets/tbdd_stage2/labels/test \
  --output-dir eval_results/fold0 \
  --patch-size 384 \
  --overlap 256 \
  --iou-threshold 0.2 \
  --nms-iou 0.5 \
  --save-vis
```

Replace `--weights` with `--weights-dir runs/tbdnet/tbdd_fold0/weights` to plot AP across epochs.

### Feature Distribution Visualization (t-SNE)

```bash
python scripts/visualize_tsne.py \
  --features features/fold0_features.pt \
  --labels features/fold0_labels.pt \
  --output eval_results/tsne_fold0.png \
  --samples-per-class 400
```

---

## Citation

If you find this code or dataset useful in your research, please consider citing:

```bibtex
@inproceedings{sun2025towards,
  title={Towards Accurate Tumor Budding Detection: A Benchmark Dataset and A Detection Approach Based on Implicit Annotation Standardization and Positive-Negative Feature Coupling},
  author={Sun, Rui-Qing and Fan, Zeng and Dai, Boyang and Su, Yiyan and Hao, Qun and Ye, Chuyang and Zhang, Shaohui},
  booktitle={Medical Image Computing and Computer Assisted Intervention -- MICCAI 2025},
  year={2025},
  publisher={Springer}
}
```

---

## Acknowledgements & License

This codebase is built upon [Ultralytics YOLOv5](https://github.com/ultralytics/yolov5) and is released under the **GNU General Public License v3.0 (GPL-3.0)**. See [LICENSE](LICENSE) for details.
