"""t-SNE visualization for extracted tumor budding vs. quasi-tumor budding feature sets."""

import argparse
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from sklearn.manifold import TSNE

warnings.simplefilter(action="ignore", category=FutureWarning)


def load_data(features_path, labels_path):
    features = torch.load(features_path, map_location="cpu").numpy()
    labels = torch.load(labels_path, map_location="cpu").numpy()
    return features, labels


def sample_each_class(features, labels, samples_per_class=400, seed=42):
    rng = np.random.default_rng(seed)
    sampled_indices = []
    for label in np.unique(labels):
        label_indices = np.where(labels == label)[0]
        k = min(samples_per_class, len(label_indices))
        sampled_indices.extend(rng.choice(label_indices, size=k, replace=False))
    sampled_indices = np.array(sampled_indices)
    rng.shuffle(sampled_indices)
    return features[sampled_indices], labels[sampled_indices]


def parse_args():
    parser = argparse.ArgumentParser(description="Visualize one or more extracted feature sets with t-SNE.")
    parser.add_argument("--features", nargs="+", required=True, help="Paths to feature .pt files")
    parser.add_argument("--labels", nargs="+", required=True, help="Paths to matching label .pt files")
    parser.add_argument("--output", type=str, default="tsne_features.png", help="Output image path")
    parser.add_argument("--samples-per-class", type=int, default=400, help="Max samples per class per set")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    return parser.parse_args()


def main():
    args = parse_args()
    if len(args.features) != len(args.labels):
        raise ValueError("--features and --labels must contain the same number of paths.")

    features_list, labels_list = [], []
    for f_path, l_path in zip(args.features, args.labels):
        f, l = load_data(f_path, l_path)
        f, l = sample_each_class(f, l, samples_per_class=args.samples_per_class, seed=args.seed)
        features_list.append(f)
        labels_list.append(l)

    features_all = np.vstack(features_list)
    labels_all = np.concatenate(labels_list)
    domain_labels = np.concatenate([np.full(len(f), idx) for idx, f in enumerate(features_list)])

    tsne = TSNE(n_components=2, learning_rate="auto", init="pca", perplexity=30, random_state=args.seed)
    reduced = tsne.fit_transform(features_all)

    plt.figure(figsize=(10, 8))
    num_domains = len(features_list)
    combos = labels_all * num_domains + domain_labels
    unique_combos = np.unique(combos)
    palette = sns.color_palette("hsv", len(unique_combos))

    for i, combo in enumerate(unique_combos):
        idx = combos == combo
        cls_val = labels_all[idx][0]
        dom_val = domain_labels[idx][0]
        plt.scatter(
            reduced[idx, 0],
            reduced[idx, 1],
            label=f"Class {cls_val}, Set {dom_val}",
            alpha=0.6,
            color=palette[i],
        )

    plt.title("t-SNE Feature Visualization", fontsize=15, fontweight="bold")
    plt.xticks([])
    plt.yticks([])
    plt.legend(fontsize=10, loc="best")
    plt.tight_layout()

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300)
    print(f"Saved t-SNE visualization -> {output_path}")


if __name__ == "__main__":
    main()
