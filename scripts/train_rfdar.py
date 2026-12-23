"""Pretrain the RFDAR FeatureDecompositionNetwork via cross-reconstruction and KL divergence (Stage 3b)."""

import argparse
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
TBDNET_DIR = REPO_ROOT / "tbdnet"
if str(TBDNET_DIR) not in sys.path:
    sys.path.insert(0, str(TBDNET_DIR))


def kl_divergence(mu, z_var, mean, std):
    """Gaussian KL divergence between batch empirical latent stats and prior."""
    z_mean = z_var.mean(dim=0)
    z_std = z_var.std(dim=0) + 1e-6
    prior_dist = torch.distributions.Normal(mean, std)
    q_dist = torch.distributions.Normal(z_mean, z_std)
    return torch.distributions.kl_divergence(q_dist, prior_dist).sum()


def parse_args():
    parser = argparse.ArgumentParser(description="Train RFDAR feature decomposition network.")
    parser.add_argument("--features", type=str, required=True, help="Path to extracted features .pt tensor")
    parser.add_argument("--labels", type=str, required=True, help="Path to extracted labels .pt tensor")
    parser.add_argument("--output", type=str, required=True, help="Output path for trained RFDAR checkpoint (.pth)")
    parser.add_argument("--hidden-dim", type=int, default=128, help="Hidden layer dimension of encoders")
    parser.add_argument("--latent-dim", type=int, default=64, help="Latent dimension per branch before rotation")
    parser.add_argument("--new-dim", type=int, default=256, help="Orthogonal projection dimension")
    parser.add_argument("--batch-size", type=int, default=128, help="Training batch size")
    parser.add_argument("--epochs", type=int, default=100, help="Number of training epochs")
    parser.add_argument("--lr", type=float, default=1e-5, help="Adam learning rate")
    parser.add_argument("--weight-decay", type=float, default=1e-6, help="Adam weight decay")
    parser.add_argument("--alpha", type=float, default=1.0, help="Cross-reconstruction loss weight")
    parser.add_argument("--beta", type=float, default=1.0, help="KL divergence loss weight")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--device", type=str, default="", help="Device string (e.g. cuda:0 or cpu)")
    return parser.parse_args()


def main():
    from rfdar import FeatureDecompositionNetwork

    args = parse_args()
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(args.seed)

    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"Using device: {device}")

    features = torch.load(args.features, map_location=device).float()
    labels = torch.load(args.labels, map_location=device).long()

    if torch.isnan(features).any() or torch.isinf(features).any():
        raise ValueError("Features contain NaN or Inf values.")
    if (features.abs() > 1e6).any():
        raise ValueError("Features contain abnormally large values (> 1e6).")

    feature_mean = features.mean(dim=0)
    feature_std = features.std(dim=0).clamp_min(1e-6)
    features = (features - feature_mean) / feature_std

    dataloader = DataLoader(TensorDataset(features, labels), batch_size=args.batch_size, shuffle=True)
    input_dim = features.shape[1]
    print(f"Loaded features: {tuple(features.shape)}, input_dim={input_dim}")

    model = FeatureDecompositionNetwork(
        input_dim=input_dim,
        hidden_dim=args.hidden_dim,
        latent_dim=args.latent_dim,
        new_dim=args.new_dim,
    ).to(device)

    reconstruction_loss_fn = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    # Prior distribution parameters for positive (0), negative (1), and shared (2) subspaces
    prior_means = {
        0: torch.full((args.latent_dim,), 10.88, device=device),
        1: torch.full((args.latent_dim,), -7.69, device=device),
        2: torch.full((args.latent_dim,), 1.21, device=device),
    }
    prior_stds = {
        0: torch.full((args.latent_dim,), 3.99, device=device),
        1: torch.full((args.latent_dim,), 2.88, device=device),
        2: torch.full((args.latent_dim,), 3.54, device=device),
    }

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(args.epochs):
        model.train()
        total_loss = 0.0
        total_recon = 0.0
        total_kl = 0.0

        pbar = tqdm(dataloader, desc=f"Epoch {epoch + 1}/{args.epochs}", leave=False)
        for batch_features, batch_labels in pbar:
            batch_features = batch_features.to(device)
            batch_labels = batch_labels.to(device)
            optimizer.zero_grad()

            reconstructed0_cross, reconstructed1_cross, mu0, log_var0, mu1, log_var1 = model(
                batch_features, batch_labels, return_cross_recon=True
            )

            idx0 = batch_labels == 0
            idx1 = batch_labels == 1

            if reconstructed1_cross.numel() > 0 and idx0.any():
                target_positives = batch_features[idx0].repeat(mu1.size(0), 1)
                recon_loss0_cross = reconstruction_loss_fn(reconstructed1_cross, target_positives)
            else:
                recon_loss0_cross = torch.tensor(0.0, device=device)

            if reconstructed0_cross.numel() > 0 and idx1.any():
                target_negatives = batch_features[idx1].repeat(mu0.size(0), 1)
                recon_loss1_cross = reconstruction_loss_fn(reconstructed0_cross, target_negatives)
            else:
                recon_loss1_cross = torch.tensor(0.0, device=device)

            recon_loss = recon_loss0_cross + recon_loss1_cross

            kl_loss = torch.tensor(0.0, device=device)
            if idx0.any():
                kl_loss = kl_loss + kl_divergence(mu0, log_var0, prior_means[0], prior_stds[0])
                mu_s0, log_var_s0 = model.shared_mlp(batch_features[idx0])
                kl_loss = kl_loss + kl_divergence(mu_s0, log_var_s0, prior_means[2], prior_stds[2])
            if idx1.any():
                kl_loss = kl_loss + kl_divergence(mu1, log_var1, prior_means[1], prior_stds[1])
                mu_s1, log_var_s1 = model.shared_mlp(batch_features[idx1])
                kl_loss = kl_loss + kl_divergence(mu_s1, log_var_s1, prior_means[2], prior_stds[2])
            kl_loss = kl_loss / (3 * args.batch_size)

            loss = args.alpha * recon_loss + args.beta * kl_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            total_loss += loss.item()
            total_recon += recon_loss.item()
            total_kl += kl_loss.item()
            pbar.set_postfix({"Recon": f"{recon_loss.item():.4f}", "KL": f"{kl_loss.item():.4f}"})

        n_batches = max(1, len(dataloader))
        print(
            f"Epoch {epoch + 1}/{args.epochs} | "
            f"Total: {total_loss / n_batches:.4f} | "
            f"Recon: {total_recon / n_batches:.4f} | "
            f"KL: {total_kl / n_batches:.4f}"
        )
        torch.save(model.state_dict(), output_path)

    print(f"Saved RFDAR weights -> {output_path}")


if __name__ == "__main__":
    main()
