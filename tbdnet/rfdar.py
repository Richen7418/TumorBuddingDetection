"""Rotational Feature Decoupling and Recoupling (RFDAR) module for TBDNet.

This module implements:
- FeatureDecompositionNetwork: decouples target representations into
  class-specific (positive tumor budding vs. negative quasi-tumor budding)
  and shared latent subspaces via a frozen orthogonal QR rotation matrix,
  supporting cross-reconstruction pretraining (Stage 3) and frozen feature
  decomposition during detector optimization (Stage 4).
- FeatureExtractor: hook-based intermediate feature map extractor (instance-scoped).
- ContrastiveLoss: pairwise Euclidean margin contrastive loss.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class BlueMLP(nn.Module):
    """Encoder for positive sample (class 0: tumor budding) specific features."""

    def __init__(self, input_dim, hidden_dim, latent_dim):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
        )
        self.mu = nn.Linear(hidden_dim, latent_dim)
        self.log_var = nn.Linear(hidden_dim, latent_dim)

    def forward(self, x):
        hidden = self.model(x)
        return self.mu(hidden), self.log_var(hidden)


class OrangeMLP(nn.Module):
    """Encoder for negative sample (class 1: quasi-tumor budding) specific features."""

    def __init__(self, input_dim, hidden_dim, latent_dim):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
        )
        self.mu = nn.Linear(hidden_dim, latent_dim)
        self.log_var = nn.Linear(hidden_dim, latent_dim)

    def forward(self, x):
        hidden = self.model(x)
        return self.mu(hidden), self.log_var(hidden)


class SharedMLP(nn.Module):
    """Encoder for shared features across positive and negative samples."""

    def __init__(self, input_dim, hidden_dim, latent_dim):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
        )
        self.mu = nn.Linear(hidden_dim, latent_dim)
        self.log_var = nn.Linear(hidden_dim, latent_dim)

    def forward(self, x):
        hidden = self.model(x)
        return self.mu(hidden), self.log_var(hidden)


class DecoderMLP(nn.Module):
    """Decoder mapping concatenated (specific + shared) latent vectors back to input space."""

    def __init__(self, combined_latent_dim, hidden_dim, output_dim):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(combined_latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, x):
        return self.model(x)


class Direction_individual(nn.Module):
    """Frozen orthogonal QR rotation projection separating four latent subspaces."""

    def __init__(self, enc_a_dim, enc_x_dim, enc_d_dim, e_dim, new_dim=256):
        super().__init__()
        self.enc_a_dim = enc_a_dim
        self.enc_x_dim = enc_x_dim
        self.enc_d_dim = enc_d_dim
        self.e_dim = e_dim
        total_dim = enc_a_dim + enc_x_dim + enc_d_dim + e_dim
        self.weight = nn.Parameter(torch.randn(new_dim, total_dim), requires_grad=False)

    def forward(self, enc_a, enc_x, e, enc_d):
        # QR decomposition requires float32/float64 even under AMP autocast
        weight = (self.weight + 1e-8).float()
        Q, _ = torch.linalg.qr(weight)
        Q_T = Q.T.to(dtype=enc_a.dtype, device=enc_a.device)

        s1 = self.enc_a_dim
        s2 = s1 + self.enc_x_dim
        s3 = s2 + self.enc_d_dim

        direct_a = torch.matmul(enc_a, Q_T[0:s1, :])
        direct_x = torch.matmul(enc_x, Q_T[s1:s2, :])
        direct_d = torch.matmul(enc_d, Q_T[s2:s3, :])
        direct_e = torch.matmul(e, Q_T[s3:, :])

        return direct_a, direct_x, direct_e, direct_d


class FeatureDecompositionNetwork(nn.Module):
    """RFDAR feature decomposition and cross-reconstruction network.

    Args:
        input_dim: Channel dimension of extracted detector features (default: 512).
        hidden_dim: Hidden layer width of encoder MLPs (default: 128).
        latent_dim: Latent dimension per encoder branch before rotation (default: 64).
        new_dim: Projected orthogonal subspace dimension (default: 256).
    """

    def __init__(self, input_dim=512, hidden_dim=128, latent_dim=64, new_dim=256):
        super().__init__()
        self.blue_mlp = BlueMLP(input_dim, hidden_dim, latent_dim)
        self.orange_mlp = OrangeMLP(input_dim, hidden_dim, latent_dim)
        self.shared_mlp = SharedMLP(input_dim, hidden_dim, latent_dim)

        self.decoder2 = DecoderMLP(new_dim * 2, new_dim, input_dim)  # pos specific + neg shared -> neg
        self.decoder3 = DecoderMLP(new_dim * 2, new_dim, input_dim)  # neg specific + pos shared -> pos

        self.direction = Direction_individual(latent_dim, latent_dim, latent_dim, latent_dim, new_dim=new_dim)
        self.new_dim = new_dim

    def forward(self, x, labels, return_cross_recon=False):
        """Decompose features into class-specific and shared rotated representations.

        Args:
            x: Feature tensor of shape (N, input_dim).
            labels: Integer class labels of shape (N,), where 0 = positive and 1 = negative.
            return_cross_recon: If True, returns cross-reconstructed tensors and encoder
                statistics for Stage 3 RFDAR pretraining. If False, returns decomposed
                (specific_features, shared_features, reconstructed) aligned with input order
                for Stage 4 detector training.
        """
        idx0 = labels == 0
        idx1 = labels == 1

        x0 = x[idx0]
        x1 = x[idx1]

        mu0, log_var0 = self.blue_mlp(x0)
        mu1, log_var1 = self.orange_mlp(x1)
        mu_shared0, log_var_shared0 = self.shared_mlp(x0)
        mu_shared1, log_var_shared1 = self.shared_mlp(x1)

        mu0, mu1, mu_shared0, mu_shared1 = self.direction(mu0, mu1, mu_shared0, mu_shared1)

        if return_cross_recon:
            if mu0.size(0) > 0 and mu_shared1.size(0) > 0:
                z0_exp = mu0.unsqueeze(1).repeat(1, mu_shared1.size(0), 1)
                z_s1_exp = mu_shared1.unsqueeze(0).repeat(mu0.size(0), 1, 1)
                combined0 = torch.cat([z0_exp, z_s1_exp], dim=2).view(-1, mu0.size(1) + mu_shared1.size(1))
                reconstructed0_cross = self.decoder2(combined0)
            else:
                reconstructed0_cross = torch.empty((0, x.size(1)), device=x.device, dtype=x.dtype)

            if mu1.size(0) > 0 and mu_shared0.size(0) > 0:
                z1_exp = mu1.unsqueeze(1).repeat(1, mu_shared0.size(0), 1)
                z_s0_exp = mu_shared0.unsqueeze(0).repeat(mu1.size(0), 1, 1)
                combined1 = torch.cat([z1_exp, z_s0_exp], dim=2).view(-1, mu1.size(1) + mu_shared0.size(1))
                reconstructed1_cross = self.decoder3(combined1)
            else:
                reconstructed1_cross = torch.empty((0, x.size(1)), device=x.device, dtype=x.dtype)

            return (
                reconstructed0_cross,
                reconstructed1_cross,
                mu0,
                log_var0,
                mu1,
                log_var1,
            )

        out_dim = self.new_dim
        specific_features = torch.zeros((x.shape[0], out_dim), device=x.device, dtype=x.dtype)
        shared_features = torch.zeros((x.shape[0], out_dim), device=x.device, dtype=x.dtype)
        reconstructed = torch.zeros_like(x, device=x.device, dtype=x.dtype)

        if idx0.any():
            specific_features[idx0] = mu0.to(dtype=x.dtype)
            shared_features[idx0] = mu_shared0.to(dtype=x.dtype)
        if idx1.any():
            specific_features[idx1] = mu1.to(dtype=x.dtype)
            shared_features[idx1] = mu_shared1.to(dtype=x.dtype)

        return specific_features, shared_features, reconstructed


class ContrastiveLoss(nn.Module):
    """Margin-based pairwise contrastive loss in the decomposed feature space."""

    def __init__(self, margin=1.0):
        super().__init__()
        self.margin = margin

    def forward(self, output1, output2, label):
        distance = F.pairwise_distance(output1, output2)
        return torch.mean(
            (1 - label) * torch.pow(distance, 2)
            + label * torch.pow(torch.clamp(self.margin - distance, min=0.0), 2)
        )


class FeatureExtractor:
    """Instance-scoped forward-hook feature extractor (no module-level global state).

    Use ``with extractor.capture():`` around a forward pass so no hook remains
    attached to the model during validation, EMA updates, or checkpoint saving.
    """

    def __init__(self, model, target_layer, attach=False):
        self.model = model
        self.target_layer = target_layer
        self.last_features = None
        self._hook_handle = None
        if attach:
            self.attach()

    def _hook(self, module, inp, output):
        self.last_features = output

    def attach(self):
        """Attach the forward hook if not already attached."""
        if self._hook_handle is None:
            self._hook_handle = self.target_layer.register_forward_hook(self._hook)

    def remove(self):
        """Detach the forward hook."""
        if self._hook_handle is not None:
            self._hook_handle.remove()
            self._hook_handle = None

    def capture(self):
        """Context manager that attaches the hook only for the duration of a forward pass."""
        extractor = self

        class _CaptureContext:
            def __enter__(self):
                extractor.last_features = None
                extractor.attach()
                return extractor

            def __exit__(self, exc_type, exc_val, exc_tb):
                extractor.remove()
                return False

        return _CaptureContext()

    def __call__(self, x):
        with self.capture():
            self.model(x)
            if x.is_cuda:
                torch.cuda.synchronize()
            if self.last_features is None:
                raise RuntimeError("Failed to capture intermediate features; check --feature-layer index.")
            return self.last_features
