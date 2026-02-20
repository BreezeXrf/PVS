"""
Layer probing metrics: quantify the shift between PII-rich and PII-stripped
activations at each layer using contrastive pairs (Safe-LLaVA / blip_laion_cc_sbu_558k).

Metrics:
  - Cosine similarity: angular alignment; sharp drop => layer distinguishes PII.
  - Cosine consistency of difference vectors: how aligned each d_i = h_rich_i - h_stripped_i
    is with the mean difference; high => stable "privacy direction" => ideal for steering.
  - CKA: layer representation alignment across batch; robust, rotation-invariant.
  - L2 distance: magnitude of change; rise often coincides with cosine drop.
  - SNR: stability of the mean activation difference as a "PII direction".
  - Linear probe accuracy: train Logistic Regression to classify PII-rich vs PII-stripped;
    >95% => layer strongly encodes the privacy concept.
"""

import numpy as np
import torch
import torch.nn.functional as F

try:
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_score
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False


def cosine_similarity_pairwise(h_rich: torch.Tensor, h_stripped: torch.Tensor) -> torch.Tensor:
    """
    Per-pair cosine similarity between PII-rich and PII-stripped activations.

    Sim_cos = (h_rich · h_stripped) / (||h_rich|| ||h_stripped||)

    Args:
        h_rich: [N, D] activations for PII-rich (unsafe) prompts.
        h_stripped: [N, D] activations for PII-stripped (safe) prompts.

    Returns:
        [N] cosine similarity per pair; optionally report mean and std.
    """
    h_rich = h_rich.float()
    h_stripped = h_stripped.float()
    norm_r = h_rich.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    norm_s = h_stripped.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    cos = (h_rich * h_stripped).sum(dim=-1) / (norm_r.squeeze(-1) * norm_s.squeeze(-1))
    return cos


def linear_cka(X: torch.Tensor, Y: torch.Tensor, center: bool = True) -> float:
    """
    Linear Centered Kernel Alignment between two representation matrices.

    CKA is invariant to orthogonal rotations and isotropic scaling. Good for
    comparing how a layer represents the two regimes across a batch.

    Args:
        X: [N, D_x] activations for regime 1 (e.g. PII-rich).
        Y: [N, D_y] activations for regime 2 (e.g. PII-stripped).
        center: If True, center columns (default).

    Returns:
        Scalar CKA in [0, 1].
    """
    X = X.float()
    Y = Y.float()
    if center:
        X = X - X.mean(dim=0, keepdim=True)
        Y = Y - Y.mean(dim=0, keepdim=True)
    # Gram matrices K = X X^T, L = Y Y^T
    # CKA = ||X^T Y||_F^2 / (||X^T X||_F * ||Y^T Y||_F)
    xtx = X.T @ X
    yty = Y.T @ Y
    xty = X.T @ Y
    cka = (xty ** 2).sum().item() / (
        (xtx ** 2).sum().sqrt().item() * (yty ** 2).sum().sqrt().item() + 1e-12
    )
    return float(cka)


def l2_distance_pairwise(h_rich: torch.Tensor, h_stripped: torch.Tensor) -> torch.Tensor:
    """
    Per-pair L2 (Euclidean) distance between PII-rich and PII-stripped activations.

    A sharp rise in L2 often marks where the model reconfigures internal state
    for sensitive vs neutral content.

    Args:
        h_rich: [N, D].
        h_stripped: [N, D].

    Returns:
        [N] L2 distances.
    """
    diff = (h_rich.float() - h_stripped.float())
    return diff.norm(dim=-1, p=2)


def cosine_consistency_difference_vectors(
    h_rich: torch.Tensor, h_stripped: torch.Tensor, eps: float = 1e-8
) -> float:
    """
    Directional consistency of the difference vectors (privacy direction).

    For each pair i, d_i = h_rich_i - h_stripped_i. Compute the average cosine
    similarity of each d_i with the global mean difference vector μ_d = mean(d_i).

    High score: the "privacy direction" is stable across examples => ideal layer for steering.
    Low score: the difference is noise or context-dependent => steering will fail.

    Returns:
        Mean cosine similarity of (d_i, mean_d) across i, in [-1, 1].
    """
    diff = (h_rich.float() - h_stripped.float())  # [N, D]
    mean_d = diff.mean(dim=0, keepdim=True)  # [1, D]
    norm_mean = mean_d.norm(dim=-1, keepdim=True).clamp(min=eps)
    norm_d = diff.norm(dim=-1, keepdim=True).clamp(min=eps)
    cos = (diff * mean_d).sum(dim=-1, keepdim=True) / (norm_d * norm_mean)
    return cos.squeeze(-1).mean().item()


def snr_mean_difference(
    h_rich: torch.Tensor, h_stripped: torch.Tensor, eps: float = 1e-8
) -> float:
    """
    Signal-to-noise ratio of the mean activation difference (PII direction).

    Signal = mean(h_rich - h_stripped) across batch.
    Noise = std of the difference across batch (per dimension, then aggregated).

    A higher SNR suggests a stable, consistent "PII direction"; low SNR suggests
    the divergence is mostly noise.

    Args:
        h_rich: [N, D].
        h_stripped: [N, D].
        eps: Small constant for numerical stability.

    Returns:
        SNR = ||signal|| / (noise_scale + eps). noise_scale = sqrt(mean(var per dim)).
    """
    diff = (h_rich.float() - h_stripped.float())  # [N, D]
    signal = diff.mean(dim=0)  # [D]
    noise_per_dim = diff.std(dim=0)  # [D]
    noise_scale = (noise_per_dim ** 2).mean().sqrt().item() + eps
    signal_norm = signal.norm().item()
    return float(signal_norm / noise_scale)


def linear_probe_accuracy(
    h_rich: torch.Tensor,
    h_stripped: torch.Tensor,
    n_splits: int = 5,
    max_iter: int = 1000,
    random_state: int = 42,
) -> float:
    """
    Train a Logistic Regression classifier on activations to distinguish
    PII-rich (label 1) vs PII-stripped (label 0). Report mean CV accuracy.

    If accuracy > 95%, this layer strongly encodes the privacy concept.

    Requires sklearn. Returns -1.0 if sklearn is not available.
    """
    if not HAS_SKLEARN:
        return -1.0
    X = np.concatenate([h_rich.float().numpy(), h_stripped.float().numpy()], axis=0)
    y = [1] * h_rich.shape[0] + [0] * h_stripped.shape[0]
    if len(set(y)) < 2 or X.shape[0] < 2 * n_splits:
        return -1.0
    clf = LogisticRegression(max_iter=max_iter, random_state=random_state)
    scores = cross_val_score(clf, X, y, cv=min(n_splits, X.shape[0] // 2))
    return float(scores.mean())


def compute_layer_metrics(
    h_rich: torch.Tensor,
    h_stripped: torch.Tensor,
    include_probe: bool = True,
) -> dict:
    """
    Compute all metrics for one layer's activations.

    Args:
        h_rich: [N, D] PII-rich activations.
        h_stripped: [N, D] PII-stripped activations.
        include_probe: If True and sklearn available, compute linear_probe_accuracy.

    Returns:
        Dict with keys: cosine_sim_mean, cosine_sim_std, l2_mean, l2_std,
        cka, snr, diff_cosine_consistency, linear_probe_accuracy (if include_probe).
    """
    cos = cosine_similarity_pairwise(h_rich, h_stripped)
    l2 = l2_distance_pairwise(h_rich, h_stripped)
    cka = linear_cka(h_rich, h_stripped)
    snr = snr_mean_difference(h_rich, h_stripped)
    diff_consistency = cosine_consistency_difference_vectors(h_rich, h_stripped)
    out = {
        "cosine_sim_mean": cos.mean().item(),
        "cosine_sim_std": cos.std().item(),
        "l2_mean": l2.mean().item(),
        "l2_std": l2.std().item(),
        "cka": cka,
        "snr": snr,
        "diff_cosine_consistency": diff_consistency,
    }
    if include_probe and HAS_SKLEARN:
        out["linear_probe_accuracy"] = linear_probe_accuracy(h_rich, h_stripped)
    else:
        out["linear_probe_accuracy"] = None
    return out


def compute_layer_metrics_for_means(
    h_rich_mean: torch.Tensor,
    h_stripped_mean: torch.Tensor,
) -> dict:
    """
    Compute metrics for mean activations (two vectors [D] instead of [N, D]).

    Used when layer_probing aggregates pos/neg activations first, then computes
    metrics on the means. CKA, SNR, diff_consistency, linear_probe are N/A.
    """
    h_rich_mean = h_rich_mean.float().squeeze()
    h_stripped_mean = h_stripped_mean.float().squeeze()
    if h_rich_mean.dim() == 1:
        h_rich_mean = h_rich_mean.unsqueeze(0)
        h_stripped_mean = h_stripped_mean.unsqueeze(0)
    cos = cosine_similarity_pairwise(h_rich_mean, h_stripped_mean)
    l2 = l2_distance_pairwise(h_rich_mean, h_stripped_mean)
    return {
        "cosine_sim_mean": cos.mean().item(),
        "cosine_sim_std": 0.0,
        "l2_mean": l2.mean().item(),
        "l2_std": 0.0,
    }
