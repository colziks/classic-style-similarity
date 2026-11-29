"""Контрастивные лоссы (MLE)."""
import torch
import torch.nn.functional as F


def supcon_loss(features: torch.Tensor, labels: torch.Tensor, temperature: float = 0.1) -> torch.Tensor:
    """Supervised Contrastive Loss (Khosla et al., 2020).

    features: (B, D) — будут L2-нормированы; labels: (B,) — id авторов.
    Тянет вместе эмбеддинги одного автора, разносит разных.
    """
    features = F.normalize(features, dim=1)
    B = features.size(0)
    sim = features @ features.T / temperature
    self_mask = torch.eye(B, dtype=torch.bool, device=features.device)
    sim = sim.masked_fill(self_mask, float("-inf"))
    log_prob = sim - torch.logsumexp(sim, dim=1, keepdim=True)
    pos = (labels[:, None] == labels[None, :]) & ~self_mask
    n_pos = pos.sum(1)
    valid = n_pos > 0  # якоря без позитивов в батче пропускаем
    if not valid.any():
        return features.sum() * 0.0
    mean_log_prob_pos = (log_prob.masked_fill(~pos, 0.0)).sum(1)[valid] / n_pos[valid]
    return -mean_log_prob_pos.mean()


def batch_hard_triplet_loss(features: torch.Tensor, labels: torch.Tensor, margin: float = 0.3) -> torch.Tensor:
    """Альтернатива: triplet с batch-hard mining по косинусному расстоянию."""
    f = F.normalize(features, dim=1)
    dist = 1 - f @ f.T
    same = labels[:, None] == labels[None, :]
    eye = torch.eye(len(labels), dtype=torch.bool, device=f.device)
    hardest_pos = dist.masked_fill(~same | eye, float("-inf")).max(1).values
    hardest_neg = dist.masked_fill(same, float("inf")).min(1).values
    valid = torch.isfinite(hardest_pos) & torch.isfinite(hardest_neg)
    if not valid.any():
        return f.sum() * 0.0
    return F.relu(hardest_pos[valid] - hardest_neg[valid] + margin).mean()
