import torch
from torch import nn


class MTLFingerprintMLP(nn.Module):
    def __init__(self, n_tasks, dropout=0.2):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(2048, 1024), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(1024, 512), nn.ReLU(), nn.Dropout(dropout),
        )
        self.head = nn.Linear(512, n_tasks)

    def forward(self, x):
        return self.head(self.trunk(x.float()))


def masked_mtl_loss(pred, Y, M, row_weights=None, loss_mode="per_task_normalized"):
    mask = M.bool()
    Y_safe = torch.where(mask, Y, torch.zeros_like(Y))
    residual = torch.where(mask, pred - Y_safe, torch.zeros_like(Y))
    if row_weights is None:
        W = torch.ones((pred.shape[0], 1), dtype=pred.dtype, device=pred.device)
    else:
        W = row_weights.reshape(-1, 1).to(dtype=pred.dtype, device=pred.device)
    sq = residual.pow(2) * W
    if loss_mode == "pooled":
        denom = (mask.float() * W).sum()
        return sq.sum() / denom.clamp_min(1.0) if denom.item() > 0 else pred.sum() * 0.0
    # Default: per-task normalization prevents large auxiliary tasks from drowning rare mutant tasks.
    # If compound weights are uniform within a task they cancel in this normalized loss; that is expected.
    counts = (mask.float() * W).sum(dim=0)
    present = counts > 0
    if not present.any():
        return pred.sum() * 0.0
    task_losses = sq.sum(dim=0)[present] / counts[present]
    return task_losses.mean()
