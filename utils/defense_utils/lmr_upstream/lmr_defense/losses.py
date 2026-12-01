"""Loss terms used during two-phase unlearning."""

import torch
import torch.nn.functional as F


def removal_margin_non_target(logits, y, target, margin=1.0):
    if logits.numel() == 0:
        return torch.zeros((), device=logits.device)
    mask = y != target
    if not mask.any():
        return torch.zeros((), device=logits.device)
    z = logits[mask]
    z_t = z[:, target]
    if target == 0:
        z_not, _ = torch.max(z[:, 1:], dim=1)
    elif target == z.size(1) - 1:
        z_not, _ = torch.max(z[:, :-1], dim=1)
    else:
        z_not, _ = torch.max(torch.cat([z[:, :target], z[:, target + 1 :]], dim=1), dim=1)
    return F.relu(z_t - z_not + float(margin)).mean()


def suppression_margin_target(logits, y, target, margin=0.5, only_if_correct=True):
    if logits.numel() == 0:
        return torch.zeros((), device=logits.device)
    mask_t = y == target
    if only_if_correct:
        pred = logits.argmax(1)
        mask_t = mask_t & (pred == target)
    if not mask_t.any():
        return torch.zeros((), device=logits.device)
    z = logits[mask_t]
    z_t = z[:, target]
    if target == 0:
        z_not, _ = torch.max(z[:, 1:], dim=1)
    elif target == z.size(1) - 1:
        z_not, _ = torch.max(z[:, :-1], dim=1)
    else:
        z_not, _ = torch.max(torch.cat([z[:, :target], z[:, target + 1 :]], dim=1), dim=1)
    return F.relu(z_t - z_not + float(margin)).mean()


def suppress_second_best(logits, y, margin=0.5):
    if logits.numel() == 0:
        return torch.zeros((), device=logits.device)
    zy = logits.gather(1, y.view(-1, 1)).squeeze(1)
    mask = torch.ones_like(logits, dtype=torch.bool)
    mask.scatter_(1, y.view(-1, 1), False)
    z_others = logits.masked_fill(~mask, float("-inf"))
    z2, _ = z_others.max(dim=1)
    return F.relu(z2 - zy + float(margin)).mean()

