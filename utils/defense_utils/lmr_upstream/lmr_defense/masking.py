"""Feature collection and pruning mask helpers."""

import torch

from .modeling import unwrap


@torch.no_grad()
def collect_penult_feats_head(model, loader, device):
    feats = []
    labels = []
    head = unwrap(model).fc
    handle = head.register_forward_pre_hook(lambda mod, inp: feats.append(inp[0].detach().cpu()))
    model.eval().to(device)
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        _ = model(x)
        labels.append(y.cpu())
    handle.remove()
    features = torch.cat(feats, dim=0)
    targets = torch.cat(labels, dim=0).long()
    return features, targets


@torch.no_grad()
def build_target_mask_by_contrib(model, loader, target, lambda_useful=0.5, top_pct=0.3, device=None):
    device = device or next(model.parameters()).device
    features, labels = collect_penult_feats_head(model, loader, device)
    mask_nt = labels != target
    feats_nt = features[mask_nt]
    head = unwrap(model).fc
    weights = head.weight.detach().cpu()
    w_target = weights[target]

    if feats_nt.numel() == 0:
        print("[Mask] Non-target subset is empty; returning an all-ones mask.")
        return torch.ones_like(w_target)

    suspicious = (feats_nt * w_target.unsqueeze(0)).clamp(min=0).mean(dim=0)
    labels_nt = labels[mask_nt]
    useful = (feats_nt * weights[labels_nt]).clamp(min=0).mean(dim=0)

    score = suspicious - float(lambda_useful) * useful
    dim = score.numel()
    k = max(1, int(round(float(top_pct) * dim)))
    idx_desc = torch.argsort(score, descending=True)
    idx_block = idx_desc[:k]
    mask = torch.ones(dim)
    mask[idx_block] = 0.0
    print(f"[Mask] D={dim} | block={k} ({100.0 * k / dim:.1f}%) | score_mean={float(score.mean()):.4f}")
    return mask


def apply_masks_and_freeze_grad(model, target, mask_target_vec, col_mask_vec):
    head = unwrap(model).fc
    dim = head.in_features
    assert mask_target_vec.numel() == dim
    assert col_mask_vec.numel() == dim
    mt = mask_target_vec.to(head.weight.device)
    mc = col_mask_vec.to(head.weight.device)

    with torch.no_grad():
        head.weight[target] *= mt
        head.weight *= mc.view(1, -1)

    def weight_grad_hook(grad):
        grad = grad.clone()
        grad[target] *= mt
        grad *= mc.view(1, -1)
        return grad

    handle = head.weight.register_hook(weight_grad_hook)

    def enforce_mask():
        with torch.no_grad():
            head.weight[target] *= mt
            head.weight *= mc.view(1, -1)

    return enforce_mask, handle


def get_susp_pct_for_epoch(cfg, epoch: int):
    pct = float(cfg["SUSP_PCT"])
    sched = cfg["SUSP_PCT_SCHEDULE"]
    if sched:
        for e, value in sorted(sched, key=lambda item: item[0]):
            if epoch >= int(e):
                pct = float(value)
    return pct

