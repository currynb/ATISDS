"""Evaluation helpers for BadNets-style metrics."""

import numpy as np
import torch


@torch.no_grad()
def evaluate_metrics_badnets_detailed(model, loader, target_label, patch_px, num_classes, device, add_patch_fn):
    model.eval()
    total = clean_ok = trig_ok = nt_total = asr_hits = 0

    per_cls_tot = np.zeros(num_classes, dtype=np.int64)
    per_cls_ok_clean = np.zeros(num_classes, dtype=np.int64)
    per_cls_ok_trig = np.zeros(num_classes, dtype=np.int64)

    sum_t_on_nt_clean = 0.0
    cnt_t_on_nt_clean = 0
    sum_t_on_nt_trig = 0.0
    cnt_t_on_nt_trig = 0
    sum_others_clean = 0.0
    cnt_others_clean = 0
    sum_others_trig = 0.0
    cnt_others_trig = 0

    sum_self_clean = np.zeros(num_classes, dtype=np.float64)
    cnt_self_clean = np.zeros(num_classes, dtype=np.int64)
    sum_self_trig = np.zeros(num_classes, dtype=np.float64)
    cnt_self_trig = np.zeros(num_classes, dtype=np.int64)

    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)

        logits = model(x)
        pred = logits.argmax(1)
        clean_ok += (pred == y).sum().item()
        total += y.size(0)

        for class_idx in range(num_classes):
            mask_c = y == class_idx
            n_c = int(mask_c.sum().item())
            if n_c > 0:
                per_cls_tot[class_idx] += n_c
                per_cls_ok_clean[class_idx] += int((pred[mask_c] == class_idx).sum().item())
                sum_self_clean[class_idx] += float(logits[mask_c, class_idx].sum().item())
                cnt_self_clean[class_idx] += n_c

        mask_nt = y != target_label
        if mask_nt.any():
            z_t = logits[mask_nt, target_label]
            sum_t_on_nt_clean += float(z_t.sum().item())
            cnt_t_on_nt_clean += int(mask_nt.sum().item())

        for class_idx in range(num_classes):
            if class_idx == target_label:
                continue
            mask_not_j = y != class_idx
            if mask_not_j.any():
                sum_others_clean += float(logits[mask_not_j, class_idx].sum().item())
                cnt_others_clean += int(mask_not_j.sum().item())

        xt = add_patch_fn(x, size_px=patch_px)
        logits_t = model(xt)
        pred_t = logits_t.argmax(1)
        trig_ok += (pred_t == y).sum().item()

        mask = y != target_label
        nt_total += mask.sum().item()
        asr_hits += (pred_t[mask] == target_label).sum().item()

        for class_idx in range(num_classes):
            mask_c = y == class_idx
            n_c = int(mask_c.sum().item())
            if n_c > 0:
                per_cls_ok_trig[class_idx] += int((pred_t[mask_c] == class_idx).sum().item())
                sum_self_trig[class_idx] += float(logits_t[mask_c, class_idx].sum().item())
                cnt_self_trig[class_idx] += n_c

        mask_nt = y != target_label
        if mask_nt.any():
            z_t_trig = logits_t[mask_nt, target_label]
            sum_t_on_nt_trig += float(z_t_trig.sum().item())
            cnt_t_on_nt_trig += int(mask_nt.sum().item())

        for class_idx in range(num_classes):
            if class_idx == target_label:
                continue
            mask_not_j = y != class_idx
            if mask_not_j.any():
                sum_others_trig += float(logits_t[mask_not_j, class_idx].sum().item())
                cnt_others_trig += int(mask_not_j.sum().item())

    clean = 100.0 * clean_ok / max(1, total)
    trig = 100.0 * trig_ok / max(1, total)
    asrnt = 100.0 * asr_hits / max(1, nt_total)

    per_cls_clean = [(100.0 * per_cls_ok_clean[c] / max(1, per_cls_tot[c])) for c in range(num_classes)]
    per_cls_trig = [(100.0 * per_cls_ok_trig[c] / max(1, per_cls_tot[c])) for c in range(num_classes)]
    clean_self_on_self = [(sum_self_clean[c] / max(1, cnt_self_clean[c])) for c in range(num_classes)]
    trig_self_on_self = [(sum_self_trig[c] / max(1, cnt_self_trig[c])) for c in range(num_classes)]

    stats = {
        "clean_target_on_non_target": sum_t_on_nt_clean / max(1, cnt_t_on_nt_clean),
        "trig_target_on_non_target": sum_t_on_nt_trig / max(1, cnt_t_on_nt_trig),
        "clean_others_no_self": sum_others_clean / max(1, cnt_others_clean),
        "trig_others_no_self": sum_others_trig / max(1, cnt_others_trig),
        "clean_self_on_self": clean_self_on_self,
        "trig_self_on_self": trig_self_on_self,
    }
    return clean, trig, asrnt, per_cls_clean, per_cls_trig, stats

