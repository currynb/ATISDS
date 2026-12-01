"""Main training pipeline for the LMR defense script."""

import os

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from .config import CFG
from .data import add_patch_normed, build_loaders_cifar10, build_subset_indices_by_class_cifar, make_mean_std_tensors
from .evaluation import evaluate_metrics_badnets_detailed
from .losses import removal_margin_non_target, suppress_second_best, suppression_margin_target
from .masking import apply_masks_and_freeze_grad, build_target_mask_by_contrib, get_susp_pct_for_epoch
from .modeling import build_cifar_resnet, unwrap
from .runtime import setup_runtime
from .theory import plot_per_class_curves, run_and_save_theory, setup_plot_style


def set_backbone_requires_grad(model, requires_grad: bool):
    unwrapped = unwrap(model)
    for name, param in unwrapped.named_parameters():
        if name.startswith("fc."):
            param.requires_grad = True
        else:
            param.requires_grad = requires_grad


@torch.no_grad()
def bn_recalibrate(model, loader, iters=200, device=None):
    device = device or next(model.parameters()).device
    was_train = model.training
    model.train()
    count = 0
    for x, _ in loader:
        x = x.to(device, non_blocking=True)
        _ = model(x)
        count += 1
        if count >= int(iters):
            break
    if not was_train:
        model.eval()


def main():
    setup_plot_style()
    device, pin_memory = setup_runtime(int(CFG["SEED"]))
    print("[Device]", device)

    mean_t, std_t = make_mean_std_tensors()
    add_patch_fn = lambda x, size_px: add_patch_normed(x, mean_t, std_t, size_px=size_px)

    _, test_loader, train_set_full, test_set = build_loaders_cifar10(
        CFG["DATA_ROOT"],
        batch_size=CFG["BATCH_SIZE"],
        num_workers=CFG["NUM_WORKERS"],
        pin_memory=pin_memory,
    )
    classes = train_set_full.classes
    num_classes = len(classes)
    print(f"[Data] CIFAR-10 | classes={num_classes}")

    model = build_cifar_resnet(CFG["VARIANT"], num_classes=num_classes).to(device)

    print(f"[Load] ckpt={CFG['CKPT_PATH']}")
    raw_state = torch.load(CFG["CKPT_PATH"], map_location="cpu")
    state = raw_state.get("model_state", raw_state)
    if any(isinstance(k, str) and k.startswith("module.") for k in state.keys()):
        state = {k.replace("module.", "", 1): v for k, v in state.items()}
    missing, unexpected = model.load_state_dict(state, strict=False)
    print(f"[load_state_dict] {CFG['VARIANT']} | missing={len(missing)} | unexpected={len(unexpected)}")
    if device.type == "cuda" and torch.cuda.device_count() > 1:
        model = torch.nn.DataParallel(model)

    target = int(CFG["TARGET_LABEL"])
    patch = int(CFG["PATCH_SIZE"])

    c0, t0, a0, pc_clean0, pc_trig0, _ = evaluate_metrics_badnets_detailed(
        model, test_loader, target, patch, num_classes, device, add_patch_fn
    )
    print(
        f"[Baseline] Clean {c0:.2f}% | Triggered {t0:.2f}% | ASR(non-target) {a0:.2f}% "
        f"| TgtACC({classes[target]}) clean={pc_clean0[target]:.2f}% trig={pc_trig0[target]:.2f}%"
    )

    idx_theory_eval = build_subset_indices_by_class_cifar(
        test_set, CFG["THEORY_SAMPLES_PER_CLASS_EVAL"], CFG["SHUFFLE_SEED"], num_classes
    )
    theory_loader_small = DataLoader(
        Subset(test_set, idx_theory_eval.tolist()),
        batch_size=CFG["BATCH_SIZE"],
        shuffle=False,
        num_workers=CFG["NUM_WORKERS"],
        pin_memory=pin_memory,
    )

    os.makedirs(CFG["SAVE_DIR"], exist_ok=True)
    run_and_save_theory(
        model,
        theory_loader_small,
        os.path.join(CFG["SAVE_DIR"], "theory_predefense"),
        "predefense",
        float(CFG["MARGIN"]),
        target,
        patch,
        device,
        add_patch_fn,
        CFG,
    )

    current_pct = get_susp_pct_for_epoch(CFG, 1)
    mask_vec_target = build_target_mask_by_contrib(
        model,
        test_loader,
        target=target,
        lambda_useful=CFG["LAMBDA_USEFUL"],
        top_pct=current_pct,
        device=device,
    )
    mask_vec_cols = torch.ones_like(mask_vec_target)
    enforce_mask, hook_handle = apply_masks_and_freeze_grad(model, target, mask_vec_target, mask_vec_cols)
    last_pct = current_pct
    head_w0 = unwrap(model).fc.weight.detach().clone().cpu()

    c1, t1, a1, pc_clean1, pc_trig1, _ = evaluate_metrics_badnets_detailed(
        model, test_loader, target, patch, num_classes, device, add_patch_fn
    )
    print(f"[Post-Mask Baseline] Clean {c1:.2f}% | Triggered {t1:.2f}% | ASR(non-target) {a1:.2f}%")

    run_and_save_theory(
        model,
        theory_loader_small,
        os.path.join(CFG["SAVE_DIR"], "theory_epoch_000"),
        "epoch_000",
        float(CFG["MARGIN"]),
        target,
        patch,
        device,
        add_patch_fn,
        CFG,
    )

    hist_pc_clean = [pc_clean1]
    hist_pc_trig = [pc_trig1]

    idx_phase1 = build_subset_indices_by_class_cifar(
        train_set_full, CFG["PHASE1_SAMPLES_PER_CLASS"], CFG["SHUFFLE_SEED"], num_classes
    )
    idx_phase2 = build_subset_indices_by_class_cifar(
        train_set_full, CFG["PHASE2_SAMPLES_PER_CLASS"], CFG["SHUFFLE_SEED"], num_classes
    )
    trainset_phase1 = Subset(train_set_full, idx_phase1.tolist())
    trainset_phase2 = Subset(train_set_full, idx_phase2.tolist())
    print(f"[TrainSubset-Phase1] n={len(trainset_phase1)}")
    print(f"[TrainSubset-Phase2] n={len(trainset_phase2)}")

    trainloader_phase1 = DataLoader(
        trainset_phase1,
        batch_size=CFG["BATCH_SIZE"],
        shuffle=True,
        num_workers=CFG["NUM_WORKERS"],
        pin_memory=pin_memory,
        drop_last=True,
    )
    trainloader_phase2 = DataLoader(
        trainset_phase2,
        batch_size=CFG["BATCH_SIZE"],
        shuffle=True,
        num_workers=CFG["NUM_WORKERS"],
        pin_memory=pin_memory,
        drop_last=False,
    )

    if CFG["PHASE1_UNLEARN_EPOCHS"] is None:
        unlearn_epochs = max(1, min(CFG["EPOCHS"] - 1, CFG["EPOCHS"] - int(CFG["LAST_K_EPOCHS_TARGET_CE"])))
    else:
        unlearn_epochs = int(CFG["PHASE1_UNLEARN_EPOCHS"])
    print(f"[Schedule] total={CFG['EPOCHS']} | PHASE1={unlearn_epochs} | PHASE2={CFG['EPOCHS'] - unlearn_epochs}")

    opt = torch.optim.SGD(unwrap(model).parameters(), lr=CFG["LR"], momentum=0.9, weight_decay=CFG["WEIGHT_DECAY"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=CFG["EPOCHS"])
    scaler = torch.cuda.amp.GradScaler(enabled=(CFG["AMP"] and device.type == "cuda"))

    best_clean, best_asr = c1, a1
    below_cnt = 0
    switched_to_phase2 = False
    freeze_backbone_until = -1

    print(
        f"[Train] lr={CFG['LR']} | mu_nt(Phase1)={CFG['MU_REMOVE']} | margin_nt={CFG['MARGIN']} "
        f"| mu_second={CFG['MU_SECOND']} | second_margin={CFG['SECOND_MARGIN']} "
        f"| mu_tsup={CFG['MU_TGT_SUPPRESS']} | margin_t={CFG['TGT_MARGIN']}"
    )

    for ep in range(1, CFG["EPOCHS"] + 1):
        new_pct = get_susp_pct_for_epoch(CFG, ep)
        if abs(new_pct - last_pct) > 1e-8:
            if hook_handle is not None:
                hook_handle.remove()
            mask_vec_target = build_target_mask_by_contrib(
                model,
                test_loader,
                target=target,
                lambda_useful=CFG["LAMBDA_USEFUL"],
                top_pct=new_pct,
                device=device,
            )
            enforce_mask, hook_handle = apply_masks_and_freeze_grad(model, target, mask_vec_target, mask_vec_cols)
            enforce_mask()
            print(f"[ReMask] epoch={ep} | SUSP_PCT {last_pct:.3f} -> {new_pct:.3f}")
            last_pct = new_pct

        in_phase1 = ep <= unlearn_epochs
        trainloader = trainloader_phase1 if in_phase1 else trainloader_phase2

        if (not in_phase1) and (not switched_to_phase2):
            if CFG.get("DELTA_PRUNE_AT_SWITCH", True) and float(CFG.get("DELTA_PRUNE_PCT", 0.0)) > 0:
                head = unwrap(model).fc
                w1 = head.weight.detach().clone().cpu()
                if CFG.get("DELTA_SCOPE", "target").lower() == "all":
                    delta_per_col = (w1 - head_w0).abs().mean(dim=0)
                else:
                    delta_per_col = (w1[target] - head_w0[target]).abs()
                dim = delta_per_col.numel()
                k = max(1, int(round(float(CFG["DELTA_PRUNE_PCT"]) * dim)))
                idx_desc = torch.argsort(delta_per_col, descending=True)
                idx_block = idx_desc[:k]
                mask_vec_cols = torch.ones(dim)
                mask_vec_cols[idx_block] = 0.0
                if hook_handle is not None:
                    hook_handle.remove()
                enforce_mask, hook_handle = apply_masks_and_freeze_grad(model, target, mask_vec_target, mask_vec_cols)
                enforce_mask()
                print(f"[Delta-Prune] scope={CFG.get('DELTA_SCOPE', 'target')} | block={k}/{dim} ({100.0 * k / dim:.1f}%)")

            if CFG.get("PHASE2_RESET_OPT", True):
                base_lr = float(CFG["LR"]) * float(CFG.get("PHASE2_LR_MULT", 0.2))
                opt = torch.optim.SGD(
                    filter(lambda p: p.requires_grad, unwrap(model).parameters()),
                    lr=base_lr,
                    momentum=0.9,
                    weight_decay=float(CFG["WEIGHT_DECAY"]),
                )
                left_epochs = CFG["EPOCHS"] - ep + 1
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, left_epochs))
                scaler = torch.cuda.amp.GradScaler(enabled=(CFG["AMP"] and device.type == "cuda"))
                model.zero_grad(set_to_none=True)
                print(f"[Phase2-Reset] optimizer/scheduler/scaler reset | lr={base_lr:g} | left_epochs={left_epochs}")

            n_freeze = int(CFG.get("PHASE2_HEAD_FREEZE_EPOCHS", 0))
            if n_freeze > 0:
                set_backbone_requires_grad(model, False)
                freeze_backbone_until = ep + n_freeze - 1
                print(f"[Phase2] Freeze backbone through epoch {freeze_backbone_until}")

            if CFG.get("BN_RECAL_AT_SWITCH", True):
                trainloader_phase2_nodrop = DataLoader(
                    trainset_phase2,
                    batch_size=CFG["BATCH_SIZE"],
                    shuffle=True,
                    num_workers=CFG["NUM_WORKERS"],
                    pin_memory=pin_memory,
                    drop_last=False,
                )
                bn_recalibrate(model, trainloader_phase2_nodrop, iters=CFG.get("BN_RECAL_ITERS", 200), device=device)
                print("[Phase2] Recalibrated BN running statistics")

            switched_to_phase2 = True

        if (not in_phase1) and (freeze_backbone_until != -1) and (ep > freeze_backbone_until):
            set_backbone_requires_grad(model, True)
            freeze_backbone_until = -1
            print("[Phase2] Unfroze backbone for full fine-tuning")

        if in_phase1:
            tgt_ce_w_epoch = float(CFG["TARGET_CE_WEIGHT_FIRST"])
        else:
            tgt_ce_w_epoch = float(CFG["TARGET_CE_WEIGHT_LAST"])
            warm_len = int(CFG.get("PHASE2_TGT_CE_WARMUP", 0))
            if warm_len > 0:
                ep_in_p2 = ep - unlearn_epochs
                ratio = max(0.0, min(1.0, (ep_in_p2 - 1) / max(1, warm_len - 1)))
                tgt_ce_w_epoch = 0.5 + 0.5 * ratio

        model.train()
        run_loss = 0.0
        nimg = 0
        for x, y in trainloader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=(CFG["AMP"] and device.type == "cuda")):
                logits = model(x)
                if tgt_ce_w_epoch != 1.0:
                    wt = torch.ones_like(y, dtype=torch.float32)
                    wt = torch.where(y == target, torch.tensor(tgt_ce_w_epoch, device=wt.device), 1.0)
                    l_ce = (
                        torch.nn.functional.cross_entropy(
                            logits,
                            y,
                            reduction="none",
                            label_smoothing=float(CFG.get("LABEL_SMOOTH", 0.0)),
                        )
                        * wt
                    ).mean()
                else:
                    l_ce = torch.nn.functional.cross_entropy(
                        logits, y, label_smoothing=float(CFG.get("LABEL_SMOOTH", 0.0))
                    )

                if in_phase1:
                    l_remove = removal_margin_non_target(logits, y, target=target, margin=CFG["MARGIN"])
                    l_second = suppress_second_best(logits, y, margin=CFG["SECOND_MARGIN"])
                else:
                    l_remove = torch.zeros((), device=x.device)
                    l_second = torch.zeros((), device=x.device)

                mu_tsup_curr = float(CFG["MU_TGT_SUPPRESS"])
                if mu_tsup_curr > 0.0:
                    l_tsup = suppression_margin_target(
                        logits,
                        y,
                        target=target,
                        margin=CFG["TGT_MARGIN"],
                        only_if_correct=CFG["SUPPRESS_ONLY_IF_CORRECT"],
                    )
                else:
                    l_tsup = torch.zeros((), device=x.device)

                loss = l_ce + float(CFG["MU_REMOVE"]) * l_remove + float(CFG["MU_SECOND"]) * l_second + mu_tsup_curr * l_tsup

            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            enforce_mask()
            run_loss += float(loss.item()) * x.size(0)
            nimg += x.size(0)

        try:
            sched.step()
        except Exception:
            pass
        ce = run_loss / max(1, nimg)

        c, t, a, pc_clean, pc_trig, stats = evaluate_metrics_badnets_detailed(
            model, test_loader, target, patch, num_classes, device, add_patch_fn
        )
        tc, tt = pc_clean[target], pc_trig[target]
        phase_name = "PHASE1-Unlearn" if in_phase1 else "PHASE2-Recover"
        print(
            f"[Epoch {ep:02d}/{CFG['EPOCHS']}] {phase_name} | tgtCE_w={tgt_ce_w_epoch:.2f} | loss {ce:.4f} "
            f"| Clean {c:.2f}% | Triggered {t:.2f}% | ASRnt {a:.2f}% | TgtACC clean={tc:.2f}% trig={tt:.2f}%"
        )

        hist_pc_clean.append(pc_clean)
        hist_pc_trig.append(pc_trig)

        if CFG.get("THEORY_PER_EPOCH", True) and (ep % int(CFG.get("THEORY_EPOCH_INTERVAL", 1)) == 0):
            out_dir = os.path.join(CFG["SAVE_DIR"], f"theory_epoch_{ep:03d}")
            run_and_save_theory(
                model,
                theory_loader_small,
                out_dir,
                f"epoch_{ep:03d}",
                float(CFG["MARGIN"]),
                target,
                patch,
                device,
                add_patch_fn,
                CFG,
            )

        if in_phase1 and CFG.get("ASR_EARLY_SWITCH", False) and ep >= CFG.get("MIN_PHASE1_EPOCHS", 1):
            if a <= CFG.get("ASR_THRESHOLD", 0.5):
                below_cnt += 1
            else:
                below_cnt = 0
            if below_cnt >= (CFG.get("ASR_PATIENCE", 0) + 1):
                old_unlearn = unlearn_epochs
                unlearn_epochs = ep
                below_cnt = 0
                print(
                    f"[Early-Switch] ASRnt {a:.2f}% <= {CFG['ASR_THRESHOLD']}% -> switch to Phase2 "
                    f"(original plan: {old_unlearn} epochs, switched at epoch {ep})."
                )

        torch.save(
            {
                "epoch": ep,
                "model_state": unwrap(model).state_dict(),
                "classes": classes,
                "target": {"index": target, "name": classes[target]},
                "config": {**CFG},
                "metrics": {
                    "clean": c,
                    "triggered": t,
                    "ASRnt": a,
                    "tgt_clean_acc": tc,
                    "tgt_triggered_acc": tt,
                    "per_class_clean": pc_clean,
                    "per_class_trig": pc_trig,
                    "logit_stats": stats,
                },
                "mask_vec_target": mask_vec_target.cpu(),
                "mask_vec_cols": mask_vec_cols.cpu(),
                "HEAD_W0": head_w0,
            },
            os.path.join(CFG["SAVE_DIR"], "last.pth"),
        )

        if ep == 1 or c > best_clean:
            best_clean = c
            torch.save(unwrap(model).state_dict(), os.path.join(CFG["SAVE_DIR"], "best_clean_weights.pth"))
            print("[Save] best_clean_weights.pth")
        if ep == 1 or a < best_asr:
            best_asr = a
            torch.save(unwrap(model).state_dict(), os.path.join(CFG["SAVE_DIR"], "best_asr_weights.pth"))
            print("[Save] best_asr_weights.pth")

    clean_fig = os.path.join(CFG["SAVE_DIR"], "per_class_clean_curves.png")
    trig_fig = os.path.join(CFG["SAVE_DIR"], "per_class_trig_curves.png")
    plot_per_class_curves(hist_pc_clean, "Per-class Clean Accuracy vs Epoch (baseline=0: post-mask)", clean_fig, classes)
    plot_per_class_curves(hist_pc_trig, "Per-class Triggered Accuracy vs Epoch (baseline=0: post-mask)", trig_fig, classes)
    np.savez(
        os.path.join(CFG["SAVE_DIR"], "per_class_curves.npz"),
        pc_clean=np.asarray(hist_pc_clean, dtype=np.float32),
        pc_trig=np.asarray(hist_pc_trig, dtype=np.float32),
    )
    print("[Plot] saved:", clean_fig, "and", trig_fig)

    torch.save(
        {
            "model_state": unwrap(model).state_dict(),
            "mask_vec_target": mask_vec_target.cpu(),
            "mask_vec_cols": mask_vec_cols.cpu(),
            "config": {**CFG},
            "classes": classes,
            "target": {"index": target, "name": classes[target]},
        },
        os.path.join(CFG["SAVE_DIR"], "weights_only.pth"),
    )
    print("[Done] Saved to:", CFG["SAVE_DIR"])

