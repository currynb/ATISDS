#!/usr/bin/env python3
# ==========================================================
# Reconstructive Neuron Pruning (RNP) — Steps 1~5, batch over CKPTs
# Dataset: CIFAR-10, Model: ResNet-18 (CIFAR-style)
# ==========================================================

import os, random, time
from typing import Dict, Any, List, Tuple
import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as T
from torch.utils.data import DataLoader
from torchvision.models.resnet import ResNet, BasicBlock

# ---------------------------- Config ----------------------------
CFG: Dict[str, Any] = dict(
    DATA_ROOT="/data",
    CKPTS=[
        "XXX.pth",
    ],
    BATCH_SIZE=256,
    NUM_WORKERS=8,
    SEED=0,

    # Hyperparameters for RNP steps 2-4
    LR=5e-3,
    MAX_STEPS=1000,
    CA_MIN=0.30,
    EVAL_EVERY=10,
    WEIGHT_DECAY=0.0,
    CLIP_GRAD_NORM=5.0,
    FREEZE_BN=True,
    SAVE_CSV=None,

    DEFENSE_NUM=200,  # NEW: use exactly this many clean samples in one batch; use BATCH_SIZE when None
)

# ---------------------- CIFAR-style ResNet18 ---------------------
class CIFARResNet18(ResNet):
    def __init__(self, num_classes: int = 10):
        super().__init__(block=BasicBlock, layers=[2,2,2,2], num_classes=num_classes)
        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.maxpool = nn.Identity()

# ---------------------------- Utils ------------------------------
def set_seed(seed: int = 0):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def load_ckpt_flex(model: nn.Module, path: str):
    ckpt = torch.load(path, map_location="cpu")
    state = None
    if isinstance(ckpt, dict):
        for k in ["state_dict", "model", "model_state", "ema_state", "net"]:
            if k in ckpt and isinstance(ckpt[k], dict):
                state = ckpt[k]; break
        if state is None:
            state = {k: v for k, v in ckpt.items() if isinstance(v, torch.Tensor)}
    else:
        state = ckpt
    missing, unexpected = model.load_state_dict(state, strict=False)
    print(f"[load_state_dict] missing={len(missing)} | unexpected={len(unexpected)}")
    if missing:    print("  missing:", [m for m in list(missing)[:10]], "...")
    if unexpected: print("  unexpected:", [u for u in list(unexpected)[:10]], "...")

def build_defense_minibatch(data_root: str, batch_size: int, num_workers: int):
    tfm = T.Compose([
        T.ToTensor(),
        T.Normalize((0.4914,0.4822,0.4465), (0.2023,0.1994,0.2010)),
    ])
    testset = torchvision.datasets.CIFAR10(root=data_root, train=False, transform=tfm, download=True)
    loader = DataLoader(testset, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True)
    Xd, Yd = next(iter(loader))
    return Xd, Yd

def eval_acc(model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> float:
    model.eval()
    with torch.no_grad():
        logits = model(x)
        pred = logits.argmax(dim=1)
        return (pred == y).float().mean().item()

def mean_softmax_argmax(model: nn.Module, x: torch.Tensor) -> int:
    model.eval()
    with torch.no_grad():
        p = F.softmax(model(x), dim=1)
        return int(p.mean(dim=0).argmax().item())

def rnp_step1to5_for_ckpt(ckpt_path: str, Xd: torch.Tensor, Yd: torch.Tensor, device: torch.device) -> Dict[str, Any]:
    model = CIFARResNet18(num_classes=10).to(device)
    load_ckpt_flex(model, ckpt_path)

    if CFG["FREEZE_BN"]:
        model.train()
        for m in model.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.eval()
                for p in m.parameters():
                    p.requires_grad = True

    Xd, Yd = Xd.to(device), Yd.to(device)
    acc0 = eval_acc(model, Xd, Yd)

    optim = torch.optim.SGD(model.parameters(), lr=CFG["LR"], momentum=0.0, weight_decay=CFG["WEIGHT_DECAY"])

    step, acc = 0, acc0
    last_loss = None
    while acc > CFG["CA_MIN"] and step < CFG["MAX_STEPS"]:
        model.train()
        optim.zero_grad(set_to_none=True)
        logits = model(Xd)
        ce = F.cross_entropy(logits, Yd)
        loss = -ce
        loss.backward()
        if CFG["CLIP_GRAD_NORM"]:
            torch.nn.utils.clip_grad_norm_(model.parameters(), CFG["CLIP_GRAD_NORM"])
        optim.step()

        step += 1
        last_loss = -loss.item()
        if step % CFG["EVAL_EVERY"] == 0 or step == 1:
            acc = eval_acc(model, Xd, Yd)
            print(f"[Ascent][{os.path.basename(ckpt_path)}] step={step:4d} | -CE={last_loss:.4f} | acc={acc*100:.2f}%")

    acc_end = eval_acc(model, Xd, Yd)
    yt = mean_softmax_argmax(model, Xd)
    print(f"[Stop ][{os.path.basename(ckpt_path)}] steps={step} | acc_end={acc_end*100:.2f}% (≤ {CFG['CA_MIN']*100:.1f}%) | y_t={yt}")

    return dict(ckpt=ckpt_path, steps=step, acc_init=acc0, acc_end=acc_end, neg_ce=last_loss, y_t=yt)

# ----------------------------- Main ------------------------------
def main():
    set_seed(CFG["SEED"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    print("[Device]", device)

    # Reuse one fixed (Xd, Yd) batch across all checkpoints
    eff_bs = CFG["DEFENSE_NUM"] if CFG["DEFENSE_NUM"] is not None else CFG["BATCH_SIZE"]  # NEW
    Xd, Yd = build_defense_minibatch(CFG["DATA_ROOT"], eff_bs, CFG["NUM_WORKERS"])

    results: List[Dict[str, Any]] = []
    for path in CFG["CKPTS"]:
        if not os.path.isfile(path):
            print(f"[WARN] ckpt not found: {path}")
            continue
        stats = rnp_step1to5_for_ckpt(path, Xd, Yd, device)
        results.append(stats)

    # Print a compact summary
    print("================ RNP Step-5 Summary ===============")
    print(f"Batch size={CFG['BATCH_SIZE']} | CA_min={CFG['CA_MIN']*100:.1f}% | LR={CFG['LR']}")
    for r in results:
        name = os.path.basename(r["ckpt"])[:60]
        print(f"y_t={r['y_t']:2d} | steps={r['steps']:4d} | acc0={r['acc_init']*100:6.2f}% | acc_end={r['acc_end']*100:6.2f}% | {name}")

    if CFG["SAVE_CSV"]:
        import csv
        with open(CFG["SAVE_CSV"], "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["ckpt", "y_t", "steps", "acc_init", "acc_end", "neg_ce_last"])
            for r in results:
                w.writerow([r["ckpt"], r["y_t"], r["steps"], f"{r['acc_init']:.6f}", f"{r['acc_end']:.6f}", f"{(r['neg_ce'] or 0):.6f}"])
        print(f"[Saved] CSV -> {CFG['SAVE_CSV']}")

if __name__ == "__main__":
    main()