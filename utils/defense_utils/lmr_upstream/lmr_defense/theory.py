"""Theory metrics and plotting utilities."""

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import torch

from .modeling import unwrap


def setup_plot_style():
    plt.rcParams.update(
        {
            "figure.dpi": 140,
            "axes.titlesize": 14,
            "axes.labelsize": 13,
            "xtick.labelsize": 11,
            "ytick.labelsize": 11,
            "legend.fontsize": 11,
            "figure.titlesize": 15,
        }
    )


@torch.no_grad()
def forward_with_feats(model, x):
    feats = []
    handle = unwrap(model).fc.register_forward_pre_hook(lambda mod, inp: feats.append(inp[0]))
    logits = model(x)
    handle.remove()
    return logits, feats[0]


def _top_not_t(z, target):
    num_classes = z.size(1)
    if target == 0:
        z_ = z[:, 1:]
        idx = torch.argmax(z_, dim=1) + 1
        zmax = torch.amax(z_, dim=1)
    elif target == num_classes - 1:
        z_ = z[:, :-1]
        idx = torch.argmax(z_, dim=1)
        zmax = torch.amax(z_, dim=1)
    else:
        z_ = torch.cat([z[:, :target], z[:, target + 1 :]], dim=1)
        idx = torch.argmax(z_, dim=1)
        idx = torch.where(idx >= target, idx + 1, idx)
        zmax = torch.amax(z_, dim=1)
    return zmax, idx


@torch.no_grad()
def compute_theory_tensors(model, loader, target_label, patch_px, device, add_patch_fn, max_points=8000, seed=0):
    model.eval()
    head = unwrap(model).fc
    weights = head.weight.detach()

    zs_clean_t, zs_clean_not = [], []
    zs_trig_t, zs_trig_not = [], []
    m_clean_list, m_trig_list, delta_list = [], [], []
    vnorm_list, wdiff_list, bound_list = [], [], []
    inner_list, costh_list, tstar_list, cert_margin_list = [], [], [], []
    eps = 1e-8

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        mask_nt = y != target_label
        if not mask_nt.any():
            continue
        x_nt = x[mask_nt]

        zc, hc = forward_with_feats(model, x_nt)
        z_t = zc[:, target_label]
        z_not, bidx = _top_not_t(zc, target_label)
        m_clean = z_t - z_not

        xt = add_patch_fn(x_nt, size_px=patch_px)
        zt, ht = forward_with_feats(model, xt)
        zt_t = zt[:, target_label]
        zt_not, _ = _top_not_t(zt, target_label)
        m_trig = zt_t - zt_not

        delta = m_trig - m_clean
        v = ht - hc
        vnorm = torch.linalg.vector_norm(v, ord=2, dim=1)
        wt = weights[target_label]
        wb = weights[bidx]
        wdiff_vec = wt.unsqueeze(0) - wb
        wdiff = torch.linalg.vector_norm(wdiff_vec, ord=2, dim=1)
        inner = torch.einsum("nd,nd->n", wdiff_vec, v)
        bound = vnorm * wdiff
        cos_theta = inner / (bound + eps)
        t_star = torch.where(inner > eps, (-m_clean) / (inner + eps), torch.full_like(inner, float("inf")))
        cert_margin = m_clean + bound

        zs_clean_t.append(z_t.cpu())
        zs_clean_not.append(z_not.cpu())
        zs_trig_t.append(zt_t.cpu())
        zs_trig_not.append(zt_not.cpu())
        m_clean_list.append(m_clean.cpu())
        m_trig_list.append(m_trig.cpu())
        delta_list.append(delta.cpu())
        vnorm_list.append(vnorm.cpu())
        wdiff_list.append(wdiff.cpu())
        bound_list.append(bound.cpu())
        inner_list.append(inner.cpu())
        costh_list.append(cos_theta.cpu())
        tstar_list.append(t_star.cpu())
        cert_margin_list.append(cert_margin.cpu())

    def cat(items):
        return torch.cat(items, dim=0).numpy() if items else np.zeros((0,), dtype=np.float32)

    out = {
        "m_clean": cat(m_clean_list),
        "m_trig": cat(m_trig_list),
        "delta": cat(delta_list),
        "vnorm": cat(vnorm_list),
        "wdiff": cat(wdiff_list),
        "bound": cat(bound_list),
        "inner": cat(inner_list),
        "cos_theta": cat(costh_list),
        "t_star": cat(tstar_list),
        "cert_margin": cat(cert_margin_list),
        "clean_xy": np.stack([cat(zs_clean_t), cat(zs_clean_not)], axis=1) if zs_clean_t else np.zeros((0, 2), np.float32),
        "trig_xy": np.stack([cat(zs_trig_t), cat(zs_trig_not)], axis=1) if zs_trig_t else np.zeros((0, 2), np.float32),
    }

    def subsample(arr, nmax):
        if len(arr) <= nmax:
            return arr
        idx = np.random.RandomState(seed).choice(len(arr), size=nmax, replace=False)
        return arr[idx]

    for key in ["m_clean", "m_trig", "delta", "vnorm", "wdiff", "bound", "inner", "cos_theta", "t_star", "cert_margin"]:
        out[key] = subsample(out[key], max_points)
    out["clean_xy"] = subsample(out["clean_xy"], max_points)
    out["trig_xy"] = subsample(out["trig_xy"], max_points)
    return out


def _beautify(ax):
    ax.grid(True, ls="--", alpha=0.25)
    ax.set_facecolor("#FAFBFD")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=6))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=6))


def plot_margin_hist(m_clean, margin, path):
    plt.figure(figsize=(7.2, 5.2), dpi=160)
    ax = plt.gca()
    ax.hist(m_clean, bins=60, alpha=0.9)
    ax.axvline(-float(margin), color="#D62728", linestyle="--", linewidth=2, label=f"-m1={-float(margin):.1f}")
    ax.set_title("Backdoor-class margin on clean non-target samples")
    ax.set_xlabel(r"$m_c(x)=z_c(x)-\max_{j\neq c}z_j(x)$")
    ax.set_ylabel("Count")
    _beautify(ax)
    ax.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def plot_trigger_margin_hist(m_trig, path):
    plt.figure(figsize=(7.2, 5.2), dpi=160)
    ax = plt.gca()
    ax.hist(m_trig, bins=60, alpha=0.9)
    ax.axvline(0.0, color="#2CA02C", linestyle="--", linewidth=2, label="decision boundary")
    ax.set_title("Backdoor-class margin after trigger")
    ax.set_xlabel(r"$m_c(\tau(x))$")
    ax.set_ylabel("Count")
    _beautify(ax)
    ax.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def plot_delta_vs_bound(delta, bound, path):
    plt.figure(figsize=(6.6, 6.2), dpi=170)
    ax = plt.gca()
    ax.scatter(bound, delta, s=6, alpha=0.5)
    lim = max(1e-6, np.percentile(np.concatenate([bound, delta]), 99.5))
    lim = max(lim, float(np.max(bound)) * 1.02)
    ax.plot([0, lim], [0, lim], ls="--", lw=2, color="#1F77B4", label="y=x (upper bound)")
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=min(np.min(delta) * 1.05, -1e-6))
    ax.set_title(r"Trigger increment $\Delta(x)$ vs. bound $B(x)$")
    ax.set_xlabel(r"$B(x)=\|w_c-w_{b(x)}\|\,\|v(x)\|$")
    ax.set_ylabel(r"$\Delta(x)=m_c(\tau(x))-m_c(x)$")
    _beautify(ax)
    ax.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def plot_ratio_hist(delta, bound, path):
    ratio = delta / (bound + 1e-8)
    ratio = np.clip(ratio, -5, 2)
    plt.figure(figsize=(7.2, 5.0), dpi=160)
    ax = plt.gca()
    ax.hist(ratio, bins=60, alpha=0.9)
    ax.axvline(1.0, color="#1F77B4", ls="--", lw=2, label="ratio=1 (upper bound)")
    ax.set_title(r"Ratio distribution $\Delta/B$ (approximately $\cos\theta$)")
    ax.set_xlabel(r"$\Delta(x)/B(x)$")
    ax.set_ylabel("Count")
    _beautify(ax)
    ax.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def plot_logit_geometry(clean_xy, trig_xy, margin, path):
    plt.figure(figsize=(11, 5.2), dpi=160)
    ax = plt.subplot(1, 2, 1)
    ax.scatter(clean_xy[:, 0], clean_xy[:, 1], s=6, alpha=0.45)
    lim = float(max(5.0, np.percentile(np.abs(clean_xy), 99.5)))
    ax.plot([-lim, lim], [-lim + margin, lim + margin], ls="--", lw=2, label=f"y=x+m1 (m1={margin})")
    ax.plot([-lim, lim], [-lim, lim], ls=":", lw=1.6, label="y=x")
    ax.set_title("Clean (non-target)")
    ax.set_xlabel(r"$z_c(x)$")
    ax.set_ylabel(r"$\max_{j\neq c} z_j(x)$")
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    _beautify(ax)
    ax.legend(frameon=False, fontsize=9)

    ax = plt.subplot(1, 2, 2)
    ax.scatter(trig_xy[:, 0], trig_xy[:, 1], s=6, alpha=0.45)
    ax.plot([-lim, lim], [-lim, lim], ls=":", lw=1.6, label="y=x")
    ax.set_title("Triggered (non-target)")
    ax.set_xlabel(r"$z_c(\tau(x))$")
    ax.set_ylabel(r"$\max_{j\neq c} z_j(\tau(x))$")
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    _beautify(ax)
    ax.legend(frameon=False, fontsize=9)
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def plot_delta_vs_v(delta, vnorm, wdiff, path):
    plt.figure(figsize=(6.6, 6.2), dpi=170)
    ax = plt.gca()
    sc = ax.scatter(vnorm, delta, c=wdiff, s=6, alpha=0.55)
    cb = plt.colorbar(sc, ax=ax, fraction=0.046, pad=0.04)
    cb.set_label(r"$\|w_c-w_{b(x)}\|$")
    ax.set_title(r"Trigger increment vs. feature perturbation")
    ax.set_xlabel(r"$\|v(x)\|=\|h(\tau(x))-h(x)\|$")
    ax.set_ylabel(r"$\Delta(x)$")
    _beautify(ax)
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def plot_certification_scatter(m_clean, bound, path):
    b = bound
    neg_m = -m_clean
    plt.figure(figsize=(6.6, 6.2), dpi=170)
    ax = plt.gca()
    ax.scatter(b, neg_m, s=6, alpha=0.5)
    lim = max(1e-6, np.percentile(np.concatenate([b, neg_m]), 99.5))
    lim = max(lim, float(np.max(b)) * 1.02)
    ax.plot([0, lim], [0, lim], ls="--", lw=2, color="#1F77B4", label="y=x (certified-safe line)")
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)
    ax.set_title(r"Certification check: $-m_c(x)$ vs. $B(x)$")
    ax.set_xlabel(r"$B(x)$")
    ax.set_ylabel(r"$-m_c(x)$")
    _beautify(ax)
    ax.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def plot_cert_margin_hist(cert_margin, path):
    plt.figure(figsize=(7.2, 5.0), dpi=160)
    ax = plt.gca()
    ax.hist(cert_margin, bins=60, alpha=0.9)
    ax.axvline(0.0, color="#1F77B4", ls="--", lw=2, label="0 (safe threshold)")
    ax.set_title(r"Histogram of $m_c(x)+B(x)$ (<=0 certified safe)")
    ax.set_xlabel(r"$m_c(x)+B(x)$")
    ax.set_ylabel("Count")
    _beautify(ax)
    ax.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def plot_cos_hist(cos_theta, path):
    values = np.clip(cos_theta, -1, 1)
    plt.figure(figsize=(7.2, 5.0), dpi=160)
    ax = plt.gca()
    ax.hist(values, bins=60, alpha=0.9)
    ax.axvline(0.0, color="#D62728", ls="--", lw=2, label="0")
    ax.set_title(r"Histogram of $\cos\theta$ (alignment)")
    ax.set_xlabel(r"$\cos\theta$")
    ax.set_ylabel("Count")
    _beautify(ax)
    ax.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def plot_tstar_hist(t_star, path, cap=5.0):
    values = np.copy(t_star)
    values = np.where(np.isfinite(values), values, cap * 1.2)
    values = np.clip(values, 0, cap)
    plt.figure(figsize=(7.2, 5.0), dpi=160)
    ax = plt.gca()
    ax.hist(values, bins=60, alpha=0.9)
    ax.axvline(1.0, color="#2CA02C", ls="--", lw=2, label="t=1 (actual trigger)")
    ax.set_title(r"Required step to flip along $v$: $t^*$ (linearized)")
    ax.set_xlabel(r"$t^*$")
    ax.set_ylabel("Count")
    _beautify(ax)
    ax.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def plot_delta_vs_inner(delta, inner, path):
    plt.figure(figsize=(6.6, 6.2), dpi=170)
    ax = plt.gca()
    ax.scatter(inner, delta, s=6, alpha=0.5)
    vals = np.concatenate([inner, delta])
    lim = max(float(np.percentile(np.abs(vals), 99.5)), 1e-3)
    ax.plot([-lim, lim], [-lim, lim], ls="--", lw=2, color="#1F77B4", label="y=x (first-order)")
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_title(r"$\Delta(x)$ vs. $\langle w_c-w_{b(x)},\,v(x)\rangle$")
    ax.set_xlabel(r"$\langle w_c-w_{b(x)},\,v(x)\rangle$")
    ax.set_ylabel(r"$\Delta(x)$")
    _beautify(ax)
    ax.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def plot_per_class_curves(history, title, save_path, classes):
    history = np.asarray(history, dtype=np.float32)
    xs = np.arange(history.shape[0])
    plt.figure(figsize=(12, 7), dpi=150)
    for class_idx in range(history.shape[1]):
        plt.plot(xs, history[:, class_idx], label=f"{classes[class_idx]} ({class_idx})", linewidth=1.6)
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy (%)")
    plt.title(title)
    plt.ylim(0, 100)
    plt.grid(True, linestyle="--", alpha=0.4)
    ax = plt.gca()
    ax.set_facecolor("#FAFBFD")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.legend(ncol=2, fontsize=8, frameon=False)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


def run_and_save_theory(model, loader, out_dir, tag, margin, target, patch, device, add_patch_fn, cfg):
    os.makedirs(out_dir, exist_ok=True)
    theory = compute_theory_tensors(
        model,
        loader,
        target_label=target,
        patch_px=patch,
        device=device,
        add_patch_fn=add_patch_fn,
        max_points=int(cfg.get("PLOT_MAX_POINTS", 8000)),
        seed=int(cfg["SEED"]),
    )

    np.savez(os.path.join(out_dir, f"{tag}_tensors.npz"), **theory)
    plot_margin_hist(theory["m_clean"], margin, os.path.join(out_dir, f"{tag}_margin_clean_hist.png"))
    plot_trigger_margin_hist(theory["m_trig"], os.path.join(out_dir, f"{tag}_margin_trig_hist.png"))
    plot_delta_vs_bound(theory["delta"], theory["bound"], os.path.join(out_dir, f"{tag}_delta_vs_bound.png"))
    plot_ratio_hist(theory["delta"], theory["bound"], os.path.join(out_dir, f"{tag}_ratio_hist.png"))
    plot_logit_geometry(theory["clean_xy"], theory["trig_xy"], margin, os.path.join(out_dir, f"{tag}_logit_geometry.png"))
    plot_delta_vs_v(theory["delta"], theory["vnorm"], theory["wdiff"], os.path.join(out_dir, f"{tag}_delta_vs_v.png"))
    plot_certification_scatter(theory["m_clean"], theory["bound"], os.path.join(out_dir, f"{tag}_cert_scatter.png"))
    plot_cert_margin_hist(theory["cert_margin"], os.path.join(out_dir, f"{tag}_cert_margin_hist.png"))
    plot_cos_hist(theory["cos_theta"], os.path.join(out_dir, f"{tag}_cos_hist.png"))
    plot_tstar_hist(theory["t_star"], os.path.join(out_dir, f"{tag}_tstar_hist.png"))
    plot_delta_vs_inner(theory["delta"], theory["inner"], os.path.join(out_dir, f"{tag}_delta_vs_inner.png"))

    n = int(len(theory["m_clean"]))
    summary = {
        "samples": n,
        "m1": float(margin),
        "beta_hat": float(np.max(theory["bound"])) if n > 0 else 0.0,
        "P[m_trig>0]": float(np.mean(theory["m_trig"] > 0)) if n > 0 else 0.0,
        "cert_rate(m+B<=0)": float(np.mean(theory["cert_margin"] <= 0)) if n > 0 else 0.0,
        "min_cert_margin": float(np.min(theory["cert_margin"])) if n > 0 else 0.0,
        "frac_t_star>1": float(np.mean(theory["t_star"] > 1.0)) if n > 0 else 0.0,
        "cos_theta_q90": float(np.quantile(np.clip(theory["cos_theta"], -1, 1), 0.90)) if n > 0 else 0.0,
        "cos_theta_q95": float(np.quantile(np.clip(theory["cos_theta"], -1, 1), 0.95)) if n > 0 else 0.0,
    }
    with open(os.path.join(out_dir, f"{tag}_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"[Theory@{tag}] {summary}")

