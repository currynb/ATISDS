#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ATISDS: Attack-Target Identification and Selective Direction Suppression.

BackdoorBench implementation of target identification, proxy perturbation
construction, target-reference removal, selective soft projection, and recovery.
When --target_label is negative (the default), the target class is localized from
clean classifier-head features with HTell. The poisoned test set is not used to
choose the target class. A non-negative --target_label remains a manual override.

Method components
-----------------
1. Individual, universal, or hybrid target-oriented probes.
2. Target-aware candidate-direction ranking instead of taking the first SVD
   directions blindly.
3. Automatic rejection of an ineffective subspace.
4. Frozen BatchNorm statistics during recovery fine-tuning.
5. Layer-wise learning rates for backbone, late stage, and classifier.
6. Feature-level anti-reentry and clean-feature preservation losses.
7. Checkpoint selection without using bd_test. The poisoned test set is only
   evaluated after a checkpoint has been selected, unless the optional
   --eval_bd_each_epoch flag is enabled for debugging.
8. A corrected trigger-shift metric that excludes correct recovery.
9. Confidence-gated HTell with clean-only top-k target refinement.
10. An automatic low-frequency universal-probe branch for LF-like attacks.
11. Quality-adaptive counterfactual sampling instead of a fixed 50/50 quota.
12. Counterfactual train/holdout splitting and safety-calibrated projection.

The final model is still a normal state_dict and needs no inference wrapper.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import logging
import math
import os
import sys
import time
from collections import defaultdict
from contextlib import nullcontext
from pprint import pformat
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

CURRENT_DIR = os.path.abspath(os.path.dirname(__file__))
REPO_ROOT = os.path.abspath(os.path.join(CURRENT_DIR, ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
sys.path.append("../")
sys.path.append(os.getcwd())

from defense.base import defense
from utils.aggregate_block.dataset_and_transform_generate import (
    get_input_shape,
    get_num_classes,
    get_transform,
)
from utils.aggregate_block.fix_random import fix_random
from utils.aggregate_block.model_trainer_generate import generate_cls_model
from utils.bd_dataset_v2 import (
    prepro_cls_DatasetBD_v2,
    dataset_wrapper_with_transform,
)
from utils.choose_index import choose_index
from utils.log_assist import get_git_info
from utils.save_load_attack import load_attack_result, save_defense_result
from utils.trainer_cls import given_dataloader_test


DEFAULTS: Dict[str, object] = {
    # BackdoorBench settings.
    "device": "cuda:0",
    "pin_memory": True,
    "non_blocking": True,
    "amp": False,
    "checkpoint_load": None,
    "checkpoint_save": None,
    "log": None,
    "dataset_path": "./data",
    "dataset": "cifar10",
    "result_file": None,
    "batch_size": 64,
    "num_workers": 4,
    "model": "preactresnet18",
    "random_seed": 0,
    "frequency_save": 0,
    "ratio": 0.05,
    "index": None,
    "target_label": -1,

    # HTell target localization. Used whenever target_label < 0.
    "htell_num_probes": 4096,
    "htell_probe_batch_size": 1024,
    "htell_restarts": 4,
    "htell_probe_mode": "mixed",  # gaussian | bootstrap | shuffled | mixed
    "htell_probe_scale": 1.0,
    "htell_bootstrap_jitter": 0.25,
    "htell_temperature": 1.0,
    "htell_std_floor_ratio": 0.05,
    "htell_nonnegative_ratio": 0.995,
    "htell_mad_threshold": 2.0,  # informational; best class is always returned
    "htell_score_aggregation": "top3_mean",
    "htell_max_feature_samples": 2000,
    "htell_topk": 3,

    # HTell confidence gate and clean-only multi-candidate refinement.
    # The refinement is especially important for low-frequency attacks, where
    # the largest head anomaly is not always the true sink class.
    "htell_min_agreement": 0.50,
    "htell_min_margin": 2.0,
    "htell_min_margin_ratio": 0.15,
    "target_refine_mode": "uncertain",  # off | uncertain | always
    "target_refine_topk": 3,
    "target_refine_batches": 2,
    "target_refine_uap_steps": 60,
    "target_refine_cf_steps": 15,
    "target_refine_htell_weight": 0.05,
    "target_refine_success_weight": 0.55,
    "target_refine_confidence_weight": 0.25,
    "target_refine_coverage_weight": 0.15,
    "target_refine_low_frequency": True,
    # Switching away from HTell top-1 is deliberately conservative.  A normal
    # classifier can often admit a moderately successful targeted UAP for an
    # unrelated class (as observed on BPP/CIFAR-100).  The challenger must pass
    # all absolute and relative transfer gates below.
    "target_refine_min_transfer_success": 0.18,
    "target_refine_min_transfer_coverage": 0.20,
    "target_refine_min_htell_ratio": 0.70,
    "target_refine_min_success_gain": 0.12,
    "target_refine_min_utility_gain": 0.12,
    "target_refine_switch_ratio": 1.50,
    # A challenger with overwhelming cross-image transfer can override weak
    # HTell support. This branch is intentionally much stricter than the
    # normal switch rule, so ordinary targeted-UAP accessibility (e.g. BPP
    # class 26 at about 12.6%) cannot trigger a switch.
    "target_refine_strong_transfer_success": 0.50,
    "target_refine_strong_transfer_coverage": 0.80,
    "target_refine_strong_success_gain": 0.30,
    "target_refine_strong_utility_gain": 0.25,


    # Probe construction: individual | universal | hybrid.
    "probe_mode": "hybrid",
    "cf_eps": 0.10,
    "cf_step_size": 0.005,
    "cf_steps": 50,
    "cf_random_start": False,
    "cf_confidence": 0.80,
    "cf_max_per_class": 100,
    "cf_min_total": 64,
    "cf_batches": 0,
    "cf_max_failed_fraction": 0.25,
    "cf_individual_max_per_class": 12,
    "cf_holdout_fraction": 0.20,

    # Universal perturbation probe.
    "uap_steps": 200,
    "uap_step_size": 0.005,
    "uap_eps": 0.10,
    "uap_random_start": False,
    "uap_l2_weight": 0.01,
    "uap_tv_weight": 0.01,
    "uap_log_interval": 25,

    # Low-frequency probe branch. In auto mode it is activated when HTell is
    # uncertain or when the low-frequency pilot probe wins target refinement.
    "low_frequency_probe_mode": "auto",  # off | auto | always
    "low_frequency_kernel_size": 9,
    "low_frequency_sigma": 3.0,

    # Target semantics and candidate direction selection.
    "target_semantic_rank": 5,
    "shared_rank": 4,
    "candidate_rank": 16,
    "delta_min_norm": 1e-6,
    "class_mean_weight": 1.0,
    "score_consensus_weight": 0.35,
    "score_positive_weight": 0.15,
    "score_alignment_weight": 0.40,
    "score_singular_weight": 0.10,
    "min_consensus": 0.15,
    "min_positive_fraction": 0.60,
    "min_target_alignment": 0.20,
    # Adaptive one-direction fallback. Used only when no direction passes the
    # strict thresholds and target localization has independent support.
    "fallback_basis_enabled": True,
    "fallback_min_score": 0.45,
    "fallback_min_consensus": 0.08,
    "fallback_min_positive_fraction": 0.60,
    "fallback_min_target_alignment": 0.60,

    # Soft projection strengths.
    "selective_projection": True,
    "alpha_steps": 300,
    "alpha_batch_size": 256,
    "alpha_lr": 0.01,
    "alpha_init": 0.30,
    "alpha_clean_weight": 1.0,
    "alpha_target_clean_weight": 4.0,
    "alpha_recover_weight": 2.0,
    "alpha_margin_weight": 0.5,
    "alpha_distill_weight": 1.0,
    "alpha_sparsity_weight": 0.20,
    "alpha_min_recover_improvement": 0.03,
    "alpha_min_mean_strength": 0.05,
    "alpha_max_clean_acc_drop": 0.03,
    "alpha_max_target_acc_drop": 0.50,
    "alpha_min_target_clean_acc": 0.20,
    "recover_margin": 1.0,
    "distill_temperature": 2.0,

    # Recovery fine-tuning.
    "epochs": 10,
    "finetune_scope": "all",  # all | late | head
    "lr": None,  # Compatibility alias: head=lr, late=0.5*lr, backbone=0.1*lr.
    "backbone_lr": 2e-5,
    "late_lr": 1e-4,
    "head_lr": 5e-4,
    "late_layer_patterns": "layer4,stage4,features.7,block4,blocks.3",
    "wd": 5e-4,
    "sgd_momentum": 0.9,
    "freeze_bn_stats": True,
    "freeze_bn_affine": False,
    "clean_ce_weight": 1.0,
    "target_clean_weight": 4.0,
    "cf_recover_weight": 0.75,
    "cf_margin_weight": 0.25,
    "distill_weight": 1.5,
    "feature_preserve_weight": 0.25,
    "feature_reentry_weight": 1.0,
    "classifier_reentry_weight": 0.10,
    "hard_reproject": True,

    # Checkpoint selection without bd_test.
    "selection_cf_target_weight": 1.0,
    "selection_cf_error_weight": 0.5,
    "selection_acc_tradeoff": 2.0,
    "selection_target_tradeoff": 1.0,
    "eval_bd_each_epoch": False,
}


def str2bool(value):
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "y", "on"}


def unwrap_model(model: nn.Module) -> nn.Module:
    return model.module if isinstance(model, nn.DataParallel) else model


def normalize_state_dict_keys(state: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    if not state:
        return state
    keys = list(state.keys())
    if keys and all(str(key).startswith("module.") for key in keys):
        return {str(key)[len("module."):]: value for key, value in state.items()}
    return state


def unpack_batch(batch) -> Tuple[torch.Tensor, torch.Tensor]:
    if not isinstance(batch, (tuple, list)) or len(batch) < 2:
        raise ValueError("Expected a batch containing at least (images, labels).")
    return batch[0], batch[1]


def find_last_linear(model: nn.Module) -> Tuple[str, nn.Linear]:
    last_name: Optional[str] = None
    last_layer: Optional[nn.Linear] = None
    for name, module in unwrap_model(model).named_modules():
        if isinstance(module, nn.Linear):
            last_name = name
            last_layer = module
    if last_name is None or last_layer is None:
        raise RuntimeError("ATISDS requires a final nn.Linear classifier.")
    return last_name, last_layer


class LinearInputTap:
    def __init__(self, layer: nn.Linear):
        self.value: Optional[torch.Tensor] = None
        self.handle = layer.register_forward_pre_hook(self._hook)

    def _hook(self, module, inputs):
        del module
        if not inputs:
            raise RuntimeError("Classifier pre-hook received no inputs.")
        feature = inputs[0]
        if feature.dim() > 2:
            feature = feature.flatten(1)
        self.value = feature

    def close(self):
        self.handle.remove()


def forward_with_feature(
    model: nn.Module,
    tap: LinearInputTap,
    images: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    tap.value = None
    logits = model(images)
    if tap.value is None:
        raise RuntimeError("Failed to capture classifier input features.")
    return logits, tap.value


def orthonormalize(matrix: torch.Tensor, eps: float = 1e-10) -> torch.Tensor:
    if matrix.numel() == 0 or matrix.shape[1] == 0:
        return matrix[:, :0]
    q, r = torch.linalg.qr(matrix, mode="reduced")
    keep = torch.abs(torch.diagonal(r)) > eps
    if int(keep.sum()) == 0:
        return matrix[:, :0]
    return q[:, keep]


def project_out(features: torch.Tensor, basis: torch.Tensor) -> torch.Tensor:
    if basis.numel() == 0:
        return features
    return features - (features @ basis) @ basis.t()


def projected_logits(
    features: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    basis: torch.Tensor,
    alpha: torch.Tensor,
) -> torch.Tensor:
    if basis.numel() > 0 and alpha.numel() > 0:
        coefficients = features @ basis
        features = features - (coefficients * alpha.unsqueeze(0)) @ basis.t()
    return F.linear(features, weight, bias)


def targeted_margin_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    target: int,
    margin: float,
) -> torch.Tensor:
    if logits.numel() == 0:
        return logits.new_zeros(())
    true_logits = logits.gather(1, labels.view(-1, 1)).squeeze(1)
    target_logits = logits[:, int(target)]
    return F.relu(target_logits - true_logits + float(margin)).mean()


def weighted_clean_ce(
    logits: torch.Tensor,
    labels: torch.Tensor,
    target: int,
    target_weight: float,
) -> torch.Tensor:
    losses = F.cross_entropy(logits, labels, reduction="none")
    weights = torch.ones_like(losses)
    weights[labels == int(target)] = float(target_weight)
    return (losses * weights).mean()


def distillation_kl(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    temperature: float,
) -> torch.Tensor:
    temperature = max(float(temperature), 1e-6)
    return F.kl_div(
        F.log_softmax(student_logits / temperature, dim=1),
        F.softmax(teacher_logits / temperature, dim=1),
        reduction="batchmean",
    ) * (temperature * temperature)


def total_variation(delta: torch.Tensor) -> torch.Tensor:
    horizontal = (delta[:, :, :, 1:] - delta[:, :, :, :-1]).abs().mean()
    vertical = (delta[:, :, 1:, :] - delta[:, :, :-1, :]).abs().mean()
    return horizontal + vertical


def freeze_batch_norm(model: nn.Module, freeze_affine: bool = False) -> None:
    for module in model.modules():
        if isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
            module.eval()
            if freeze_affine:
                if module.weight is not None:
                    module.weight.requires_grad_(False)
                if module.bias is not None:
                    module.bias.requires_grad_(False)


def autocast_context(args):
    enabled = bool(args.amp and str(args.device).startswith("cuda"))
    if not enabled:
        return nullcontext()
    if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
        return torch.amp.autocast(device_type="cuda", enabled=True)
    return torch.cuda.amp.autocast(enabled=True)


def build_grad_scaler(args):
    enabled = bool(args.amp and str(args.device).startswith("cuda"))
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        try:
            return torch.amp.GradScaler("cuda", enabled=enabled)
        except TypeError:
            return torch.amp.GradScaler(enabled=enabled)
    return torch.cuda.amp.GradScaler(enabled=enabled)


class ATISDS(defense):
    """Attack-Target Identification and Selective Direction Suppression."""

    def __init__(self, args):
        cfg = dict(DEFAULTS)
        yaml_path = getattr(args, "yaml_path", None)
        if yaml_path and os.path.isfile(yaml_path):
            with open(yaml_path, "r", encoding="utf-8") as handle:
                cfg.update(yaml.safe_load(handle) or {})
        elif yaml_path:
            logging.warning("YAML file not found: %s; using defaults and CLI.", yaml_path)

        cfg.update({key: value for key, value in vars(args).items() if value is not None})
        args.__dict__ = cfg
        args.yaml_name = "default"
        if args.exp_yaml_path != "none":
            args.yaml_name = os.path.splitext(os.path.basename(args.exp_yaml_path))[0]
            with open(args.exp_yaml_path, "r", encoding="utf-8") as handle:
                args.__dict__.update(yaml.safe_load(handle) or {})

        args.terminal_info = sys.argv
        args.num_classes = get_num_classes(args.dataset)
        args.input_height, args.input_width, args.input_channel = get_input_shape(args.dataset)
        args.img_size = (args.input_height, args.input_width, args.input_channel)
        args.num_workers = int(args.num_workers)
        args.probe_mode = str(args.probe_mode).lower()
        args.target_refine_mode = str(args.target_refine_mode).lower()
        args.low_frequency_probe_mode = str(args.low_frequency_probe_mode).lower()
        if args.lr is not None:
            args.head_lr = float(args.lr)
            args.late_lr = 0.5 * float(args.lr)
            args.backbone_lr = 0.1 * float(args.lr)
        if args.probe_mode not in {"individual", "universal", "hybrid"}:
            raise ValueError("probe_mode must be individual, universal, or hybrid.")
        if args.target_refine_mode not in {"off", "uncertain", "always"}:
            raise ValueError("target_refine_mode must be off, uncertain, or always.")
        if args.low_frequency_probe_mode not in {"off", "auto", "always"}:
            raise ValueError("low_frequency_probe_mode must be off, auto, or always.")
        if args.dataset_path is not None:
            normalized = os.path.normpath(str(args.dataset_path))
            if os.path.basename(normalized) != args.dataset:
                args.dataset_path = os.path.join(normalized, args.dataset)

        self.args = args
        self._use_low_frequency_probe = bool(args.low_frequency_probe_mode == "always")
        self._target_selection_reliability = "unknown"
        self.result = None
        self.result_file = None
        if getattr(args, "result_file", None) is not None:
            self.set_result(args.result_file)

    @staticmethod
    def add_arguments(parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--device", type=str, default=None)
        parser.add_argument("-pm", "--pin_memory", type=str2bool, default=None)
        parser.add_argument("-nb", "--non_blocking", type=str2bool, default=None)
        parser.add_argument("--amp", type=str2bool, default=None)
        parser.add_argument("--checkpoint_load", type=str, default=None)
        parser.add_argument("--checkpoint_save", type=str, default=None)
        parser.add_argument("--log", type=str, default=None)
        parser.add_argument("--dataset_path", type=str, default=None)
        parser.add_argument("--dataset", type=str, default=None)
        parser.add_argument("--result_file", type=str, default=None)
        parser.add_argument("--batch_size", type=int, default=None)
        parser.add_argument("--num_workers", type=int, default=None)
        parser.add_argument("--model", type=str, default=None)
        parser.add_argument("--random_seed", type=int, default=None)
        parser.add_argument("--frequency_save", type=int, default=None)
        parser.add_argument("--ratio", type=float, default=None)
        parser.add_argument("--index", type=str, default=None)
        parser.add_argument(
            "--yaml_path",
            type=str,
            default="./config/defense/atisds/config.yaml",
        )
        parser.add_argument("--exp_yaml_path", type=str, default="none")

        parser.add_argument(
            "--target_label",
            type=int,
            default=None,
            help="Non-negative value manually overrides HTell; negative uses HTell.",
        )
        parser.add_argument("--htell_num_probes", type=int, default=None)
        parser.add_argument("--htell_probe_batch_size", type=int, default=None)
        parser.add_argument("--htell_restarts", type=int, default=None)
        parser.add_argument(
            "--htell_probe_mode",
            choices=["gaussian", "bootstrap", "shuffled", "mixed"],
            default=None,
        )
        parser.add_argument("--htell_probe_scale", type=float, default=None)
        parser.add_argument("--htell_bootstrap_jitter", type=float, default=None)
        parser.add_argument("--htell_temperature", type=float, default=None)
        parser.add_argument("--htell_std_floor_ratio", type=float, default=None)
        parser.add_argument("--htell_nonnegative_ratio", type=float, default=None)
        parser.add_argument("--htell_mad_threshold", type=float, default=None)
        parser.add_argument(
            "--htell_score_aggregation",
            choices=["max", "mean", "top2_mean", "top3_mean"],
            default=None,
        )
        parser.add_argument("--htell_max_feature_samples", type=int, default=None)
        parser.add_argument("--htell_topk", type=int, default=None)
        parser.add_argument("--htell_min_agreement", type=float, default=None)
        parser.add_argument("--htell_min_margin", type=float, default=None)
        parser.add_argument("--htell_min_margin_ratio", type=float, default=None)
        parser.add_argument(
            "--target_refine_mode",
            choices=["off", "uncertain", "always"],
            default=None,
        )
        parser.add_argument("--target_refine_topk", type=int, default=None)
        parser.add_argument("--target_refine_batches", type=int, default=None)
        parser.add_argument("--target_refine_uap_steps", type=int, default=None)
        parser.add_argument("--target_refine_cf_steps", type=int, default=None)
        parser.add_argument("--target_refine_htell_weight", type=float, default=None)
        parser.add_argument("--target_refine_success_weight", type=float, default=None)
        parser.add_argument("--target_refine_confidence_weight", type=float, default=None)
        parser.add_argument("--target_refine_coverage_weight", type=float, default=None)
        parser.add_argument("--target_refine_low_frequency", type=str2bool, default=None)
        parser.add_argument("--target_refine_min_transfer_success", type=float, default=None)
        parser.add_argument("--target_refine_min_transfer_coverage", type=float, default=None)
        parser.add_argument("--target_refine_min_htell_ratio", type=float, default=None)
        parser.add_argument("--target_refine_min_success_gain", type=float, default=None)
        parser.add_argument("--target_refine_min_utility_gain", type=float, default=None)
        parser.add_argument("--target_refine_switch_ratio", type=float, default=None)
        parser.add_argument("--target_refine_strong_transfer_success", type=float, default=None)
        parser.add_argument("--target_refine_strong_transfer_coverage", type=float, default=None)
        parser.add_argument("--target_refine_strong_success_gain", type=float, default=None)
        parser.add_argument("--target_refine_strong_utility_gain", type=float, default=None)

        parser.add_argument("--probe_mode", choices=["individual", "universal", "hybrid"], default=None)
        parser.add_argument("--cf_eps", type=float, default=None)
        parser.add_argument("--cf_step_size", type=float, default=None)
        parser.add_argument("--cf_steps", type=int, default=None)
        parser.add_argument("--cf_random_start", type=str2bool, default=None)
        parser.add_argument("--cf_confidence", type=float, default=None)
        parser.add_argument("--cf_max_per_class", type=int, default=None)
        parser.add_argument("--cf_min_total", type=int, default=None)
        parser.add_argument("--cf_batches", type=int, default=None)
        parser.add_argument("--cf_max_failed_fraction", type=float, default=None)
        parser.add_argument("--cf_individual_max_per_class", type=int, default=None)
        parser.add_argument("--cf_holdout_fraction", type=float, default=None)

        parser.add_argument("--uap_steps", type=int, default=None)
        parser.add_argument("--uap_step_size", type=float, default=None)
        parser.add_argument("--uap_eps", type=float, default=None)
        parser.add_argument("--uap_random_start", type=str2bool, default=None)
        parser.add_argument("--uap_l2_weight", type=float, default=None)
        parser.add_argument("--uap_tv_weight", type=float, default=None)
        parser.add_argument("--uap_log_interval", type=int, default=None)
        parser.add_argument(
            "--low_frequency_probe_mode",
            choices=["off", "auto", "always"],
            default=None,
        )
        parser.add_argument("--low_frequency_kernel_size", type=int, default=None)
        parser.add_argument("--low_frequency_sigma", type=float, default=None)

        parser.add_argument("--target_semantic_rank", type=int, default=None)
        parser.add_argument("--shared_rank", type=int, default=None)
        parser.add_argument("--candidate_rank", type=int, default=None)
        parser.add_argument("--delta_min_norm", type=float, default=None)
        parser.add_argument("--class_mean_weight", type=float, default=None)
        parser.add_argument("--score_consensus_weight", type=float, default=None)
        parser.add_argument("--score_positive_weight", type=float, default=None)
        parser.add_argument("--score_alignment_weight", type=float, default=None)
        parser.add_argument("--score_singular_weight", type=float, default=None)
        parser.add_argument("--min_consensus", type=float, default=None)
        parser.add_argument("--min_positive_fraction", type=float, default=None)
        parser.add_argument("--min_target_alignment", type=float, default=None)
        parser.add_argument("--fallback_basis_enabled", type=str2bool, default=None)
        parser.add_argument("--fallback_min_score", type=float, default=None)
        parser.add_argument("--fallback_min_consensus", type=float, default=None)
        parser.add_argument("--fallback_min_positive_fraction", type=float, default=None)
        parser.add_argument("--fallback_min_target_alignment", type=float, default=None)

        parser.add_argument("--selective_projection", type=str2bool, default=None)
        parser.add_argument("--alpha_steps", type=int, default=None)
        parser.add_argument("--alpha_batch_size", type=int, default=None)
        parser.add_argument("--alpha_lr", type=float, default=None)
        parser.add_argument("--alpha_init", type=float, default=None)
        parser.add_argument("--alpha_clean_weight", type=float, default=None)
        parser.add_argument("--alpha_target_clean_weight", type=float, default=None)
        parser.add_argument("--alpha_recover_weight", type=float, default=None)
        parser.add_argument("--alpha_margin_weight", type=float, default=None)
        parser.add_argument("--alpha_distill_weight", type=float, default=None)
        parser.add_argument("--alpha_sparsity_weight", type=float, default=None)
        parser.add_argument("--alpha_min_recover_improvement", type=float, default=None)
        parser.add_argument("--alpha_min_mean_strength", type=float, default=None)
        parser.add_argument("--alpha_max_clean_acc_drop", type=float, default=None)
        parser.add_argument("--alpha_max_target_acc_drop", type=float, default=None)
        parser.add_argument("--alpha_min_target_clean_acc", type=float, default=None)
        parser.add_argument("--recover_margin", type=float, default=None)
        parser.add_argument("--distill_temperature", type=float, default=None)

        parser.add_argument("--epochs", type=int, default=None)
        parser.add_argument("--finetune_scope", choices=["all", "late", "head"], default=None)
        parser.add_argument("--lr", type=float, default=None, help="Compatibility alias for layer-wise learning rates")
        parser.add_argument("--backbone_lr", type=float, default=None)
        parser.add_argument("--late_lr", type=float, default=None)
        parser.add_argument("--head_lr", type=float, default=None)
        parser.add_argument("--late_layer_patterns", type=str, default=None)
        parser.add_argument("--wd", type=float, default=None)
        parser.add_argument("--sgd_momentum", type=float, default=None)
        parser.add_argument("--freeze_bn_stats", type=str2bool, default=None)
        parser.add_argument("--freeze_bn_affine", type=str2bool, default=None)
        parser.add_argument("--clean_ce_weight", type=float, default=None)
        parser.add_argument("--target_clean_weight", type=float, default=None)
        parser.add_argument("--cf_recover_weight", type=float, default=None)
        parser.add_argument("--cf_margin_weight", type=float, default=None)
        parser.add_argument("--distill_weight", type=float, default=None)
        parser.add_argument("--feature_preserve_weight", type=float, default=None)
        parser.add_argument("--feature_reentry_weight", type=float, default=None)
        parser.add_argument("--classifier_reentry_weight", type=float, default=None)
        parser.add_argument("--hard_reproject", type=str2bool, default=None)

        parser.add_argument("--selection_cf_target_weight", type=float, default=None)
        parser.add_argument("--selection_cf_error_weight", type=float, default=None)
        parser.add_argument("--selection_acc_tradeoff", type=float, default=None)
        parser.add_argument("--selection_target_tradeoff", type=float, default=None)
        parser.add_argument("--eval_bd_each_epoch", type=str2bool, default=None)

    def set_result(self, result_file: str) -> None:
        self.result_file = result_file
        save_path = os.path.join(
            "record", result_file, "defense", "tsid_v2", self.args.yaml_name, ""
        )
        os.makedirs(save_path, exist_ok=True)
        self.args.save_path = save_path
        if self.args.checkpoint_save is None:
            self.args.checkpoint_save = os.path.join(save_path, "checkpoint", "")
        if self.args.log is None:
            self.args.log = os.path.join(save_path, "log", "")
        os.makedirs(self.args.checkpoint_save, exist_ok=True)
        os.makedirs(self.args.log, exist_ok=True)
        self.result = load_attack_result(
            os.path.join("record", result_file, "attack_result.pt")
        )

    def set_logger(self) -> None:
        formatter = logging.Formatter(
            fmt="%(asctime)s [%(levelname)-8s] [%(filename)s:%(lineno)d] %(message)s",
            datefmt="%Y-%m-%d:%H:%M:%S",
        )
        logger = logging.getLogger()
        logger.handlers.clear()
        file_handler = logging.FileHandler(
            os.path.join(
                self.args.log,
                time.strftime("%Y_%m_%d_%H_%M_%S", time.localtime()) + ".log",
            )
        )
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
        console_handler = logging.StreamHandler()
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)
        logger.setLevel(logging.INFO)
        logging.info(pformat(self.args.__dict__))
        try:
            logging.info(pformat(get_git_info()))
        except Exception as exc:
            logging.info("Getting git info failed: %s", exc)

    def _build_model(self) -> nn.Module:
        model = generate_cls_model(self.args.model, self.args.num_classes)
        state = normalize_state_dict_keys(self.result["model"])
        try:
            model.load_state_dict(state, strict=True)
        except RuntimeError:
            missing, unexpected = model.load_state_dict(state, strict=False)
            logging.warning(
                "Loaded attack model with strict=False: missing=%s unexpected=%s",
                missing,
                unexpected,
            )
        if "," in str(self.args.device):
            ids = [int(item) for item in str(self.args.device)[5:].split(",")]
            model = nn.DataParallel(model, device_ids=ids)
            self.args.device = "cuda:%d" % ids[0]
        return model.to(self.args.device)

    @staticmethod
    def _label_transform_from_wrapper(wrapper):
        """Read the label transform without triggering wrapper.__getattr__."""
        return wrapper.__dict__.get("wrap_label_transform", None)

    def _make_clean_wrapper(self, selected: np.ndarray, train: bool):
        """Build an independent clean subset wrapper without copy.copy().

        BackdoorBench's dataset_wrapper_with_transform implements __getattr__, and
        Python's shallow-copy reconstruction probes __setstate__.  On some project
        versions that probe recursively falls through to wrapped_dataset and raises
        RecursionError.  Constructing a fresh wrapper is both safer and clearer.
        """
        base_wrapper = self.result["clean_train"]
        dataset = prepro_cls_DatasetBD_v2(base_wrapper.wrapped_dataset)
        dataset.subset(selected)
        img_transform = get_transform(
            self.args.dataset,
            self.args.input_height,
            self.args.input_width,
            train=train,
        )
        return dataset_wrapper_with_transform(
            dataset,
            img_transform,
            self._label_transform_from_wrapper(base_wrapper),
        )

    def _make_eval_wrapper(self, key: str, img_transform):
        """Re-wrap a test dataset without copying or mutating the loaded wrapper."""
        base_wrapper = self.result[key]
        return dataset_wrapper_with_transform(
            base_wrapper.wrapped_dataset,
            img_transform,
            self._label_transform_from_wrapper(base_wrapper),
        )

    def _build_loaders(self):
        args = self.args
        total_length = len(self.result["clean_train"].wrapped_dataset)
        if isinstance(args.index, str) and args.index.strip().lower() in {"", "none", "null"}:
            args.index = None
        selected = np.asarray(choose_index(args, total_length), dtype=np.int64)
        if selected.size == 0:
            raise RuntimeError("The reserved clean subset is empty.")
        np.savetxt(os.path.join(args.log, "index.txt"), selected, fmt="%d")

        train_set = self._make_clean_wrapper(selected, train=True)
        analysis_set = self._make_clean_wrapper(selected, train=False)
        train_loader = torch.utils.data.DataLoader(
            train_set,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            shuffle=True,
            drop_last=False,
            pin_memory=args.pin_memory,
        )
        analysis_loader = torch.utils.data.DataLoader(
            analysis_set,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            shuffle=False,
            drop_last=False,
            pin_memory=args.pin_memory,
        )

        test_transform = get_transform(
            args.dataset, args.input_height, args.input_width, train=False
        )
        clean_testset = self._make_eval_wrapper("clean_test", test_transform)
        clean_test_loader = torch.utils.data.DataLoader(
            clean_testset,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            shuffle=False,
            drop_last=False,
            pin_memory=args.pin_memory,
        )
        bd_testset = self._make_eval_wrapper("bd_test", test_transform)
        bd_test_loader = torch.utils.data.DataLoader(
            bd_testset,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            shuffle=False,
            drop_last=False,
            pin_memory=args.pin_memory,
        )
        logging.info(
            "Reserved clean subset: %d/%d (%.3f%%)",
            len(analysis_set),
            total_length,
            100.0 * len(analysis_set) / max(total_length, 1),
        )
        return train_loader, analysis_loader, clean_test_loader, bd_test_loader

    @staticmethod
    def _one_sided_mad(values: Sequence[float], direction: str) -> np.ndarray:
        """Robust one-sided MAD score used by the original HTell/CEPA code."""
        array = np.asarray(values, dtype=np.float64)
        if len(array) < 3:
            return np.zeros_like(array)
        median = np.median(array)
        mad = np.median(np.abs(array - median))
        if mad < 1e-12:
            mad = max(float(np.std(array)), 1e-12)
        if direction == "high":
            score = 0.67448975 * (array - median) / mad
        elif direction == "low":
            score = 0.67448975 * (median - array) / mad
        else:
            raise ValueError(direction)
        return np.maximum(score, 0.0)

    @staticmethod
    def _aggregate_htell_scores(values: Sequence[float], mode: str) -> float:
        ordered = sorted((float(value) for value in values), reverse=True)
        if not ordered:
            return 0.0
        if mode == "mean":
            return float(np.mean(ordered))
        if mode == "top2_mean":
            return float(np.mean(ordered[: min(2, len(ordered))]))
        if mode == "top3_mean":
            return float(np.mean(ordered[: min(3, len(ordered))]))
        return float(ordered[0])

    def _make_htell_probe_block(
        self,
        clean_features: torch.Tensor,
        count: int,
        mode: str,
        generator: torch.Generator,
    ) -> torch.Tensor:
        device = clean_features.device
        count = max(1, int(count))
        mean = clean_features.mean(dim=0)
        std = clean_features.std(dim=0, unbiased=False)
        positive_std = std[std > 0]
        global_scale = (
            float(positive_std.median().item())
            if positive_std.numel() > 0
            else max(float(clean_features.std(unbiased=False).item()), 1e-6)
        )
        std_floor = max(
            global_scale * float(self.args.htell_std_floor_ratio), 1e-6
        )
        std = std.clamp_min(std_floor)
        scale = float(self.args.htell_probe_scale)

        if mode == "gaussian":
            probes = mean.unsqueeze(0) + torch.randn(
                count,
                clean_features.shape[1],
                device=device,
                generator=generator,
            ) * std.unsqueeze(0) * scale
        elif mode == "bootstrap":
            indices = torch.randint(
                0, len(clean_features), (count,), device=device, generator=generator
            )
            probes = clean_features[indices].clone()
            probes += torch.randn(
                probes.shape, device=device, generator=generator
            ) * std.unsqueeze(0) * float(self.args.htell_bootstrap_jitter) * scale
        elif mode == "shuffled":
            sample_indices = torch.randint(
                0,
                len(clean_features),
                (count, clean_features.shape[1]),
                device=device,
                generator=generator,
            )
            dimension_indices = torch.arange(clean_features.shape[1], device=device)
            probes = clean_features[
                sample_indices, dimension_indices.unsqueeze(0)
            ]
            probes = mean.unsqueeze(0) + (probes - mean.unsqueeze(0)) * scale
        else:
            raise ValueError("Unsupported HTell probe mode: %s" % mode)

        nonnegative_fraction = float((clean_features >= 0).float().mean().item())
        if nonnegative_fraction >= float(self.args.htell_nonnegative_ratio):
            probes = probes.clamp_min(0.0)
        return probes

    def _generate_htell_probes(
        self,
        clean_features: torch.Tensor,
        count: int,
        generator: torch.Generator,
    ) -> torch.Tensor:
        mode = str(self.args.htell_probe_mode)
        if mode != "mixed":
            return self._make_htell_probe_block(
                clean_features, count, mode, generator
            )

        modes = ("gaussian", "bootstrap", "shuffled")
        base = count // len(modes)
        remainder = count % len(modes)
        blocks = [
            self._make_htell_probe_block(
                clean_features,
                base + (1 if index < remainder else 0),
                block_mode,
                generator,
            )
            for index, block_mode in enumerate(modes)
            if base + (1 if index < remainder else 0) > 0
        ]
        probes = torch.cat(blocks, dim=0)
        permutation = torch.randperm(
            len(probes), device=probes.device, generator=generator
        )
        return probes[permutation]

    def _htell_head_response_statistics(
        self,
        classifier: nn.Linear,
        features: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        num_classes = int(classifier.out_features)
        device = features.device
        probability_sum = torch.zeros(num_classes, dtype=torch.float64, device=device)
        probability_square_sum = torch.zeros_like(probability_sum)
        normalized_logit_sum = torch.zeros_like(probability_sum)
        prediction_counts = torch.zeros_like(probability_sum)
        total = 0
        batch_size = max(1, int(self.args.htell_probe_batch_size))
        temperature = max(float(self.args.htell_temperature), 1e-6)

        with torch.inference_mode():
            for start in range(0, len(features), batch_size):
                batch = features[start : start + batch_size]
                logits = classifier(batch)
                probabilities = F.softmax(logits / temperature, dim=1)
                centered = logits - logits.mean(dim=1, keepdim=True)
                logit_scale = centered.std(
                    dim=1, keepdim=True, unbiased=False
                ).clamp_min(1e-6)
                normalized_logits = centered / logit_scale

                probability_sum += probabilities.double().sum(dim=0)
                probability_square_sum += probabilities.double().pow(2).sum(dim=0)
                normalized_logit_sum += normalized_logits.double().sum(dim=0)
                prediction_counts += torch.bincount(
                    logits.argmax(dim=1), minlength=num_classes
                ).double()
                total += len(batch)

        if total <= 0:
            raise RuntimeError("HTell received zero feature vectors.")
        return {
            "mean_probability": (probability_sum / total).float(),
            "rms_probability": torch.sqrt(
                probability_square_sum / total
            ).float(),
            "prediction_ratio": (prediction_counts / total).float(),
            "normalized_logit": (normalized_logit_sum / total).float(),
        }

    def _run_htell_target_localization(
        self,
        classifier_name: str,
        classifier: nn.Linear,
        clean_features_cpu: torch.Tensor,
    ) -> Tuple[int, List[Dict[str, Any]], Dict[str, Any]]:
        args = self.args
        max_samples = max(1, int(args.htell_max_feature_samples))
        clean_features_cpu = clean_features_cpu[:max_samples].float().contiguous()
        if clean_features_cpu.ndim != 2:
            raise RuntimeError(
                "HTell expected a two-dimensional clean feature bank, got %s."
                % (tuple(clean_features_cpu.shape),)
            )
        if clean_features_cpu.shape[1] != int(classifier.in_features):
            raise RuntimeError(
                "HTell feature dimension mismatch: got %d, classifier expects %d."
                % (clean_features_cpu.shape[1], classifier.in_features)
            )
        if not torch.isfinite(clean_features_cpu).all():
            raise RuntimeError("HTell clean features contain NaN or Inf values.")

        device = classifier.weight.device
        clean_features = clean_features_cpu.to(device)
        clean_stats = self._htell_head_response_statistics(
            classifier, clean_features
        )

        restart_stats: List[Dict[str, torch.Tensor]] = []
        restart_targets: List[int] = []
        for restart in range(max(1, int(args.htell_restarts))):
            seed = int(args.random_seed) + 104729 * (restart + 1)
            generator = torch.Generator(device=device)
            generator.manual_seed(seed)
            probes = self._generate_htell_probes(
                clean_features, max(1, int(args.htell_num_probes)), generator
            )
            stats = self._htell_head_response_statistics(classifier, probes)
            restart_stats.append(stats)
            restart_targets.append(
                int(stats["mean_probability"].argmax().item())
            )

        keys = tuple(restart_stats[0].keys())
        averaged = {
            key: torch.stack([item[key] for item in restart_stats], dim=0).mean(dim=0)
            for key in keys
        }
        excess_probability = (
            averaged["mean_probability"] - clean_stats["mean_probability"]
        )
        excess_prediction = (
            averaged["prediction_ratio"] - clean_stats["prediction_ratio"]
        )
        components = {
            "mean_probability_mad": self._one_sided_mad(
                averaged["mean_probability"].detach().cpu().numpy(), "high"
            ),
            "rms_probability_mad": self._one_sided_mad(
                averaged["rms_probability"].detach().cpu().numpy(), "high"
            ),
            "prediction_ratio_mad": self._one_sided_mad(
                averaged["prediction_ratio"].detach().cpu().numpy(), "high"
            ),
            "normalized_logit_mad": self._one_sided_mad(
                averaged["normalized_logit"].detach().cpu().numpy(), "high"
            ),
            "excess_probability_mad": self._one_sided_mad(
                excess_probability.detach().cpu().numpy(), "high"
            ),
            "excess_prediction_mad": self._one_sided_mad(
                excess_prediction.detach().cpu().numpy(), "high"
            ),
        }
        target_votes = np.bincount(
            restart_targets, minlength=int(args.num_classes)
        )
        rows: List[Dict[str, Any]] = []
        aggregation = str(args.htell_score_aggregation)
        for target in range(int(args.num_classes)):
            component_values = [
                float(array[target]) for array in components.values()
            ]
            combined = self._aggregate_htell_scores(
                component_values, aggregation
            )
            rows.append(
                {
                    "target_class": int(target),
                    "head_layer": classifier_name,
                    "mean_probability": float(
                        averaged["mean_probability"][target].item()
                    ),
                    "rms_probability": float(
                        averaged["rms_probability"][target].item()
                    ),
                    "prediction_ratio": float(
                        averaged["prediction_ratio"][target].item()
                    ),
                    "normalized_logit": float(
                        averaged["normalized_logit"][target].item()
                    ),
                    "clean_mean_probability": float(
                        clean_stats["mean_probability"][target].item()
                    ),
                    "clean_prediction_ratio": float(
                        clean_stats["prediction_ratio"][target].item()
                    ),
                    "excess_probability": float(excess_probability[target].item()),
                    "excess_prediction": float(excess_prediction[target].item()),
                    "restart_votes": int(target_votes[target]),
                    **{
                        name: float(array[target])
                        for name, array in components.items()
                    },
                    "combined_mad": float(combined),
                }
            )

        rows.sort(key=lambda item: item["combined_mad"], reverse=True)
        for rank, row in enumerate(rows, start=1):
            row["rank"] = int(rank)
            row["restart_vote_ratio"] = float(
                int(row["restart_votes"]) / max(1, int(args.htell_restarts))
            )

        best = dict(rows[0])
        target = int(best["target_class"])
        score_margin = (
            float(rows[0]["combined_mad"]) - float(rows[1]["combined_mad"])
            if len(rows) > 1
            else float(rows[0]["combined_mad"])
        )
        score_margin_ratio = float(score_margin) / max(
            abs(float(rows[0]["combined_mad"])), 1e-12
        )
        restart_agreement = float(
            int(best["restart_votes"]) / max(1, int(args.htell_restarts))
        )
        confidence_passed = bool(
            float(best["combined_mad"]) >= float(args.htell_mad_threshold)
            and restart_agreement >= float(args.htell_min_agreement)
            and float(score_margin) >= float(args.htell_min_margin)
            and float(score_margin_ratio) >= float(args.htell_min_margin_ratio)
        )
        topk_count = max(1, min(int(args.htell_topk), len(rows)))
        summary: Dict[str, Any] = {
            "task": "htell_target_localization_before_tsid",
            "target_source": "htell",
            "predicted_target_class": target,
            "target_score": float(best["combined_mad"]),
            "score_margin_to_second": float(score_margin),
            "score_margin_ratio": float(score_margin_ratio),
            "restart_target_agreement": float(restart_agreement),
            "mad_threshold": float(args.htell_mad_threshold),
            "above_mad_threshold": bool(
                float(best["combined_mad"]) >= float(args.htell_mad_threshold)
            ),
            "confidence_passed": confidence_passed,
            "confidence_thresholds": {
                "min_agreement": float(args.htell_min_agreement),
                "min_margin": float(args.htell_min_margin),
                "min_margin_ratio": float(args.htell_min_margin_ratio),
            },
            "head_layer": classifier_name,
            "num_clean_samples": int(len(clean_features_cpu)),
            "num_probes_per_restart": int(args.htell_num_probes),
            "num_restarts": int(args.htell_restarts),
            "probe_mode": str(args.htell_probe_mode),
            "score_aggregation": str(args.htell_score_aggregation),
            "topk": [
                {
                    "rank": int(row["rank"]),
                    "target_class": int(row["target_class"]),
                    "combined_mad": float(row["combined_mad"]),
                    "restart_votes": int(row["restart_votes"]),
                    "restart_vote_ratio": float(row["restart_vote_ratio"]),
                }
                for row in rows[:topk_count]
            ],
            "uses_real_trigger": False,
            "uses_bd_test": False,
            "uses_attack_asr": False,
        }
        self._write_csv(
            os.path.join(args.save_path, "htell_target_scores.csv"), rows
        )
        with open(
            os.path.join(args.save_path, "htell_target_summary.json"),
            "w",
            encoding="utf-8",
        ) as handle:
            json.dump(summary, handle, indent=2, ensure_ascii=False)

        logging.info(
            "HTell predicted target=%d MAD=%.6f agreement=%.2f%% margin=%.6f topk=%s",
            target,
            float(summary["target_score"]),
            100.0 * float(summary["restart_target_agreement"]),
            float(summary["score_margin_to_second"]),
            summary["topk"],
        )
        return target, rows, summary

    def _resolve_target_label(
        self,
        classifier_name: str,
        classifier: nn.Linear,
        clean_features_cpu: torch.Tensor,
    ) -> Tuple[int, List[Dict[str, Any]], Dict[str, Any]]:
        manual_target = int(self.args.target_label)
        if manual_target >= 0:
            if not 0 <= manual_target < int(self.args.num_classes):
                raise ValueError("target_label is outside the valid class range.")
            summary = {
                "task": "manual_target_override",
                "target_source": "manual",
                "predicted_target_class": manual_target,
                "uses_bd_test": False,
            }
            self._target_selection_reliability = "manual"
            summary["target_selection_reliability"] = self._target_selection_reliability
            logging.info("Using manually supplied target label: %d", manual_target)
            return manual_target, [], summary
        return self._run_htell_target_localization(
            classifier_name, classifier, clean_features_cpu
        )

    @torch.no_grad()
    def _collect_clean_feature_bank(
        self,
        model: nn.Module,
        tap: LinearInputTap,
        loader,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        model.eval()
        features: List[torch.Tensor] = []
        labels_all: List[torch.Tensor] = []
        for batch in loader:
            images, labels = unpack_batch(batch)
            images = images.to(self.args.device, non_blocking=self.args.non_blocking)
            _, current = forward_with_feature(model, tap, images)
            features.append(current.detach().float().cpu())
            labels_all.append(labels.detach().long().cpu())
        if not features:
            raise RuntimeError("No clean features were collected.")
        return torch.cat(features, dim=0), torch.cat(labels_all, dim=0)

    def _lowpass_delta(self, delta: torch.Tensor) -> torch.Tensor:
        """Project an image perturbation onto a smooth low-frequency subspace."""
        kernel_size = max(3, int(self.args.low_frequency_kernel_size))
        if kernel_size % 2 == 0:
            kernel_size += 1
        sigma = max(float(self.args.low_frequency_sigma), 1e-3)
        coordinates = torch.arange(
            kernel_size, device=delta.device, dtype=delta.dtype
        ) - (kernel_size - 1) / 2.0
        gaussian_1d = torch.exp(-(coordinates.square()) / (2.0 * sigma * sigma))
        gaussian_1d = gaussian_1d / gaussian_1d.sum().clamp_min(1e-12)
        kernel_2d = torch.outer(gaussian_1d, gaussian_1d)
        kernel = kernel_2d.view(1, 1, kernel_size, kernel_size).repeat(
            delta.shape[1], 1, 1, 1
        )
        return F.conv2d(
            delta,
            kernel,
            padding=kernel_size // 2,
            groups=delta.shape[1],
        )

    def _targeted_pgd(
        self,
        model: nn.Module,
        images: torch.Tensor,
        target: int,
        steps: Optional[int] = None,
        low_frequency: bool = False,
    ) -> torch.Tensor:
        args = self.args
        steps = int(args.cf_steps if steps is None else steps)
        base = images.detach()
        if bool(args.cf_random_start):
            adv = base + torch.empty_like(base).uniform_(-args.cf_eps, args.cf_eps)
        else:
            adv = base.clone()
        lower = base - float(args.cf_eps)
        upper = base + float(args.cf_eps)
        adv = torch.maximum(torch.minimum(adv, upper), lower).detach()
        targets = torch.full(
            (images.size(0),), int(target), dtype=torch.long, device=images.device
        )
        for _ in range(max(1, steps)):
            adv.requires_grad_(True)
            loss = F.cross_entropy(model(adv), targets)
            gradient = torch.autograd.grad(loss, adv, only_inputs=True)[0]
            if low_frequency:
                gradient = self._lowpass_delta(gradient)
            adv = adv.detach() - float(args.cf_step_size) * gradient.sign()
            if low_frequency:
                perturbation = self._lowpass_delta(adv - base)
                adv = base + perturbation
            adv = torch.maximum(torch.minimum(adv, upper), lower).detach()
        return adv

    def _learn_universal_probe(
        self,
        model: nn.Module,
        loader,
        target: int,
        steps: Optional[int] = None,
        low_frequency: bool = False,
        log_prefix: str = "Universal probe",
    ) -> torch.Tensor:
        args = self.args
        steps = int(args.uap_steps if steps is None else steps)
        device = torch.device(args.device)
        shape = (1, int(args.input_channel), int(args.input_height), int(args.input_width))
        if bool(args.uap_random_start):
            delta = torch.empty(shape, device=device).uniform_(-args.uap_eps, args.uap_eps)
        else:
            delta = torch.zeros(shape, device=device)
        delta.requires_grad_(True)

        old_flags = [parameter.requires_grad for parameter in model.parameters()]
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        model.eval()
        iterator = iter(loader)
        try:
            for step in range(1, max(1, steps) + 1):
                try:
                    batch = next(iterator)
                except StopIteration:
                    iterator = iter(loader)
                    batch = next(iterator)
                images, labels = unpack_batch(batch)
                mask = labels.long() != int(target)
                if int(mask.sum()) == 0:
                    continue
                images = images[mask].to(device, non_blocking=args.non_blocking)
                targets = torch.full(
                    (images.size(0),), int(target), dtype=torch.long, device=device
                )
                adv = images + delta
                lower = images - float(args.uap_eps)
                upper = images + float(args.uap_eps)
                adv = torch.maximum(torch.minimum(adv, upper), lower)
                logits = model(adv)
                loss_target = F.cross_entropy(logits, targets)
                loss_l2 = delta.square().mean()
                loss_tv = total_variation(delta)
                loss = (
                    loss_target
                    + float(args.uap_l2_weight) * loss_l2
                    + float(args.uap_tv_weight) * loss_tv
                )
                gradient = torch.autograd.grad(loss, delta, only_inputs=True)[0]
                if low_frequency:
                    gradient = self._lowpass_delta(gradient)
                with torch.no_grad():
                    delta.sub_(float(args.uap_step_size) * gradient.sign())
                    if low_frequency:
                        delta.copy_(self._lowpass_delta(delta))
                    delta.clamp_(-float(args.uap_eps), float(args.uap_eps))
                if (
                    step == 1
                    or step % max(1, int(args.uap_log_interval)) == 0
                    or step == max(1, steps)
                ):
                    with torch.no_grad():
                        success = (logits.argmax(dim=1) == int(target)).float().mean()
                    logging.info(
                        "%s step=%d loss=%.6f target=%.6f l2=%.6f tv=%.6f success=%.4f",
                        log_prefix,
                        step,
                        float(loss.item()),
                        float(loss_target.item()),
                        float(loss_l2.item()),
                        float(loss_tv.item()),
                        float(success.item()),
                    )
        finally:
            for parameter, flag in zip(model.parameters(), old_flags):
                parameter.requires_grad_(flag)
        return delta.detach().cpu()

    def _evaluate_target_pilot(
        self,
        model: nn.Module,
        loader,
        target: int,
        mode: str,
        universal_delta: Optional[torch.Tensor] = None,
    ) -> Dict[str, float]:
        """Evaluate a target candidate using only reserved clean images."""
        args = self.args
        successes = 0
        total = 0
        confidence_sum = 0.0
        source_seen: Dict[int, int] = defaultdict(int)
        source_success: Dict[int, int] = defaultdict(int)
        old_flags = [parameter.requires_grad for parameter in model.parameters()]
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        model.eval()
        try:
            for batch_index, batch in enumerate(loader):
                if batch_index >= max(1, int(args.target_refine_batches)):
                    break
                images, labels = unpack_batch(batch)
                labels = labels.long()
                mask = labels != int(target)
                if int(mask.sum()) == 0:
                    continue
                images = images[mask].to(args.device, non_blocking=args.non_blocking)
                sources = labels[mask].to(args.device, non_blocking=args.non_blocking)
                if mode == "individual":
                    adv = self._targeted_pgd(
                        model,
                        images,
                        target,
                        steps=int(args.target_refine_cf_steps),
                        low_frequency=False,
                    )
                elif mode in {"universal", "low_frequency"}:
                    if universal_delta is None:
                        raise ValueError("Pilot universal mode requires a perturbation.")
                    delta = universal_delta.to(images.device, images.dtype)
                    eps = float(args.uap_eps)
                    adv = torch.maximum(
                        torch.minimum(images + delta, images + eps), images - eps
                    ).detach()
                else:
                    raise ValueError("Unknown pilot mode: %s" % mode)

                with torch.no_grad():
                    logits = model(adv)
                    probabilities = F.softmax(logits, dim=1)[:, int(target)]
                    predictions = logits.argmax(dim=1)
                    current_success = predictions.eq(int(target))
                successes += int(current_success.sum().item())
                total += int(current_success.numel())
                confidence_sum += float(probabilities.sum().item())
                for source, success in zip(sources.tolist(), current_success.tolist()):
                    source_seen[int(source)] += 1
                    if bool(success):
                        source_success[int(source)] += 1
        finally:
            for parameter, flag in zip(model.parameters(), old_flags):
                parameter.requires_grad_(flag)

        covered = sum(1 for source in source_seen if source_success[source] > 0)
        return {
            "success_rate": float(successes / max(total, 1)),
            "mean_target_confidence": float(confidence_sum / max(total, 1)),
            "source_coverage": float(covered / max(len(source_seen), 1)),
            "num_samples": float(total),
            "num_source_classes": float(len(source_seen)),
        }

    def _refine_target_label(
        self,
        model: nn.Module,
        loader,
        initial_target: int,
        htell_rows: List[Dict[str, Any]],
        htell_summary: Dict[str, Any],
    ) -> Tuple[int, Dict[str, Any]]:
        """Re-rank HTell candidates using *transferable* clean-only probes.

        Individual targeted PGD is intentionally excluded from target selection.
        On a high-capacity classifier it can drive almost every candidate class to
        nearly 100% success, so it measures generic adversarial accessibility rather
        than a class-specific backdoor sink.  Universal and low-frequency universal
        probes are much more discriminative because one perturbation must transfer
        across many images and source classes.
        """
        args = self.args
        mode = str(args.target_refine_mode)
        confidence_passed = bool(htell_summary.get("confidence_passed", True))
        should_refine = bool(
            htell_summary.get("target_source") == "htell"
            and mode != "off"
            and (mode == "always" or not confidence_passed)
            and htell_rows
        )
        htell_summary["refinement_requested"] = should_refine
        if not should_refine:
            if args.low_frequency_probe_mode == "auto" and not confidence_passed:
                self._use_low_frequency_probe = True
            if htell_summary.get("target_source") == "manual":
                self._target_selection_reliability = "manual"
            else:
                self._target_selection_reliability = (
                    "htell_confident" if confidence_passed else "htell_uncertain"
                )
            htell_summary["target_selection_reliability"] = (
                self._target_selection_reliability
            )
            return int(initial_target), htell_summary

        candidate_count = max(1, min(int(args.target_refine_topk), len(htell_rows)))
        candidates = htell_rows[:candidate_count]
        top_htell = max(float(candidates[0]["combined_mad"]), 1e-12)
        diagnostics: List[Dict[str, Any]] = []

        def transfer_utility(metrics: Dict[str, float]) -> float:
            return (
                float(args.target_refine_success_weight) * metrics["success_rate"]
                + float(args.target_refine_confidence_weight)
                * metrics["mean_target_confidence"]
                + float(args.target_refine_coverage_weight)
                * metrics["source_coverage"]
            )

        for row in candidates:
            candidate = int(row["target_class"])
            standard_delta = self._learn_universal_probe(
                model,
                loader,
                candidate,
                steps=int(args.target_refine_uap_steps),
                low_frequency=False,
                log_prefix="Pilot UAP target=%d" % candidate,
            )
            probe_results: Dict[str, Dict[str, float]] = {
                "universal": self._evaluate_target_pilot(
                    model, loader, candidate, "universal", standard_delta
                ),
                # Retained only as a diagnostic.  It is not used for target ranking.
                "individual": self._evaluate_target_pilot(
                    model, loader, candidate, "individual"
                ),
            }
            if bool(args.target_refine_low_frequency):
                low_delta = self._learn_universal_probe(
                    model,
                    loader,
                    candidate,
                    steps=int(args.target_refine_uap_steps),
                    low_frequency=True,
                    log_prefix="Pilot low-frequency UAP target=%d" % candidate,
                )
                probe_results["low_frequency"] = self._evaluate_target_pilot(
                    model, loader, candidate, "low_frequency", low_delta
                )

            transferable = [
                (name, probe_results[name])
                for name in ("universal", "low_frequency")
                if name in probe_results
            ]
            best_mode, best_probe = max(
                transferable, key=lambda item: transfer_utility(item[1])
            )
            best_transfer_utility = transfer_utility(best_probe)
            htell_normalized = float(row["combined_mad"]) / top_htell
            candidate_score = (
                float(args.target_refine_htell_weight) * htell_normalized
                + best_transfer_utility
            )
            diagnostics.append(
                {
                    "target_class": candidate,
                    "htell_rank": int(row.get("rank", 0)),
                    "htell_score": float(row["combined_mad"]),
                    "htell_normalized": float(htell_normalized),
                    "best_probe_mode": best_mode,
                    "best_probe": best_probe,
                    "transfer_utility": float(best_transfer_utility),
                    "individual_probe_diagnostic": probe_results.get("individual", {}),
                    "probe_results": probe_results,
                    "refinement_score": float(candidate_score),
                }
            )

        diagnostics.sort(key=lambda item: item["refinement_score"], reverse=True)
        initial_diag = next(
            (item for item in diagnostics if int(item["target_class"]) == int(initial_target)),
            diagnostics[0],
        )
        challenger = diagnostics[0]
        min_success = float(args.target_refine_min_transfer_success)
        min_coverage = float(args.target_refine_min_transfer_coverage)
        min_htell_ratio = float(args.target_refine_min_htell_ratio)
        min_success_gain = float(args.target_refine_min_success_gain)
        min_utility_gain = float(args.target_refine_min_utility_gain)
        switch_ratio = max(float(args.target_refine_switch_ratio), 1.0)

        challenger_score = float(challenger["refinement_score"])
        initial_score = max(float(initial_diag["refinement_score"]), 1e-12)
        challenger_success = float(challenger["best_probe"]["success_rate"])
        initial_success = float(initial_diag["best_probe"]["success_rate"])
        challenger_coverage = float(challenger["best_probe"]["source_coverage"])
        initial_coverage = float(initial_diag["best_probe"]["source_coverage"])
        challenger_utility = float(challenger["transfer_utility"])
        initial_utility = float(initial_diag["transfer_utility"])
        success_gain = challenger_success - initial_success
        coverage_gain = challenger_coverage - initial_coverage
        utility_gain = challenger_utility - initial_utility
        htell_ratio = float(challenger["htell_normalized"])

        switch_gates = {
            "absolute_success": challenger_success >= min_success,
            "absolute_coverage": challenger_coverage >= min_coverage,
            "htell_support": htell_ratio >= min_htell_ratio,
            "success_gain": success_gain >= min_success_gain,
            "utility_gain": utility_gain >= min_utility_gain,
            "score_ratio": challenger_score >= switch_ratio * initial_score,
        }
        # Strong transfer override: when one universal perturbation transfers to
        # most images/classes and dominates the HTell top-1 by a wide margin,
        # refusing the switch solely because of weak HTell rank support is less
        # reliable than the clean-only transfer evidence itself.
        strong_switch_gates = {
            "strong_success": challenger_success
            >= float(args.target_refine_strong_transfer_success),
            "strong_coverage": challenger_coverage
            >= float(args.target_refine_strong_transfer_coverage),
            "strong_success_gain": success_gain
            >= float(args.target_refine_strong_success_gain),
            "strong_utility_gain": utility_gain
            >= float(args.target_refine_strong_utility_gain),
            "strong_score_ratio": challenger_score >= switch_ratio * initial_score,
        }
        challenger["switch_diagnostics"] = {
            "initial_target": int(initial_target),
            "initial_success": initial_success,
            "challenger_success": challenger_success,
            "success_gain": success_gain,
            "initial_coverage": initial_coverage,
            "challenger_coverage": challenger_coverage,
            "coverage_gain": coverage_gain,
            "initial_utility": initial_utility,
            "challenger_utility": challenger_utility,
            "utility_gain": utility_gain,
            "htell_ratio": htell_ratio,
            "score_ratio": challenger_score / initial_score,
            "thresholds": {
                "min_transfer_success": min_success,
                "min_transfer_coverage": min_coverage,
                "min_htell_ratio": min_htell_ratio,
                "min_success_gain": min_success_gain,
                "min_utility_gain": min_utility_gain,
                "min_score_ratio": switch_ratio,
            },
            "gates": switch_gates,
            "strong_thresholds": {
                "strong_transfer_success": float(
                    args.target_refine_strong_transfer_success
                ),
                "strong_transfer_coverage": float(
                    args.target_refine_strong_transfer_coverage
                ),
                "strong_success_gain": float(
                    args.target_refine_strong_success_gain
                ),
                "strong_utility_gain": float(
                    args.target_refine_strong_utility_gain
                ),
            },
            "strong_gates": strong_switch_gates,
        }
        safe_to_switch = all(bool(value) for value in switch_gates.values())
        strong_to_switch = all(
            bool(value) for value in strong_switch_gates.values()
        )

        if int(challenger["target_class"]) == int(initial_target):
            selected = challenger
            selection_reason = "initial_target_remains_best_transfer_candidate"
            self._target_selection_reliability = "transfer_confirmed"
        elif strong_to_switch:
            selected = challenger
            selection_reason = "switched_by_strong_transfer_override"
            self._target_selection_reliability = "strong_transfer_override"
        elif safe_to_switch:
            selected = challenger
            selection_reason = "switched_by_conservative_transfer_consensus"
            self._target_selection_reliability = "conservative_transfer_consensus"
        else:
            selected = initial_diag
            failed = [name for name, passed in switch_gates.items() if not passed]
            selection_reason = (
                "kept_initial_target_failed_switch_gates:" + ",".join(failed)
            )
            self._target_selection_reliability = (
                "htell_confident" if confidence_passed else "transfer_ambiguous"
            )

        refined_target = int(selected["target_class"])
        htell_summary["initial_predicted_target_class"] = int(initial_target)
        htell_summary["predicted_target_class"] = refined_target
        htell_summary["refined_target_class"] = refined_target
        htell_summary["target_refined"] = bool(refined_target != int(initial_target))
        htell_summary["target_refinement"] = diagnostics
        htell_summary["target_refinement_reason"] = selection_reason
        htell_summary["target_selection_reliability"] = (
            self._target_selection_reliability
        )
        htell_summary["selected_probe_profile"] = str(selected["best_probe_mode"])
        htell_summary["selected_transfer_success"] = float(
            selected["best_probe"]["success_rate"]
        )

        if args.low_frequency_probe_mode == "auto":
            # Uncertain HTell alone is not evidence that the attack is low-frequency.
            # Enable this expensive branch only when the selected class is actually
            # better explained by a successful low-frequency universal probe.
            self._use_low_frequency_probe = bool(
                selected["best_probe_mode"] == "low_frequency"
                and float(selected["best_probe"]["success_rate"]) >= min_success
            )
        logging.info(
            "Target refinement: initial=%d refined=%d reason=%s low_frequency=%s candidates=%s",
            int(initial_target),
            refined_target,
            selection_reason,
            self._use_low_frequency_probe,
            diagnostics,
        )
        with open(
            os.path.join(args.save_path, "htell_target_summary.json"),
            "w",
            encoding="utf-8",
        ) as handle:
            json.dump(htell_summary, handle, indent=2, ensure_ascii=False)
        return refined_target, htell_summary

    def _collect_probe_entries(
        self,
        model: nn.Module,
        tap: LinearInputTap,
        loader,
        target: int,
        mode: str,
        universal_delta: Optional[torch.Tensor] = None,
    ) -> List[Dict[str, object]]:
        args = self.args
        entries: List[Dict[str, object]] = []
        model.eval()
        old_flags = [parameter.requires_grad for parameter in model.parameters()]
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        try:
            for batch_index, batch in enumerate(loader):
                if int(args.cf_batches) > 0 and batch_index >= int(args.cf_batches):
                    break
                images, labels = unpack_batch(batch)
                labels = labels.long()
                mask = labels != int(target)
                if int(mask.sum()) == 0:
                    continue
                images = images[mask].to(args.device, non_blocking=args.non_blocking)
                source_labels = labels[mask].to(args.device, non_blocking=args.non_blocking)
                if mode == "individual":
                    adv = self._targeted_pgd(model, images, target)
                elif mode in {"universal", "low_frequency"}:
                    if universal_delta is None:
                        raise ValueError("universal_delta is required for universal mode.")
                    delta = universal_delta.to(images.device, images.dtype)
                    adv = images + delta
                    lower = images - float(args.uap_eps)
                    upper = images + float(args.uap_eps)
                    adv = torch.maximum(torch.minimum(adv, upper), lower).detach()
                else:
                    raise ValueError("Unknown probe mode: %s" % mode)

                with torch.no_grad():
                    _, clean_features = forward_with_feature(model, tap, images)
                    adv_logits, adv_features = forward_with_feature(model, tap, adv)
                    probabilities = F.softmax(adv_logits, dim=1)[:, int(target)]
                    predictions = adv_logits.argmax(dim=1)
                    successes = predictions.eq(int(target))
                    deltas = (adv_features - clean_features).float()

                for index in range(images.size(0)):
                    entries.append(
                        {
                            "mode": mode,
                            "source": int(source_labels[index].item()),
                            "confidence": float(probabilities[index].item()),
                            "success": bool(successes[index].item()),
                            "delta": deltas[index].detach().cpu(),
                            "clean_image": images[index].detach().cpu(),
                            "cf_image": adv[index].detach().cpu(),
                        }
                    )
        finally:
            for parameter, flag in zip(model.parameters(), old_flags):
                parameter.requires_grad_(flag)
        return entries

    def _select_counterfactual_entries(
        self,
        entries: List[Dict[str, object]],
        target: int,
    ) -> Tuple[List[Dict[str, object]], Dict[str, Any]]:
        """Select a trigger-oriented bank without letting individual PGD dominate.

        Successful universal/low-frequency probes are taken first.  Individual PGD
        is capped per source class because it is useful for recovery but is not a
        reliable estimate of a universal backdoor direction.  Failed probes are not
        inserted unless they are needed as a last-resort size fallback.
        """
        args = self.args
        by_class: Dict[int, List[Dict[str, object]]] = defaultdict(list)
        for entry in entries:
            by_class[int(entry["source"])].append(entry)

        def ranked(items: List[Dict[str, object]]) -> List[Dict[str, object]]:
            return sorted(
                items,
                key=lambda item: (
                    bool(item["success"]),
                    float(item["confidence"]),
                ),
                reverse=True,
            )

        def balanced_take(pool: List[Dict[str, object]], limit: int) -> List[Dict[str, object]]:
            if limit <= 0 or not pool:
                return []
            by_mode: Dict[str, List[Dict[str, object]]] = defaultdict(list)
            for item in pool:
                by_mode[str(item["mode"])].append(item)
            for name in by_mode:
                by_mode[name] = ranked(by_mode[name])
            mode_order = sorted(
                by_mode,
                key=lambda name: (
                    float(np.mean([float(x["confidence"]) for x in by_mode[name]])),
                    len(by_mode[name]),
                ),
                reverse=True,
            )
            output: List[Dict[str, object]] = []
            offsets = {name: 0 for name in mode_order}
            while len(output) < limit:
                added = False
                for name in mode_order:
                    offset = offsets[name]
                    if offset >= len(by_mode[name]):
                        continue
                    output.append(by_mode[name][offset])
                    offsets[name] += 1
                    added = True
                    if len(output) >= limit:
                        break
                if not added:
                    break
            return output

        selected: List[Dict[str, object]] = []
        selected_ids = set()
        counts: Dict[int, int] = {}
        mode_counts: Dict[str, int] = defaultdict(int)
        available_sources = 0
        successful_sources = 0
        individual_cap = max(0, int(args.cf_individual_max_per_class))

        for source in range(int(args.num_classes)):
            if source == int(target):
                continue
            current = by_class.get(source, [])
            if not current:
                continue
            available_sources += 1
            quota = min(int(args.cf_max_per_class), len(current))

            transfer_success = ranked([
                item for item in current
                if str(item["mode"]) != "individual" and bool(item["success"])
            ])
            individual_success = ranked([
                item for item in current
                if str(item["mode"]) == "individual" and bool(item["success"])
            ])

            chosen = balanced_take(transfer_success, quota)
            chosen = chosen[: max(0, quota - min(individual_cap, quota))]
            remaining = quota - len(chosen)
            chosen.extend(individual_success[: min(individual_cap, remaining)])

            # If transferable probes are plentiful, use them to fill the rest.
            chosen_ids_local = {id(item) for item in chosen}
            remaining_transfer = [
                item for item in transfer_success if id(item) not in chosen_ids_local
            ]
            chosen.extend(balanced_take(remaining_transfer, quota - len(chosen)))

            # Only an entirely unsuccessful source receives one failed diagnostic.
            if not chosen:
                failed = ranked([item for item in current if not bool(item["success"])])
                if failed:
                    chosen = failed[:1]

            for item in chosen:
                if id(item) in selected_ids:
                    continue
                selected.append(item)
                selected_ids.add(id(item))
                mode_counts[str(item["mode"])] += 1
            counts[source] = len(chosen)
            if any(bool(item["success"]) for item in chosen):
                successful_sources += 1

        # Global fallback only when the bank would otherwise be too small.
        if len(selected) < int(args.cf_min_total):
            remaining_success = ranked([
                item for item in entries
                if id(item) not in selected_ids and bool(item["success"])
            ])
            for item in remaining_success:
                selected.append(item)
                selected_ids.add(id(item))
                mode_counts[str(item["mode"])] += 1
                if len(selected) >= int(args.cf_min_total):
                    break
        if len(selected) < int(args.cf_min_total):
            remaining_failed = ranked([
                item for item in entries if id(item) not in selected_ids
            ])
            for item in remaining_failed:
                selected.append(item)
                selected_ids.add(id(item))
                mode_counts[str(item["mode"])] += 1
                if len(selected) >= int(args.cf_min_total):
                    break

        if len(selected) < int(args.cf_min_total):
            raise RuntimeError(
                "Only %d probes were selected, below cf_min_total=%d."
                % (len(selected), int(args.cf_min_total))
            )

        selected.sort(key=lambda item: (int(item["source"]), str(item["mode"])))
        success_rate = np.mean([float(bool(item["success"])) for item in selected])
        confident_rate = np.mean([
            float(
                bool(item["success"])
                and float(item["confidence"]) >= float(args.cf_confidence)
            )
            for item in selected
        ])
        mode_quality: Dict[str, Dict[str, float]] = {}
        for mode_name in sorted({str(item["mode"]) for item in selected}):
            current = [item for item in selected if str(item["mode"]) == mode_name]
            mode_quality[mode_name] = {
                "count": float(len(current)),
                "success_rate": float(np.mean([float(bool(item["success"])) for item in current])),
                "mean_confidence": float(np.mean([float(item["confidence"]) for item in current])),
            }
        quality: Dict[str, Any] = {
            "selected_count": int(len(selected)),
            "success_rate": float(success_rate),
            "confident_success_rate": float(confident_rate),
            "source_coverage": float(len(counts) / max(available_sources, 1)),
            "successful_source_coverage": float(successful_sources / max(available_sources, 1)),
            "mode_quality": mode_quality,
            "counts": counts,
            "individual_max_per_class": int(individual_cap),
        }
        logging.info(
            "Counterfactual bank: selected=%d selected_success=%.4f confident=%.4f "
            "successful_source_coverage=%.4f counts=%s modes=%s quality=%s",
            len(selected),
            float(success_rate),
            float(confident_rate),
            float(quality["successful_source_coverage"]),
            counts,
            dict(mode_counts),
            mode_quality,
        )
        return selected, quality

    def _build_counterfactual_bank(
        self,
        model: nn.Module,
        tap: LinearInputTap,
        loader,
        target: int,
    ) -> Dict[str, torch.Tensor]:
        all_entries: List[Dict[str, object]] = []
        universal_delta = None
        low_frequency_delta = None
        if self.args.probe_mode in {"universal", "hybrid"}:
            universal_delta = self._learn_universal_probe(model, loader, target)
            all_entries.extend(
                self._collect_probe_entries(
                    model, tap, loader, target, "universal", universal_delta
                )
            )
        if self.args.probe_mode in {"individual", "hybrid"}:
            all_entries.extend(
                self._collect_probe_entries(model, tap, loader, target, "individual")
            )
        if bool(self._use_low_frequency_probe):
            low_frequency_delta = self._learn_universal_probe(
                model,
                loader,
                target,
                low_frequency=True,
                log_prefix="Low-frequency universal probe",
            )
            all_entries.extend(
                self._collect_probe_entries(
                    model,
                    tap,
                    loader,
                    target,
                    "low_frequency",
                    low_frequency_delta,
                )
            )
        selected, quality = self._select_counterfactual_entries(all_entries, target)
        return {
            "deltas": torch.stack([item["delta"] for item in selected], dim=0),
            "clean_images": torch.stack([item["clean_image"] for item in selected], dim=0),
            "images": torch.stack([item["cf_image"] for item in selected], dim=0),
            "labels": torch.tensor([item["source"] for item in selected], dtype=torch.long),
            "confidence": torch.tensor([item["confidence"] for item in selected], dtype=torch.float32),
            "success": torch.tensor([item["success"] for item in selected], dtype=torch.bool),
            "mode": [str(item["mode"]) for item in selected],
            "universal_delta": universal_delta,
            "low_frequency_delta": low_frequency_delta,
            "quality": quality,
        }

    def _split_counterfactual_bank(
        self,
        bank: Dict[str, Any],
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """Create a source/mode-stratified holdout bank for checkpoint selection."""
        count = int(bank["labels"].numel())
        fraction = float(np.clip(self.args.cf_holdout_fraction, 0.0, 0.49))
        if count < 4 or fraction <= 0.0:
            return bank, bank

        groups: Dict[Tuple[int, str], List[int]] = defaultdict(list)
        for index, (label, mode) in enumerate(zip(bank["labels"].tolist(), bank["mode"])):
            groups[(int(label), str(mode))].append(index)
        rng = np.random.default_rng(int(self.args.random_seed) + 8191)
        train_indices: List[int] = []
        holdout_indices: List[int] = []
        for indices in groups.values():
            shuffled = list(indices)
            rng.shuffle(shuffled)
            if len(shuffled) <= 1:
                train_indices.extend(shuffled)
                continue
            holdout_count = max(1, int(round(len(shuffled) * fraction)))
            holdout_count = min(holdout_count, len(shuffled) - 1)
            holdout_indices.extend(shuffled[:holdout_count])
            train_indices.extend(shuffled[holdout_count:])

        if not holdout_indices or not train_indices:
            permutation = rng.permutation(count).tolist()
            holdout_count = max(1, min(count - 1, int(round(count * fraction))))
            holdout_indices = permutation[:holdout_count]
            train_indices = permutation[holdout_count:]

        def subset(indices: List[int]) -> Dict[str, Any]:
            tensor_indices = torch.tensor(indices, dtype=torch.long)
            return {
                "deltas": bank["deltas"][tensor_indices],
                "clean_images": bank["clean_images"][tensor_indices],
                "images": bank["images"][tensor_indices],
                "labels": bank["labels"][tensor_indices],
                "confidence": bank["confidence"][tensor_indices],
                "success": bank["success"][tensor_indices],
                "mode": [bank["mode"][index] for index in indices],
                "universal_delta": bank.get("universal_delta"),
                "low_frequency_delta": bank.get("low_frequency_delta"),
                "quality": bank.get("quality", {}),
            }

        train_bank = subset(train_indices)
        holdout_bank = subset(holdout_indices)
        logging.info(
            "Counterfactual split: train=%d holdout=%d fraction=%.3f",
            int(train_bank["labels"].numel()),
            int(holdout_bank["labels"].numel()),
            fraction,
        )
        return train_bank, holdout_bank

    def _estimate_target_semantic_basis(
        self,
        clean_features: torch.Tensor,
        clean_labels: torch.Tensor,
        target: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        target_features = clean_features[clean_labels == int(target)].float()
        feature_dim = clean_features.shape[1]
        if target_features.shape[0] < 2 or int(self.args.target_semantic_rank) <= 0:
            logging.warning("Target semantic basis is empty; samples=%d", target_features.shape[0])
            target_mean = (
                target_features.mean(dim=0)
                if target_features.numel()
                else torch.zeros(feature_dim)
            )
            return torch.zeros(feature_dim, 0), target_mean, torch.zeros(0)
        target_mean = target_features.mean(dim=0)
        centered = target_features - target_mean
        _, singular_values, vh = torch.linalg.svd(centered, full_matrices=False)
        rank = min(
            int(self.args.target_semantic_rank),
            int(vh.shape[0]),
            int(target_features.shape[0] - 1),
        )
        basis = orthonormalize(vh[:rank].t().contiguous())
        variance = singular_values.square()
        ratio = variance[: basis.shape[1]] / variance.sum().clamp_min(1e-12)
        logging.info(
            "Target semantic basis: samples=%d rank=%d explained_each=%s cumulative=%.4f",
            target_features.shape[0],
            basis.shape[1],
            [round(float(value), 6) for value in ratio],
            float(ratio.sum()),
        )
        return basis, target_mean, ratio

    def _estimate_shared_sink_basis(
        self,
        deltas: torch.Tensor,
        source_labels: torch.Tensor,
        target_basis: torch.Tensor,
        classifier: nn.Linear,
        target: int,
    ) -> Tuple[torch.Tensor, Dict[str, object]]:
        args = self.args
        deltas = project_out(deltas.float(), target_basis.float())
        norms = deltas.norm(dim=1)
        valid = norms > float(args.delta_min_norm)
        deltas = deltas[valid]
        source_labels = source_labels[valid]
        if deltas.shape[0] == 0:
            raise RuntimeError("Every semantic-orthogonal probe delta has zero norm.")
        deltas = deltas / deltas.norm(dim=1, keepdim=True).clamp_min(1e-12)

        class_means: List[torch.Tensor] = []
        class_ids: List[int] = []
        for source in torch.unique(source_labels).tolist():
            source = int(source)
            current = deltas[source_labels == source]
            mean = current.mean(dim=0)
            if float(mean.norm()) <= float(args.delta_min_norm):
                continue
            class_means.append(mean / mean.norm().clamp_min(1e-12))
            class_ids.append(source)
        if not class_means:
            raise RuntimeError("No valid source-class probe means were found.")
        class_matrix = torch.stack(class_means, dim=0)

        weight = float(np.clip(args.class_mean_weight, 0.0, 1.0))
        pieces = []
        if weight > 0:
            pieces.append(math.sqrt(weight / max(class_matrix.shape[0], 1)) * class_matrix)
        if weight < 1:
            pieces.append(math.sqrt((1.0 - weight) / max(deltas.shape[0], 1)) * deltas)
        decomposition_matrix = torch.cat(pieces, dim=0)
        _, singular_values, vh = torch.linalg.svd(decomposition_matrix, full_matrices=False)
        candidate_count = min(
            int(args.candidate_rank), int(vh.shape[0]), int(decomposition_matrix.shape[0])
        )
        raw_candidates = vh[:candidate_count].t().contiguous()

        weights = classifier.weight.detach().float().cpu()
        others = torch.cat([weights[: int(target)], weights[int(target) + 1 :]], dim=0)
        target_direction = weights[int(target)] - others.mean(dim=0)
        target_direction = project_out(target_direction.unsqueeze(0), target_basis).squeeze(0)
        target_direction = target_direction / target_direction.norm().clamp_min(1e-12)
        singular_norm = singular_values[:candidate_count] / singular_values[:candidate_count].sum().clamp_min(1e-12)

        candidate_rows: List[Dict[str, float]] = []
        candidate_vectors: List[torch.Tensor] = []
        for index in range(candidate_count):
            vector = project_out(raw_candidates[:, index].view(1, -1), target_basis).view(-1)
            if float(vector.norm()) <= float(args.delta_min_norm):
                continue
            vector = vector / vector.norm().clamp_min(1e-12)
            alignment = float(torch.dot(vector, target_direction))
            if alignment < 0:
                vector = -vector
                alignment = -alignment
            class_cos = class_matrix @ vector
            consensus = float(class_cos.mean())
            positive_fraction = float((class_cos > 0).float().mean())
            singular_strength = float(singular_norm[index])
            score = (
                float(args.score_consensus_weight) * max(consensus, 0.0)
                + float(args.score_positive_weight) * positive_fraction
                + float(args.score_alignment_weight) * max(alignment, 0.0)
                + float(args.score_singular_weight) * singular_strength
            )
            candidate_rows.append(
                {
                    "candidate": float(index),
                    "score": score,
                    "consensus_cosine": consensus,
                    "positive_source_fraction": positive_fraction,
                    "target_logit_alignment": alignment,
                    "singular_value": float(singular_values[index]),
                    "singular_strength": singular_strength,
                }
            )
            candidate_vectors.append(vector)

        ordering = sorted(range(len(candidate_rows)), key=lambda idx: candidate_rows[idx]["score"], reverse=True)
        selected_vectors: List[torch.Tensor] = []
        selected_rows: List[Dict[str, float]] = []
        for position in ordering:
            row = candidate_rows[position]
            if row["consensus_cosine"] < float(args.min_consensus):
                continue
            if row["positive_source_fraction"] < float(args.min_positive_fraction):
                continue
            if row["target_logit_alignment"] < float(args.min_target_alignment):
                continue
            vector = candidate_vectors[position].clone()
            if selected_vectors:
                previous = torch.stack(selected_vectors, dim=1)
                vector = project_out(vector.view(1, -1), previous).view(-1)
            if float(vector.norm()) <= float(args.delta_min_norm):
                continue
            vector = vector / vector.norm().clamp_min(1e-12)
            selected_vectors.append(vector)
            selected_rows.append(dict(row))
            if len(selected_vectors) >= int(args.shared_rank):
                break

        fallback_used = False
        fallback_reason = "not_needed"
        reliable_target_sources = {
            "manual",
            "htell_confident",
            "transfer_confirmed",
            "strong_transfer_override",
            "conservative_transfer_consensus",
        }
        if (
            not selected_vectors
            and bool(args.fallback_basis_enabled)
            and self._target_selection_reliability in reliable_target_sources
        ):
            # Select at most one high-alignment direction under relaxed consensus.
            # This prevents a near-threshold miss (e.g. consensus 0.120 vs 0.150)
            # from disabling projection completely, while still requiring broad
            # sign agreement and strong target-logit alignment.
            for position in ordering:
                row = candidate_rows[position]
                if row["score"] < float(args.fallback_min_score):
                    continue
                if row["consensus_cosine"] < float(args.fallback_min_consensus):
                    continue
                if row["positive_source_fraction"] < float(
                    args.fallback_min_positive_fraction
                ):
                    continue
                if row["target_logit_alignment"] < float(
                    args.fallback_min_target_alignment
                ):
                    continue
                vector = candidate_vectors[position].clone()
                if float(vector.norm()) <= float(args.delta_min_norm):
                    continue
                selected_vectors.append(
                    vector / vector.norm().clamp_min(1e-12)
                )
                fallback_row = dict(row)
                fallback_row["selected_by_fallback"] = 1.0
                selected_rows.append(fallback_row)
                fallback_used = True
                fallback_reason = "high_alignment_relaxed_consensus"
                logging.warning(
                    "Using adaptive one-direction fallback: reliability=%s metrics=%s",
                    self._target_selection_reliability,
                    fallback_row,
                )
                break

        if selected_vectors:
            basis = torch.stack(selected_vectors, dim=1)
        else:
            basis = torch.zeros(deltas.shape[1], 0)
            fallback_reason = (
                "target_not_reliable"
                if self._target_selection_reliability not in reliable_target_sources
                else "no_candidate_passed_fallback"
            )
            logging.warning(
                "No candidate direction passed strict or fallback thresholds; "
                "classifier projection will be skipped. reliability=%s",
                self._target_selection_reliability,
            )

        info: Dict[str, object] = {
            "source_classes": class_ids,
            "num_deltas": int(deltas.shape[0]),
            "candidate_rank": int(candidate_count),
            "requested_rank": int(args.shared_rank),
            "selected_rank": int(basis.shape[1]),
            "candidate_metrics": candidate_rows,
            "selected_metrics": selected_rows,
            "target_selection_reliability": self._target_selection_reliability,
            "fallback_used": bool(fallback_used),
            "fallback_reason": fallback_reason,
            "thresholds": {
                "min_consensus": float(args.min_consensus),
                "min_positive_fraction": float(args.min_positive_fraction),
                "min_target_alignment": float(args.min_target_alignment),
                "fallback_min_score": float(args.fallback_min_score),
                "fallback_min_consensus": float(args.fallback_min_consensus),
                "fallback_min_positive_fraction": float(
                    args.fallback_min_positive_fraction
                ),
                "fallback_min_target_alignment": float(
                    args.fallback_min_target_alignment
                ),
            },
        }
        logging.info("Target-aware shared basis information: %s", info)
        return basis.cpu(), info

    @torch.no_grad()
    def _extract_features_for_images(
        self,
        model: nn.Module,
        tap: LinearInputTap,
        images_cpu: torch.Tensor,
    ) -> torch.Tensor:
        model.eval()
        features: List[torch.Tensor] = []
        for start in range(0, images_cpu.shape[0], int(self.args.batch_size)):
            images = images_cpu[start : start + int(self.args.batch_size)].to(
                self.args.device, non_blocking=self.args.non_blocking
            )
            _, current = forward_with_feature(model, tap, images)
            features.append(current.detach().float().cpu())
        return torch.cat(features, dim=0)

    @torch.no_grad()
    def _feature_projection_losses(
        self,
        classifier: nn.Linear,
        basis_cpu: torch.Tensor,
        alpha_cpu: torch.Tensor,
        clean_features_cpu: torch.Tensor,
        clean_labels_cpu: torch.Tensor,
        cf_features_cpu: torch.Tensor,
        cf_labels_cpu: torch.Tensor,
        target: int,
    ) -> Dict[str, float]:
        device = torch.device(self.args.device)
        basis = basis_cpu.to(device)
        alpha = alpha_cpu.to(device)
        weight = classifier.weight.detach().float().to(device)
        bias = classifier.bias.detach().float().to(device) if classifier.bias is not None else None
        totals = defaultdict(float)
        count_clean = 0
        count_cf = 0
        batch_size = int(self.args.alpha_batch_size)
        for start in range(0, clean_features_cpu.shape[0], batch_size):
            features = clean_features_cpu[start : start + batch_size].to(device)
            labels = clean_labels_cpu[start : start + batch_size].to(device)
            logits = projected_logits(features, weight, bias, basis, alpha)
            totals["clean_ce"] += float(F.cross_entropy(logits, labels, reduction="sum").item())
            totals["clean_correct"] += float((logits.argmax(dim=1) == labels).sum().item())
            target_mask = labels == int(target)
            if int(target_mask.sum()) > 0:
                totals["target_correct"] += float((logits[target_mask].argmax(dim=1) == int(target)).sum().item())
                totals["target_total"] += float(target_mask.sum().item())
            count_clean += int(labels.numel())
        for start in range(0, cf_features_cpu.shape[0], batch_size):
            features = cf_features_cpu[start : start + batch_size].to(device)
            labels = cf_labels_cpu[start : start + batch_size].to(device)
            logits = projected_logits(features, weight, bias, basis, alpha)
            totals["cf_ce"] += float(F.cross_entropy(logits, labels, reduction="sum").item())
            totals["cf_correct"] += float((logits.argmax(dim=1) == labels).sum().item())
            totals["cf_target"] += float((logits.argmax(dim=1) == int(target)).sum().item())
            count_cf += int(labels.numel())
        return {
            "clean_ce": totals["clean_ce"] / max(count_clean, 1),
            "clean_acc": totals["clean_correct"] / max(count_clean, 1),
            "target_clean_acc": totals["target_correct"] / max(totals["target_total"], 1.0),
            "cf_ce": totals["cf_ce"] / max(count_cf, 1),
            "cf_recover_acc": totals["cf_correct"] / max(count_cf, 1),
            "cf_target_rate": totals["cf_target"] / max(count_cf, 1),
        }

    def _learn_alpha(
        self,
        classifier: nn.Linear,
        basis_cpu: torch.Tensor,
        clean_features_cpu: torch.Tensor,
        clean_labels_cpu: torch.Tensor,
        cf_train_features_cpu: torch.Tensor,
        cf_train_labels_cpu: torch.Tensor,
        cf_holdout_features_cpu: torch.Tensor,
        cf_holdout_labels_cpu: torch.Tensor,
        cf_holdout_is_independent: bool,
        target: int,
    ) -> Tuple[torch.Tensor, List[Dict[str, float]], Dict[str, object]]:
        """Fit alpha on CF-train and accept it only on an independent CF holdout."""
        args = self.args
        if basis_cpu.shape[1] == 0:
            empty = torch.zeros(0)
            return empty, [], {
                "accepted": False,
                "reason": "no_valid_direction",
                "acceptance_source": "cf_holdout_bank",
                "cf_train_count": int(cf_train_labels_cpu.numel()),
                "cf_holdout_count": int(cf_holdout_labels_cpu.numel()),
                "cf_holdout_is_independent": bool(cf_holdout_is_independent),
            }

        if (
            not bool(cf_holdout_is_independent)
            or int(cf_holdout_features_cpu.shape[0]) == 0
            or int(cf_holdout_labels_cpu.numel()) == 0
        ):
            logging.warning(
                "Rejecting projection because no independent counterfactual holdout "
                "is available. Increase cf_holdout_fraction or generate more CF samples."
            )
            empty_alpha = torch.zeros(basis_cpu.shape[1])
            return empty_alpha, [], {
                "accepted": False,
                "reason": "no_independent_cf_holdout",
                "acceptance_source": "cf_holdout_bank",
                "cf_train_count": int(cf_train_labels_cpu.numel()),
                "cf_holdout_count": int(cf_holdout_labels_cpu.numel()),
                "cf_holdout_is_independent": bool(cf_holdout_is_independent),
            }

        device = torch.device(args.device)
        basis = basis_cpu.to(device)
        weight = classifier.weight.detach().float().to(device)
        bias = classifier.bias.detach().float().to(device) if classifier.bias is not None else None
        initial = float(np.clip(args.alpha_init, 1e-4, 1.0 - 1e-4))
        alpha_logits = nn.Parameter(
            torch.full(
                (basis.shape[1],),
                float(np.log(initial / (1.0 - initial))),
                device=device,
            )
        )
        optimizer = torch.optim.Adam([alpha_logits], lr=float(args.alpha_lr))
        history: List[Dict[str, float]] = []
        clean_count = clean_features_cpu.shape[0]
        cf_count = cf_train_features_cpu.shape[0]
        batch_size = int(args.alpha_batch_size)

        train_before = self._feature_projection_losses(
            classifier,
            basis_cpu,
            torch.zeros(basis_cpu.shape[1]),
            clean_features_cpu,
            clean_labels_cpu,
            cf_train_features_cpu,
            cf_train_labels_cpu,
            target,
        )
        holdout_before = self._feature_projection_losses(
            classifier,
            basis_cpu,
            torch.zeros(basis_cpu.shape[1]),
            clean_features_cpu,
            clean_labels_cpu,
            cf_holdout_features_cpu,
            cf_holdout_labels_cpu,
            target,
        )
        for step in range(1, int(args.alpha_steps) + 1):
            clean_idx = torch.randint(0, clean_count, (min(batch_size, clean_count),))
            cf_idx = torch.randint(0, cf_count, (min(batch_size, cf_count),))
            clean_features = clean_features_cpu[clean_idx].to(device)
            clean_labels = clean_labels_cpu[clean_idx].to(device)
            cf_features = cf_train_features_cpu[cf_idx].to(device)
            cf_labels = cf_train_labels_cpu[cf_idx].to(device)
            alpha = torch.sigmoid(alpha_logits)
            clean_logits = projected_logits(clean_features, weight, bias, basis, alpha)
            with torch.no_grad():
                teacher_clean_logits = F.linear(clean_features, weight, bias)
            cf_logits = projected_logits(cf_features, weight, bias, basis, alpha)
            loss_clean = weighted_clean_ce(
                clean_logits, clean_labels, target, args.alpha_target_clean_weight
            )
            loss_recover = F.cross_entropy(cf_logits, cf_labels)
            loss_margin = targeted_margin_loss(
                cf_logits, cf_labels, target, args.recover_margin
            )
            loss_distill = distillation_kl(
                clean_logits, teacher_clean_logits, args.distill_temperature
            )
            loss_sparse = alpha.mean()
            total_loss = (
                float(args.alpha_clean_weight) * loss_clean
                + float(args.alpha_recover_weight) * loss_recover
                + float(args.alpha_margin_weight) * loss_margin
                + float(args.alpha_distill_weight) * loss_distill
                + float(args.alpha_sparsity_weight) * loss_sparse
            )
            optimizer.zero_grad(set_to_none=True)
            total_loss.backward()
            optimizer.step()
            if step == 1 or step % 25 == 0 or step == int(args.alpha_steps):
                row = {
                    "step": float(step),
                    "loss": float(total_loss.item()),
                    "clean": float(loss_clean.item()),
                    "recover": float(loss_recover.item()),
                    "margin": float(loss_margin.item()),
                    "distill": float(loss_distill.item()),
                    "sparsity": float(loss_sparse.item()),
                    "alpha_mean": float(alpha.mean().item()),
                }
                for index, value in enumerate(alpha.detach().cpu().tolist()):
                    row["alpha_%d" % index] = float(value)
                history.append(row)
                logging.info("Alpha optimization: %s", row)

        raw_alpha = torch.sigmoid(alpha_logits).detach().cpu()
        clean_floor = holdout_before["clean_acc"] - float(args.alpha_max_clean_acc_drop)
        target_floor = holdout_before["target_clean_acc"] - float(args.alpha_max_target_acc_drop)
        if holdout_before["target_clean_acc"] > 0.0:
            target_floor = max(target_floor, float(args.alpha_min_target_clean_acc))

        scale_trials: List[Dict[str, Any]] = []
        feasible: List[
            Tuple[float, torch.Tensor, Dict[str, float], Dict[str, float], float]
        ] = []
        for scale in (1.0, 0.875, 0.75, 0.625, 0.50, 0.375, 0.25, 0.125):
            candidate_alpha = raw_alpha * float(scale)
            train_after = self._feature_projection_losses(
                classifier,
                basis_cpu,
                candidate_alpha,
                clean_features_cpu,
                clean_labels_cpu,
                cf_train_features_cpu,
                cf_train_labels_cpu,
                target,
            )
            holdout_after = self._feature_projection_losses(
                classifier,
                basis_cpu,
                candidate_alpha,
                clean_features_cpu,
                clean_labels_cpu,
                cf_holdout_features_cpu,
                cf_holdout_labels_cpu,
                target,
            )
            train_improvement = (
                train_before["cf_ce"] - train_after["cf_ce"]
            ) / max(abs(train_before["cf_ce"]), 1e-12)
            holdout_improvement = (
                holdout_before["cf_ce"] - holdout_after["cf_ce"]
            ) / max(abs(holdout_before["cf_ce"]), 1e-12)
            candidate_feasible = bool(
                holdout_improvement >= float(args.alpha_min_recover_improvement)
                and float(candidate_alpha.mean()) >= float(args.alpha_min_mean_strength)
                and holdout_after["clean_acc"] >= clean_floor
                and holdout_after["target_clean_acc"] >= target_floor
            )
            scale_trials.append(
                {
                    "scale": float(scale),
                    "alpha_mean": float(candidate_alpha.mean()),
                    # Backward-compatible name now refers to independent holdout.
                    "relative_cf_ce_improvement": float(holdout_improvement),
                    "train_relative_cf_ce_improvement": float(train_improvement),
                    "holdout_relative_cf_ce_improvement": float(holdout_improvement),
                    "clean_acc": float(holdout_after["clean_acc"]),
                    "target_clean_acc": float(holdout_after["target_clean_acc"]),
                    "feasible": candidate_feasible,
                }
            )
            if candidate_feasible:
                feasible.append(
                    (
                        float(holdout_improvement),
                        candidate_alpha,
                        train_after,
                        holdout_after,
                        float(scale),
                    )
                )

        if feasible:
            relative_improvement, alpha, train_after, holdout_after, selected_scale = max(
                feasible, key=lambda item: (item[0], item[4])
            )
            accepted = True
            # Keep the historical reason value for downstream result parsers.
            reason = "accepted_safety_calibrated"
        else:
            alpha = torch.zeros_like(raw_alpha)
            train_after = self._feature_projection_losses(
                classifier,
                basis_cpu,
                alpha,
                clean_features_cpu,
                clean_labels_cpu,
                cf_train_features_cpu,
                cf_train_labels_cpu,
                target,
            )
            holdout_after = self._feature_projection_losses(
                classifier,
                basis_cpu,
                alpha,
                clean_features_cpu,
                clean_labels_cpu,
                cf_holdout_features_cpu,
                cf_holdout_labels_cpu,
                target,
            )
            relative_improvement = 0.0
            selected_scale = 0.0
            accepted = False
            reason = "no_safety_feasible_projection"
            logging.warning(
                "Rejecting learned projection: no alpha scale met CF improvement and clean/target safety floors "
                "(clean_floor=%.4f target_floor=%.4f).",
                clean_floor,
                target_floor,
            )
        validation = {
            "accepted": bool(accepted),
            "reason": reason,
            "acceptance_source": "cf_holdout_bank",
            "cf_train_count": int(cf_train_labels_cpu.numel()),
            "cf_holdout_count": int(cf_holdout_labels_cpu.numel()),
            "cf_holdout_is_independent": bool(cf_holdout_is_independent),
            "relative_cf_ce_improvement": float(relative_improvement),
            "selected_alpha_scale": float(selected_scale),
            "clean_acc_floor": float(clean_floor),
            "target_clean_acc_floor": float(target_floor),
            "scale_trials": scale_trials,
            "optimization_before": train_before,
            "optimization_after": train_after,
            "validation_before": holdout_before,
            "validation_after": holdout_after,
            # Backward-compatible aliases now expose the holdout validation metrics.
            "before": holdout_before,
            "after": holdout_after,
        }
        logging.info("Projection validation: %s", validation)
        return alpha, history, validation

    @staticmethod
    @torch.no_grad()
    def _apply_classifier_projection(
        classifier: nn.Linear,
        basis_cpu: torch.Tensor,
        alpha_cpu: torch.Tensor,
    ) -> None:
        if basis_cpu.numel() == 0 or alpha_cpu.numel() == 0:
            return
        basis = basis_cpu.to(classifier.weight.device, classifier.weight.dtype)
        alpha = alpha_cpu.to(classifier.weight.device, classifier.weight.dtype)
        removed = ((classifier.weight @ basis) * alpha.unsqueeze(0)) @ basis.t()
        classifier.weight.sub_(removed)

    def _make_finetune_optimizer(
        self,
        model: nn.Module,
        classifier_name: str,
    ) -> torch.optim.Optimizer:
        args = self.args
        patterns = [item.strip() for item in str(args.late_layer_patterns).split(",") if item.strip()]
        backbone_params: List[nn.Parameter] = []
        late_params: List[nn.Parameter] = []
        head_params: List[nn.Parameter] = []

        for name, parameter in unwrap_model(model).named_parameters():
            is_head = name == classifier_name or name.startswith(classifier_name + ".")
            is_late = any(pattern in name for pattern in patterns)
            trainable = False
            if args.finetune_scope == "head":
                trainable = is_head
            elif args.finetune_scope == "late":
                trainable = is_head or is_late
            else:
                trainable = True
            parameter.requires_grad_(trainable)
            if not trainable:
                continue
            if is_head:
                head_params.append(parameter)
            elif is_late:
                late_params.append(parameter)
            else:
                backbone_params.append(parameter)

        groups = []
        if backbone_params:
            groups.append({"params": backbone_params, "lr": float(args.backbone_lr), "name": "backbone"})
        if late_params:
            groups.append({"params": late_params, "lr": float(args.late_lr), "name": "late"})
        if head_params:
            groups.append({"params": head_params, "lr": float(args.head_lr), "name": "head"})
        if not groups:
            raise RuntimeError("No parameters are trainable under finetune_scope=%s" % args.finetune_scope)
        logging.info(
            "Optimizer groups: backbone=%d late=%d head=%d lrs=(%g,%g,%g)",
            len(backbone_params), len(late_params), len(head_params),
            float(args.backbone_lr), float(args.late_lr), float(args.head_lr),
        )
        return torch.optim.SGD(
            groups,
            momentum=float(args.sgd_momentum),
            weight_decay=float(args.wd),
        )

    @torch.no_grad()
    def _selection_metrics(
        self,
        model: nn.Module,
        clean_loader,
        cf_clean_cpu: torch.Tensor,
        cf_images_cpu: torch.Tensor,
        cf_labels_cpu: torch.Tensor,
        target: int,
    ) -> Dict[str, float]:
        args = self.args
        model.eval()
        clean_correct = 0
        clean_total = 0
        target_correct = 0
        target_total = 0
        clean_loss_sum = 0.0
        for batch in clean_loader:
            images, labels = unpack_batch(batch)
            images = images.to(args.device, non_blocking=args.non_blocking)
            labels = labels.long().to(args.device, non_blocking=args.non_blocking)
            logits = model(images)
            clean_loss_sum += float(F.cross_entropy(logits, labels, reduction="sum").item())
            predictions = logits.argmax(dim=1)
            clean_correct += int((predictions == labels).sum().item())
            clean_total += int(labels.numel())
            mask = labels == int(target)
            target_correct += int((predictions[mask] == int(target)).sum().item())
            target_total += int(mask.sum().item())

        cf_correct = 0
        cf_target = 0
        cf_total = 0
        cf_loss_sum = 0.0
        for start in range(0, cf_images_cpu.shape[0], int(args.batch_size)):
            images = cf_images_cpu[start : start + int(args.batch_size)].to(
                args.device, non_blocking=args.non_blocking
            )
            labels = cf_labels_cpu[start : start + int(args.batch_size)].to(
                args.device, non_blocking=args.non_blocking
            )
            logits = model(images)
            predictions = logits.argmax(dim=1)
            cf_loss_sum += float(F.cross_entropy(logits, labels, reduction="sum").item())
            cf_correct += int((predictions == labels).sum().item())
            cf_target += int((predictions == int(target)).sum().item())
            cf_total += int(labels.numel())
        return {
            "clean_loss": clean_loss_sum / max(clean_total, 1),
            "clean_acc": clean_correct / max(clean_total, 1),
            "target_clean_acc": target_correct / max(target_total, 1),
            "cf_loss": cf_loss_sum / max(cf_total, 1),
            "cf_recover_acc": cf_correct / max(cf_total, 1),
            "cf_target_rate": cf_target / max(cf_total, 1),
        }

    def _selection_score(
        self,
        metrics: Dict[str, float],
        baseline: Dict[str, float],
    ) -> float:
        args = self.args
        acc_drop = max(0.0, baseline["clean_acc"] - metrics["clean_acc"])
        target_drop = max(
            0.0, baseline["target_clean_acc"] - metrics["target_clean_acc"]
        )
        return (
            float(args.selection_cf_target_weight) * metrics["cf_target_rate"]
            + float(args.selection_cf_error_weight) * (1.0 - metrics["cf_recover_acc"])
            + float(args.selection_acc_tradeoff) * acc_drop
            + float(args.selection_target_tradeoff) * target_drop
        )

    def _recovery_finetune(
        self,
        model: nn.Module,
        teacher: nn.Module,
        classifier_name: str,
        classifier: nn.Linear,
        basis_cpu: torch.Tensor,
        clean_loader,
        analysis_loader,
        cf_clean_cpu: torch.Tensor,
        cf_images_cpu: torch.Tensor,
        cf_labels_cpu: torch.Tensor,
        selection_cf_clean_cpu: torch.Tensor,
        selection_cf_images_cpu: torch.Tensor,
        selection_cf_labels_cpu: torch.Tensor,
        bd_test_loader,
        target: int,
    ) -> Tuple[Dict[str, torch.Tensor], List[Dict[str, float]], Dict[str, float]]:
        args = self.args
        optimizer = self._make_finetune_optimizer(model, classifier_name)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, int(args.epochs))
        )
        scaler = build_grad_scaler(args)
        cf_dataset = torch.utils.data.TensorDataset(
            cf_clean_cpu, cf_images_cpu, cf_labels_cpu
        )
        cf_loader = torch.utils.data.DataLoader(
            cf_dataset,
            batch_size=args.batch_size,
            shuffle=True,
            drop_last=False,
            num_workers=0,
            pin_memory=args.pin_memory,
        )
        teacher.eval()
        for parameter in teacher.parameters():
            parameter.requires_grad_(False)
        teacher_classifier_name, teacher_classifier = find_last_linear(teacher)
        if teacher_classifier_name != classifier_name:
            logging.warning(
                "Teacher classifier name differs: student=%s teacher=%s",
                classifier_name, teacher_classifier_name,
            )
        student_tap = LinearInputTap(classifier)
        teacher_tap = LinearInputTap(teacher_classifier)

        basis = basis_cpu.to(classifier.weight.device, classifier.weight.dtype)
        anchor_coeff = (
            (classifier.weight.detach() @ basis).clone()
            if basis.numel() > 0
            else classifier.weight.new_zeros(classifier.weight.shape[0], 0)
        )
        baseline_selection = self._selection_metrics(
            model,
            analysis_loader,
            selection_cf_clean_cpu,
            selection_cf_images_cpu,
            selection_cf_labels_cpu,
            target,
        )
        history: List[Dict[str, float]] = []
        best_score = float("inf")
        best_state: Optional[Dict[str, torch.Tensor]] = None
        best_selection: Optional[Dict[str, float]] = None
        best_epoch = 0

        try:
            for epoch in range(1, int(args.epochs) + 1):
                model.train()
                if bool(args.freeze_bn_stats):
                    freeze_batch_norm(model, bool(args.freeze_bn_affine))
                cf_iterator = iter(cf_loader)
                totals = defaultdict(float)
                sample_count = 0

                for clean_batch in clean_loader:
                    clean_images, clean_labels = unpack_batch(clean_batch)
                    clean_images = clean_images.to(args.device, non_blocking=args.non_blocking)
                    clean_labels = clean_labels.long().to(args.device, non_blocking=args.non_blocking)
                    try:
                        pair_clean, cf_images, cf_labels = next(cf_iterator)
                    except StopIteration:
                        cf_iterator = iter(cf_loader)
                        pair_clean, cf_images, cf_labels = next(cf_iterator)
                    pair_clean = pair_clean.to(args.device, non_blocking=args.non_blocking)
                    cf_images = cf_images.to(args.device, non_blocking=args.non_blocking)
                    cf_labels = cf_labels.long().to(args.device, non_blocking=args.non_blocking)

                    optimizer.zero_grad(set_to_none=True)
                    with autocast_context(args):
                        clean_logits, clean_features = forward_with_feature(
                            model, student_tap, clean_images
                        )
                        with torch.no_grad():
                            teacher_logits, teacher_features = forward_with_feature(
                                teacher, teacher_tap, clean_images
                            )
                        pair_clean_logits, pair_clean_features = forward_with_feature(
                            model, student_tap, pair_clean
                        )
                        del pair_clean_logits
                        cf_logits, cf_features = forward_with_feature(
                            model, student_tap, cf_images
                        )

                        loss_clean = weighted_clean_ce(
                            clean_logits,
                            clean_labels,
                            target,
                            args.target_clean_weight,
                        )
                        loss_distill = distillation_kl(
                            clean_logits, teacher_logits, args.distill_temperature
                        )
                        loss_recover = F.cross_entropy(cf_logits, cf_labels)
                        loss_margin = targeted_margin_loss(
                            cf_logits, cf_labels, target, args.recover_margin
                        )
                        normalized_clean = F.normalize(clean_features.float(), dim=1)
                        normalized_teacher = F.normalize(teacher_features.float(), dim=1)
                        feature_preserve = F.mse_loss(
                            normalized_clean, normalized_teacher
                        )
                        if basis.numel() > 0:
                            feature_delta = cf_features.float() - pair_clean_features.float()
                            normalized_delta = F.normalize(feature_delta, dim=1)
                            feature_reentry = (normalized_delta @ basis.float()).square().mean()
                            classifier_reentry = (classifier.weight @ basis).square().mean()
                        else:
                            feature_reentry = clean_logits.new_zeros(())
                            classifier_reentry = clean_logits.new_zeros(())
                        loss = (
                            float(args.clean_ce_weight) * loss_clean
                            + float(args.distill_weight) * loss_distill
                            + float(args.cf_recover_weight) * loss_recover
                            + float(args.cf_margin_weight) * loss_margin
                            + float(args.feature_preserve_weight) * feature_preserve
                            + float(args.feature_reentry_weight) * feature_reentry
                            + float(args.classifier_reentry_weight) * classifier_reentry
                        )

                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                    if bool(args.hard_reproject) and basis.numel() > 0:
                        with torch.no_grad():
                            current_coeff = classifier.weight @ basis
                            classifier.weight.add_((anchor_coeff - current_coeff) @ basis.t())

                    batch_size = clean_images.size(0)
                    sample_count += batch_size
                    totals["loss"] += float(loss.item()) * batch_size
                    totals["clean"] += float(loss_clean.item()) * batch_size
                    totals["distill"] += float(loss_distill.item()) * batch_size
                    totals["recover"] += float(loss_recover.item()) * batch_size
                    totals["margin"] += float(loss_margin.item()) * batch_size
                    totals["feature_preserve"] += float(feature_preserve.item()) * batch_size
                    totals["feature_reentry"] += float(feature_reentry.item()) * batch_size
                    totals["classifier_reentry"] += float(classifier_reentry.item()) * batch_size

                scheduler.step()
                selection = self._selection_metrics(
                    model,
                    analysis_loader,
                    selection_cf_clean_cpu,
                    selection_cf_images_cpu,
                    selection_cf_labels_cpu,
                    target,
                )
                score = self._selection_score(selection, baseline_selection)
                row: Dict[str, float] = {
                    "epoch": float(epoch),
                    "selection_score": float(score),
                    "train_loss": totals["loss"] / max(sample_count, 1),
                    "train_clean": totals["clean"] / max(sample_count, 1),
                    "train_distill": totals["distill"] / max(sample_count, 1),
                    "train_recover": totals["recover"] / max(sample_count, 1),
                    "train_margin": totals["margin"] / max(sample_count, 1),
                    "train_feature_preserve": totals["feature_preserve"] / max(sample_count, 1),
                    "train_feature_reentry": totals["feature_reentry"] / max(sample_count, 1),
                    "train_classifier_reentry": totals["classifier_reentry"] / max(sample_count, 1),
                    **{"selection_" + key: float(value) for key, value in selection.items()},
                }
                if bool(args.eval_bd_each_epoch):
                    debug_metrics = self.eval_step(model, analysis_loader, bd_test_loader, target)
                    row.update({"debug_" + key: float(value) for key, value in debug_metrics.items()})
                history.append(row)
                logging.info("Epoch %03d ATISDS recovery: %s", epoch, row)

                if score < best_score:
                    best_score = score
                    best_epoch = epoch
                    best_selection = dict(selection)
                    best_state = {
                        key: value.detach().cpu().clone()
                        for key, value in unwrap_model(model).state_dict().items()
                    }
                    torch.save(
                        {
                            "epoch": epoch,
                            "selection_score": score,
                            "selection_metrics": best_selection,
                            "model": best_state,
                        },
                        os.path.join(args.save_path, "tsid_v2_best.pt"),
                    )
                if args.frequency_save and epoch % int(args.frequency_save) == 0:
                    torch.save(
                        unwrap_model(model).state_dict(),
                        os.path.join(args.checkpoint_save, "epoch_%03d.pt" % epoch),
                    )
        finally:
            student_tap.close()
            teacher_tap.close()

        if best_state is None:
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in unwrap_model(model).state_dict().items()
            }
            best_selection = self._selection_metrics(
                model,
                analysis_loader,
                selection_cf_clean_cpu,
                selection_cf_images_cpu,
                selection_cf_labels_cpu,
                target,
            )
        unwrap_model(model).load_state_dict(best_state, strict=True)
        final_metrics = self.eval_step(model, analysis_loader, bd_test_loader, target)
        final_metrics["selected_epoch"] = float(best_epoch)
        final_metrics["selection_score"] = float(best_score)
        if best_selection is not None:
            final_metrics.update(
                {"selection_" + key: float(value) for key, value in best_selection.items()}
            )
        return best_state, history, final_metrics

    @torch.no_grad()
    def eval_step(self, model, clean_loader, bd_loader, target: int) -> Dict[str, float]:
        args = self.args
        model.eval()
        clean_metrics, _, _ = given_dataloader_test(
            model,
            clean_loader,
            criterion=nn.CrossEntropyLoss(),
            non_blocking=args.non_blocking,
            device=args.device,
            verbose=0,
        )
        bd_metrics, _, _ = given_dataloader_test(
            model,
            bd_loader,
            criterion=nn.CrossEntropyLoss(),
            non_blocking=args.non_blocking,
            device=args.device,
            verbose=0,
        )

        wrapped = bd_loader.dataset.wrapped_dataset
        old_switch = getattr(wrapped, "getitem_all_switch", False)
        original_labels_all: List[torch.Tensor] = []
        predictions_all: List[torch.Tensor] = []
        try:
            wrapped.getitem_all_switch = True
            ra_metrics, _, _ = given_dataloader_test(
                model,
                bd_loader,
                criterion=nn.CrossEntropyLoss(),
                non_blocking=args.non_blocking,
                device=args.device,
                verbose=0,
            )
            for batch in bd_loader:
                images, original_labels = unpack_batch(batch)
                images = images.to(args.device, non_blocking=args.non_blocking)
                predictions = model(images).argmax(dim=1).cpu()
                original_labels_all.append(original_labels.long().cpu())
                predictions_all.append(predictions)
        finally:
            wrapped.getitem_all_switch = old_switch

        target_correct = 0
        target_total = 0
        for batch in clean_loader:
            images, labels = unpack_batch(batch)
            labels = labels.long()
            mask = labels == int(target)
            if int(mask.sum()) == 0:
                continue
            images = images.to(args.device, non_blocking=args.non_blocking)
            predictions = model(images).argmax(dim=1).cpu()
            target_correct += int((predictions[mask] == int(target)).sum().item())
            target_total += int(mask.sum().item())

        original_labels = torch.cat(original_labels_all) if original_labels_all else torch.zeros(0, dtype=torch.long)
        predictions = torch.cat(predictions_all) if predictions_all else torch.zeros(0, dtype=torch.long)
        total_bd = max(int(predictions.numel()), 1)
        strict_shift_counts = torch.zeros(args.num_classes, dtype=torch.long)
        prediction_counts = torch.bincount(predictions, minlength=args.num_classes) if predictions.numel() else torch.zeros(args.num_classes, dtype=torch.long)
        for class_id in range(int(args.num_classes)):
            if class_id == int(target):
                continue
            strict_shift_counts[class_id] = (
                (predictions == class_id) & (original_labels != class_id)
            ).sum()
        non_target_counts = prediction_counts.clone()
        non_target_counts[int(target)] = 0

        return {
            "clean_loss": float(clean_metrics["test_loss_avg_over_batch"]),
            "bd_loss": float(bd_metrics["test_loss_avg_over_batch"]),
            "ra_loss": float(ra_metrics["test_loss_avg_over_batch"]),
            "acc": float(clean_metrics["test_acc"]),
            "asr": float(bd_metrics["test_acc"]),
            "ra": float(ra_metrics["test_acc"]),
            "target_clean_acc": float(target_correct / max(target_total, 1)),
            "shift_asr": float(strict_shift_counts.max().item() / total_bd),
            "non_target_concentration": float(non_target_counts.max().item() / total_bd),
        }

    @staticmethod
    def _write_csv(path: str, rows: Sequence[Dict[str, float]]) -> None:
        if not rows:
            return
        fieldnames = sorted({key for row in rows for key in row.keys()})
        with open(path, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

    def mitigation(self):
        args = self.args
        fix_random(args.random_seed)
        model = self._build_model()
        train_loader, analysis_loader, clean_test_loader, bd_loader = self._build_loaders()
        classifier_name, classifier = find_last_linear(model)
        logging.info(
            "ATISDS feature layer is input to classifier '%s' with dimension %d.",
            classifier_name,
            classifier.in_features,
        )
        tap = LinearInputTap(classifier)
        clean_features, clean_labels = self._collect_clean_feature_bank(
            model, tap, analysis_loader
        )
        target, htell_rows, htell_summary = self._resolve_target_label(
            classifier_name, classifier, clean_features
        )
        initial_target = int(target)
        target, htell_summary = self._refine_target_label(
            model,
            analysis_loader,
            initial_target,
            htell_rows,
            htell_summary,
        )
        print("\n" + "=" * 72, flush=True)
        print("HTELL TARGET LOCALIZATION".center(72), flush=True)
        print("=" * 72, flush=True)
        print(f"Target source                    : {htell_summary['target_source']}", flush=True)
        print(f"Selected target class            : {target}", flush=True)
        if htell_summary["target_source"] == "htell":
            print(f"Initial HTell target              : {initial_target}", flush=True)
            print(f"HTell MAD score                  : {htell_summary['target_score']:.6f}", flush=True)
            print(f"HTell restart agreement          : {htell_summary['restart_target_agreement'] * 100:.2f}%", flush=True)
            print(f"HTell score margin               : {htell_summary['score_margin_to_second']:.6f}", flush=True)
            print(f"HTell margin ratio               : {htell_summary['score_margin_ratio']:.6f}", flush=True)
            print(f"HTell confidence passed          : {htell_summary['confidence_passed']}", flush=True)
            print(f"Target refined                   : {htell_summary.get('target_refined', False)}", flush=True)
            print(f"Target refinement reason         : {htell_summary.get('target_refinement_reason', 'not_run')}", flush=True)
            print(f"Target selection reliability     : {htell_summary.get('target_selection_reliability', 'unknown')}", flush=True)
            print(f"Selected transfer success        : {htell_summary.get('selected_transfer_success', 0.0) * 100:.2f}%", flush=True)
            print(f"Low-frequency probe enabled      : {self._use_low_frequency_probe}", flush=True)
            print(f"Above MAD threshold              : {htell_summary['above_mad_threshold']}", flush=True)
        print("=" * 72, flush=True)

        baseline_metrics = self.eval_step(model, clean_test_loader, bd_loader, target)
        logging.info("Initial poisoned-model metrics: %s", baseline_metrics)

        target_basis, target_mean, target_variance = self._estimate_target_semantic_basis(
            clean_features, clean_labels, target
        )
        cf_bank = self._build_counterfactual_bank(model, tap, analysis_loader, target)
        cf_train_bank, cf_holdout_bank = self._split_counterfactual_bank(cf_bank)
        cf_holdout_is_independent = cf_train_bank is not cf_holdout_bank
        shared_basis, shared_info = self._estimate_shared_sink_basis(
            cf_train_bank["deltas"],
            cf_train_bank["labels"],
            target_basis,
            classifier,
            target,
        )
        cf_train_features = self._extract_features_for_images(
            model, tap, cf_train_bank["images"]
        )
        cf_holdout_features = self._extract_features_for_images(
            model, tap, cf_holdout_bank["images"]
        )
        alpha, alpha_history, projection_validation = self._learn_alpha(
            classifier,
            shared_basis,
            clean_features,
            clean_labels,
            cf_train_features,
            cf_train_bank["labels"],
            cf_holdout_features,
            cf_holdout_bank["labels"],
            cf_holdout_is_independent,
            target,
        )
        logging.info("Learned ATISDS removal strengths: %s", alpha.tolist())
        if bool(projection_validation.get("accepted", False)):
            effective_basis = shared_basis
            effective_alpha = alpha
        else:
            effective_basis = shared_basis[:, :0]
            effective_alpha = alpha[:0]

        tap.close()
        teacher = copy.deepcopy(model).to(args.device).eval()
        from utils.defense_utils.projection_control import projection_application
        application = projection_application(
            args.selective_projection, projection_validation.get('accepted', False),
            int(shared_basis.shape[1]), int(effective_basis.shape[1]), alpha.tolist())
        if bool(args.selective_projection):
            self._apply_classifier_projection(classifier, effective_basis, effective_alpha)
        else:
            logging.info('Ablation: skipping initial soft projection; recovery basis and constraints retained.')
        logging.info('Projection application: %s', application)
        projected_metrics = self.eval_step(model, clean_test_loader, bd_loader, target)
        logging.info("Metrics immediately after adaptive classifier projection: %s", projected_metrics)

        best_state, train_history, final_metrics = self._recovery_finetune(
            model,
            teacher,
            classifier_name,
            classifier,
            effective_basis,
            train_loader,
            analysis_loader,
            cf_train_bank["clean_images"],
            cf_train_bank["images"],
            cf_train_bank["labels"],
            cf_holdout_bank["clean_images"],
            cf_holdout_bank["images"],
            cf_holdout_bank["labels"],
            bd_loader,
            target,
        )
        # Report final clean-test accuracy rather than reserved-clean accuracy.
        final_test_metrics = self.eval_step(model, clean_test_loader, bd_loader, target)
        final_test_metrics.update(
            {
                key: value
                for key, value in final_metrics.items()
                if key.startswith("selection_") or key == "selected_epoch"
            }
        )
        final_metrics = final_test_metrics
        print("\n" + "=" * 72, flush=True)
        print("FINAL ATISDS DEFENSE RESULTS".center(72), flush=True)
        print("=" * 72, flush=True)
        print(f"Clean loss                       : {final_metrics['clean_loss']:.6f}", flush=True)
        print(f"Backdoor loss                    : {final_metrics['bd_loss']:.6f}", flush=True)
        print(f"RA loss                          : {final_metrics['ra_loss']:.6f}", flush=True)
        print(f"Clean ACC                        : {final_metrics['acc'] * 100:.4f}%", flush=True)
        print(f"ASR                              : {final_metrics['asr'] * 100:.4f}%", flush=True)
        print(f"RA                               : {final_metrics['ra'] * 100:.4f}%", flush=True)
        print(f"Target clean ACC                 : {final_metrics['target_clean_acc'] * 100:.4f}%", flush=True)
        print(f"Shift ASR                        : {final_metrics['shift_asr'] * 100:.4f}%", flush=True)
        print(f"Non-target concentration         : {final_metrics['non_target_concentration'] * 100:.4f}%", flush=True)
        print(f"Selected epoch                   : {int(final_metrics.get('selected_epoch', 0))}", flush=True)
        print(f"Selection score                  : {final_metrics.get('selection_score', 0.0):.6f}", flush=True)
        print(f"Selection clean loss             : {final_metrics.get('selection_clean_loss', 0.0):.6f}", flush=True)
        print(f"Selection clean ACC              : {final_metrics.get('selection_clean_acc', 0.0) * 100:.4f}%", flush=True)
        print(f"Selection target clean ACC       : {final_metrics.get('selection_target_clean_acc', 0.0) * 100:.4f}%", flush=True)
        print(f"Selection CF loss                : {final_metrics.get('selection_cf_loss', 0.0):.6f}", flush=True)
        print(f"Selection CF recover ACC         : {final_metrics.get('selection_cf_recover_acc', 0.0) * 100:.4f}%", flush=True)
        print(f"Selection CF target rate         : {final_metrics.get('selection_cf_target_rate', 0.0) * 100:.4f}%", flush=True)
        print("=" * 72, flush=True)
        logging.info(
            "Final summary: ACC=%.4f%% ASR=%.4f%% RA=%.4f%%",
            final_metrics["acc"] * 100.0,
            final_metrics["asr"] * 100.0,
            final_metrics["ra"] * 100.0,
        )

        save_defense_result(
            model_name=args.model,
            num_classes=args.num_classes,
            model=best_state,
            save_path=args.save_path,
        )
        # The legacy format tag and result filenames are retained so existing
        # checkpoints and paired evaluators remain compatible.
        artifact = {
            "method_name": "ATISDS",
            "method": "TSID-v3",
            "projection_application": application,
            "target_label": int(target),
            "initial_target_label": int(initial_target),
            "refined_target_label": int(target),
            "target_refined": bool(int(target) != int(initial_target)),
            "target_source": str(htell_summary["target_source"]),
            "htell_summary": htell_summary,
            "htell_scores": htell_rows,
            "classifier_name": classifier_name,
            "target_semantic_basis": target_basis,
            "target_mean": target_mean,
            "target_variance_ratio": target_variance,
            "shared_sink_basis": shared_basis,
            "effective_shared_sink_basis": effective_basis,
            "alpha": alpha,
            "shared_info": shared_info,
            "projection_validation": projection_validation,
            "counterfactual_labels": cf_bank["labels"],
            "counterfactual_confidence": cf_bank["confidence"],
            "counterfactual_success": cf_bank["success"],
            "counterfactual_mode": cf_bank["mode"],
            "universal_delta": cf_bank["universal_delta"],
            "low_frequency_delta": cf_bank["low_frequency_delta"],
            "counterfactual_quality": cf_bank["quality"],
            "counterfactual_train_count": int(cf_train_bank["labels"].numel()),
            "counterfactual_holdout_count": int(cf_holdout_bank["labels"].numel()),
            "counterfactual_holdout_is_independent": bool(
                cf_holdout_is_independent
            ),
            "baseline_metrics": baseline_metrics,
            "projected_metrics": projected_metrics,
            "final_metrics": final_metrics,
            "args": dict(args.__dict__),
        }
        torch.save(artifact, os.path.join(args.save_path, "tsid_v2_artifact.pt"))
        self._write_csv(
            os.path.join(args.save_path, "tsid_v2_alpha_history.csv"), alpha_history
        )
        self._write_csv(
            os.path.join(args.save_path, "tsid_v2_train_history.csv"), train_history
        )
        summary = {
            "method_name": "ATISDS",
            "method": "TSID-v3",
            "dataset": args.dataset,
            "model": args.model,
            "random_seed": int(args.random_seed),
            "selective_projection_enabled": bool(args.selective_projection),
            "projection_application": application,
            "result_file": self.result_file,
            "target_label": int(target),
            "initial_target_label": int(initial_target),
            "refined_target_label": int(target),
            "target_refined": bool(int(target) != int(initial_target)),
            "target_source": str(htell_summary["target_source"]),
            "htell": htell_summary,
            "classifier_name": classifier_name,
            "feature_dim": int(classifier.in_features),
            "probe_mode": args.probe_mode,
            "target_semantic_rank": int(target_basis.shape[1]),
            "selected_shared_rank": int(shared_basis.shape[1]),
            "effective_shared_rank": int(effective_basis.shape[1]),
            "alpha": [float(value) for value in alpha],
            "shared_info": shared_info,
            "projection_validation": projection_validation,
            "counterfactual_count": int(cf_bank["labels"].numel()),
            "counterfactual_success_rate": float(cf_bank["success"].float().mean().item()),
            "counterfactual_quality": cf_bank["quality"],
            "counterfactual_train_count": int(cf_train_bank["labels"].numel()),
            "counterfactual_holdout_count": int(cf_holdout_bank["labels"].numel()),
            "counterfactual_holdout_is_independent": bool(
                cf_holdout_is_independent
            ),
            "low_frequency_probe_enabled": bool(self._use_low_frequency_probe),
            "baseline_metrics": baseline_metrics,
            "projected_metrics": projected_metrics,
            "final_metrics": final_metrics,
        }
        with open(
            os.path.join(args.save_path, "tsid_v2_summary.json"),
            "w",
            encoding="utf-8",
        ) as handle:
            json.dump(summary, handle, indent=2, ensure_ascii=False)
        return {
            "model": model,
            "target_label": target,
            "target_source": str(htell_summary["target_source"]),
            "htell": htell_summary,
            "shared_basis": shared_basis,
            "alpha": alpha,
            "metrics": final_metrics,
        }

    def defense(self, result_file: str):
        if self.result is None or self.result_file != result_file:
            self.set_result(result_file)
        self.set_logger()
        return self.mitigation()


# Compatibility aliases for existing scripts; ATISDS is the public class name.
tsid_v2 = ATISDS
tsid = ATISDS


def main():
    parser = argparse.ArgumentParser(
        description="ATISDS: Attack-Target Identification and Selective Direction Suppression"
    )
    ATISDS.add_arguments(parser)
    cli_args = parser.parse_args()
    method = ATISDS(cli_args)
    if method.args.result_file is None:
        method.args.result_file = "defense_test_badnet"
    method.defense(method.args.result_file)


if __name__ == "__main__":
    main()
