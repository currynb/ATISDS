"""BackdoorBench adapter for Prototype Guided Backdoor Defense (PGBD).

This implementation ports the prototype/PAV sanitization branch from the
official ICCV 2025 PGBD repository into BackdoorBench's post-training defense
interface.  It deliberately uses only a reserved clean-training subset for
prototype construction, sanitization, and checkpoint selection.  ``bd_test``
is evaluated only before and after defense.

Upstream project: https://github.com/venkatadithya/PGBD
Paper: Prototype Guided Backdoor Defense via Activation Space Manipulation
License: MIT, Copyright (c) 2025 Venkat Adithya Amula.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import logging
import os
import random
import sys
import time
from collections import defaultdict
from pprint import pformat
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

sys.path = ["./"] + sys.path

from defense.base import defense
from utils.aggregate_block.dataset_and_transform_generate import (
    get_input_shape,
    get_num_classes,
    get_transform,
)
from utils.aggregate_block.fix_random import fix_random
from utils.aggregate_block.model_trainer_generate import generate_cls_model
from utils.bd_dataset_v2 import (
    dataset_wrapper_with_transform,
    get_labels,
    prepro_cls_DatasetBD_v2,
)
from utils.choose_index import choose_index
from utils.log_assist import get_git_info
from utils.save_load_attack import load_attack_result, save_defense_result


DEFAULTS: Dict[str, Any] = {
    "device": "cuda:0",
    "pin_memory": True,
    "non_blocking": True,
    "dataset_path": "./data",
    "dataset": "cifar10",
    "result_file": None,
    "batch_size": 16,
    "num_workers": 4,
    "model": "preactresnet18",
    "random_seed": 0,
    "checkpoint_save": None,
    "log": None,
    "exp_yaml_path": "none",
    # PGBD defaults are aligned with the official prototype branch.
    "ratio": 0.05,
    "index": None,
    "val_ratio": 0.20,
    "epochs": 35,
    "lr": 1.0e-4,
    "momentum": 0.9,
    "weight_decay": 1.0e-4,
    "lambda_pav": 10.0,
    "use_gt_loss": True,
    "use_pav_loss": True,
    "loss_type": "l1_cos",
    "knn_k": 3,
    "prototype_samples_per_class": 64,
    "activation_pool_size": 4,
    "bottleneck": "auto",
    "target_label": -1,
    "no_target": False,
    "update_pav": False,
    "update_gap": 5,
    # Official PGBD calls this coefficient delta: new = delta * current +
    # (1 - delta) * previous. Keep prototype_ema as a compatibility alias.
    "delta": 0.75,
    "prototype_ema": None,
    "weight_pav": False,
    "weight_proto": False,
    "max_grad_norm": 0.0,
    "frequency_save": 0,
}


def str2bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).lower() in {"true", "1", "yes", "y"}


def unpack_batch(batch: Any) -> Tuple[torch.Tensor, torch.Tensor]:
    if not isinstance(batch, (tuple, list)) or len(batch) < 2:
        raise ValueError("Expected a batch containing images and labels.")
    return batch[0], batch[1]


def unwrap_model(model: nn.Module) -> nn.Module:
    return model.module if isinstance(model, nn.DataParallel) else model


def normalize_state_dict_keys(state: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    return {
        (key[7:] if key.startswith("module.") else key): value
        for key, value in state.items()
    }


class ActivationTap:
    """Capture one bottleneck activation while preserving its autograd graph."""

    def __init__(self, module: nn.Module):
        self.value: Optional[torch.Tensor] = None
        self.handle = module.register_forward_hook(self._hook)

    def _hook(self, _module, _inputs, output):
        if isinstance(output, (tuple, list)):
            output = output[0]
        if not torch.is_tensor(output):
            raise TypeError("PGBD bottleneck output must be a tensor.")
        self.value = output

    def close(self) -> None:
        self.handle.remove()


def pooled_flatten(activation: torch.Tensor, pool_size: int) -> torch.Tensor:
    if activation.ndim == 4:
        size = min(int(pool_size), int(activation.shape[-2]), int(activation.shape[-1]))
        activation = F.adaptive_avg_pool2d(activation, (size, size))
    return activation.flatten(1)


@torch.no_grad()
def torch_kmeans(samples: torch.Tensor, k: int, steps: int = 25) -> torch.Tensor:
    """Small deterministic k-means used to avoid a scikit-learn dependency."""
    if samples.ndim != 2 or samples.shape[0] == 0:
        raise ValueError("Prototype samples must be a non-empty 2-D tensor.")
    k = max(1, min(int(k), int(samples.shape[0])))
    if k == 1:
        return samples.mean(dim=0, keepdim=True)
    # Farthest-point initialization is deterministic and stable for small banks.
    centers = [samples[0]]
    min_distance = (samples - centers[0]).square().mean(dim=1)
    for _ in range(1, k):
        index = int(min_distance.argmax().item())
        centers.append(samples[index])
        current = (samples - samples[index]).square().mean(dim=1)
        min_distance = torch.minimum(min_distance, current)
    centers_t = torch.stack(centers)
    for _ in range(int(steps)):
        distances = torch.cdist(samples, centers_t)
        assignments = distances.argmin(dim=1)
        updated = []
        for index in range(k):
            members = samples[assignments == index]
            updated.append(members.mean(dim=0) if len(members) else centers_t[index])
        next_centers = torch.stack(updated)
        if torch.allclose(next_centers, centers_t, atol=1e-5, rtol=1e-4):
            centers_t = next_centers
            break
        centers_t = next_centers
    return centers_t


class pgbd(defense):
    """BackdoorBench-compatible PGBD prototype/PAV model sanitization."""

    def __init__(self, args: argparse.Namespace):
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
        if str(args.exp_yaml_path).lower() != "none":
            args.yaml_name = os.path.splitext(os.path.basename(args.exp_yaml_path))[0]
            with open(args.exp_yaml_path, "r", encoding="utf-8") as handle:
                args.__dict__.update(yaml.safe_load(handle) or {})

        args.terminal_info = sys.argv
        args.num_classes = get_num_classes(args.dataset)
        args.input_height, args.input_width, args.input_channel = get_input_shape(args.dataset)
        args.img_size = (args.input_height, args.input_width, args.input_channel)
        if not 0.0 < float(args.ratio) <= 1.0:
            raise ValueError("ratio must be in (0, 1].")
        if not 0.0 < float(args.val_ratio) < 0.5:
            raise ValueError("val_ratio must be in (0, 0.5).")
        if int(args.knn_k) < 1:
            raise ValueError("knn_k must be positive.")
        if int(args.update_gap) < 1:
            raise ValueError("update_gap must be positive.")
        if not 0.0 <= float(args.delta) <= 1.0:
            raise ValueError("delta must be in [0, 1].")
        if str(args.loss_type).lower() not in {"l1_cos", "l2_cos", "cos"}:
            raise ValueError("loss_type must be l1_cos, l2_cos, or cos.")
        self.args = args
        self.result: Optional[Dict[str, Any]] = None
        self.result_file: Optional[str] = None
        if getattr(args, "result_file", None) is not None:
            self.set_result(args.result_file)

    @staticmethod
    def add_arguments(parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--device", type=str, default=None)
        parser.add_argument("-pm", "--pin_memory", type=str2bool, default=None)
        parser.add_argument("-nb", "--non_blocking", type=str2bool, default=None)
        parser.add_argument("--dataset_path", type=str, default=None)
        parser.add_argument("--dataset", type=str, default=None)
        parser.add_argument("--result_file", type=str, default=None)
        parser.add_argument("--batch_size", type=int, default=None)
        parser.add_argument("--num_workers", type=int, default=None)
        parser.add_argument("--model", type=str, default=None)
        parser.add_argument("--random_seed", type=int, default=None)
        parser.add_argument("--checkpoint_save", type=str, default=None)
        parser.add_argument("--log", type=str, default=None)
        parser.add_argument("--yaml_path", type=str, default="./config/defense/pgbd/config.yaml")
        parser.add_argument("--exp_yaml_path", type=str, default="none")
        parser.add_argument("--ratio", type=float, default=None)
        parser.add_argument("--index", type=str, default=None)
        parser.add_argument("--val_ratio", type=float, default=None)
        parser.add_argument("--epochs", type=int, default=None)
        parser.add_argument("--lr", type=float, default=None)
        parser.add_argument("--momentum", type=float, default=None)
        parser.add_argument("--weight_decay", type=float, default=None)
        parser.add_argument("--lambda_pav", "--wtpav", dest="lambda_pav", type=float, default=None)
        parser.add_argument("--use_gt_loss", type=str2bool, default=None)
        parser.add_argument("--use_pav_loss", type=str2bool, default=None)
        parser.add_argument("--loss_type", choices=["l1_cos", "l2_cos", "cos"], default=None)
        parser.add_argument("--knn_k", type=int, default=None)
        parser.add_argument("--prototype_samples_per_class", type=int, default=None)
        parser.add_argument("--activation_pool_size", type=int, default=None)
        parser.add_argument("--bottleneck", type=str, default=None)
        parser.add_argument("--target_label", type=int, default=None)
        parser.add_argument("--no_target", type=str2bool, default=None)
        parser.add_argument("--update_pav", type=str2bool, default=None)
        parser.add_argument("--update_gap", type=int, default=None)
        parser.add_argument("--delta", type=float, default=None)
        parser.add_argument("--prototype_ema", type=float, default=None)
        parser.add_argument("--weight_pav", type=str2bool, default=None)
        parser.add_argument("--weight_proto", type=str2bool, default=None)
        parser.add_argument("--max_grad_norm", type=float, default=None)
        parser.add_argument("--frequency_save", type=int, default=None)

    def set_result(self, result_file: str) -> None:
        self.result_file = result_file
        save_path = os.path.join("record", result_file, "defense", "pgbd", self.args.yaml_name, "")
        os.makedirs(save_path, exist_ok=True)
        self.args.save_path = save_path
        if self.args.checkpoint_save is None:
            self.args.checkpoint_save = os.path.join(save_path, "checkpoint", "")
        if self.args.log is None:
            self.args.log = os.path.join(save_path, "log", "")
        os.makedirs(self.args.checkpoint_save, exist_ok=True)
        os.makedirs(self.args.log, exist_ok=True)
        self.result = load_attack_result(os.path.join("record", result_file, "attack_result.pt"))

    def set_logger(self) -> None:
        formatter = logging.Formatter(
            fmt="%(asctime)s [%(levelname)-8s] [%(filename)s:%(lineno)d] %(message)s",
            datefmt="%Y-%m-%d:%H:%M:%S",
        )
        logger = logging.getLogger()
        logger.handlers.clear()
        file_handler = logging.FileHandler(
            os.path.join(self.args.log, time.strftime("%Y_%m_%d_%H_%M_%S") + ".log")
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
        if self.result is None:
            raise RuntimeError("Attack result has not been loaded.")
        model = generate_cls_model(self.args.model, self.args.num_classes)
        state = normalize_state_dict_keys(self.result["model"])
        try:
            model.load_state_dict(state, strict=True)
        except RuntimeError:
            missing, unexpected = model.load_state_dict(state, strict=False)
            logging.warning("Loaded with strict=False: missing=%s unexpected=%s", missing, unexpected)
        if "," in str(self.args.device):
            ids = [int(item) for item in str(self.args.device)[5:].split(",")]
            model = nn.DataParallel(model, device_ids=ids)
            self.args.device = "cuda:%d" % ids[0]
        return model.to(self.args.device)

    @staticmethod
    def _label_transform(wrapper):
        return wrapper.__dict__.get("wrap_label_transform", None)

    def _make_clean_wrapper(self, selected: Sequence[int], train: bool):
        base = self.result["clean_train"]
        dataset = prepro_cls_DatasetBD_v2(base.wrapped_dataset)
        dataset.subset(np.asarray(selected, dtype=np.int64))
        transform = get_transform(
            self.args.dataset, self.args.input_height, self.args.input_width, train=train
        )
        return dataset_wrapper_with_transform(dataset, transform, self._label_transform(base))

    def _make_eval_wrapper(self, key: str):
        base = self.result[key]
        transform = get_transform(
            self.args.dataset, self.args.input_height, self.args.input_width, train=False
        )
        return dataset_wrapper_with_transform(
            base.wrapped_dataset, transform, self._label_transform(base)
        )

    def _build_loaders(self):
        clean_source = self.result["clean_train"].wrapped_dataset
        total = len(clean_source)
        if isinstance(self.args.index, str) and self.args.index.strip().lower() in {"", "none", "null"}:
            self.args.index = None
        if self.args.index is None:
            # PGBD needs class-wise prototypes. A plain random 5% subset can omit
            # classes on CIFAR-100/Tiny-ImageNet, so allocate the same budget in a
            # deterministic stratified manner.
            labels = np.asarray(get_labels(clean_source), dtype=np.int64)
            budget = max(int(round(total * float(self.args.ratio))), int(self.args.num_classes) * 2)
            budget = min(budget, total)
            rng = np.random.default_rng(int(self.args.random_seed) + 911)
            per_class = budget // int(self.args.num_classes)
            remainder = budget % int(self.args.num_classes)
            chosen: List[int] = []
            for class_id in range(int(self.args.num_classes)):
                candidates = np.flatnonzero(labels == class_id)
                take = per_class + int(class_id < remainder)
                if len(candidates) < take:
                    raise RuntimeError(
                        "Class %d has only %d clean samples, but the PGBD split needs %d."
                        % (class_id, len(candidates), take)
                    )
                chosen.extend(rng.choice(candidates, size=take, replace=False).tolist())
            selected = np.asarray(chosen, dtype=np.int64)
        else:
            selected = np.asarray(choose_index(self.args, total), dtype=np.int64).reshape(-1)
        if selected.size < 2:
            raise RuntimeError("PGBD requires at least two reserved clean samples.")
        if len(np.unique(selected)) != len(selected) or selected.min() < 0 or selected.max() >= total:
            raise ValueError("The clean subset index contains duplicates or out-of-range entries.")

        # Split class by class. This guarantees that checkpoint selection does
        # not accidentally depend on only a few classes.
        if 'labels' not in locals():
            labels = np.asarray(get_labels(clean_source), dtype=np.int64)
        rng = np.random.default_rng(int(self.args.random_seed) + 1709)
        train_parts: List[np.ndarray] = []
        val_parts: List[np.ndarray] = []
        missing = []
        for class_id in range(int(self.args.num_classes)):
            class_selected = selected[labels[selected] == class_id]
            if class_selected.size < 2:
                missing.append((class_id, int(class_selected.size)))
                continue
            class_selected = class_selected[rng.permutation(len(class_selected))]
            class_val_count = max(1, int(round(len(class_selected) * float(self.args.val_ratio))))
            class_val_count = min(class_val_count, len(class_selected) - 1)
            val_parts.append(class_selected[:class_val_count])
            train_parts.append(class_selected[class_val_count:])
        if missing:
            raise RuntimeError(
                "Each class needs at least two reserved clean samples (train + holdout); "
                "insufficient classes: %s. Increase --ratio or fix --index." % missing
            )
        train_indices = np.concatenate(train_parts)
        val_indices = np.concatenate(val_parts)
        train_indices = train_indices[rng.permutation(len(train_indices))]
        val_indices = val_indices[rng.permutation(len(val_indices))]
        np.savetxt(os.path.join(self.args.log, "train_index.txt"), train_indices, fmt="%d")
        np.savetxt(os.path.join(self.args.log, "val_index.txt"), val_indices, fmt="%d")

        train_set = self._make_clean_wrapper(train_indices, train=True)
        proto_set = self._make_clean_wrapper(train_indices, train=False)
        val_set = self._make_clean_wrapper(val_indices, train=False)
        loader_args = dict(
            batch_size=int(self.args.batch_size),
            num_workers=int(self.args.num_workers),
            drop_last=False,
            pin_memory=bool(self.args.pin_memory),
        )
        train_loader = torch.utils.data.DataLoader(train_set, shuffle=True, **loader_args)
        proto_loader = torch.utils.data.DataLoader(proto_set, shuffle=False, **loader_args)
        val_loader = torch.utils.data.DataLoader(val_set, shuffle=False, **loader_args)
        clean_loader = torch.utils.data.DataLoader(
            self._make_eval_wrapper("clean_test"), shuffle=False, **loader_args
        )
        bd_loader = torch.utils.data.DataLoader(
            self._make_eval_wrapper("bd_test"), shuffle=False, **loader_args
        )
        logging.info(
            "Reserved clean split: train=%d val=%d total=%d (%.3f%% of clean train)",
            len(train_indices), len(val_indices), len(selected), 100.0 * len(selected) / total,
        )
        return train_loader, proto_loader, val_loader, clean_loader, bd_loader

    def _resolve_target(self) -> int:
        target = int(self.args.target_label)
        if bool(self.args.no_target):
            return -1
        if target >= 0:
            if target >= int(self.args.num_classes):
                raise ValueError("target_label is outside the class range.")
            return target
        # BackdoorBench attacks in this project save their CLI/config metadata here.
        info_path = os.path.join("record", str(self.result_file), "info.pickle")
        if os.path.isfile(info_path):
            try:
                # info.pickle is produced locally by this project's attack
                # pipeline. Avoid the newer weights_only keyword so the adapter
                # remains compatible with the project's older PyTorch versions.
                info = torch.load(info_path, map_location="cpu")
                if isinstance(info, dict) and "attack_target" in info:
                    target = int(info["attack_target"])
                    logging.info("Resolved PGBD target label %d from attack metadata.", target)
                    return target
            except Exception as exc:
                logging.warning("Could not read attack target metadata: %s", exc)
        raise ValueError(
            "PGBD target is unknown. Pass --target_label, or use --no_target true."
        )

    def _select_bottleneck(self, model: nn.Module) -> Tuple[str, nn.Module]:
        modules = dict(unwrap_model(model).named_modules())
        requested = str(self.args.bottleneck)
        if requested.lower() != "auto":
            if requested not in modules:
                raise KeyError("Unknown bottleneck %r. Inspect model.named_modules()." % requested)
            return requested, modules[requested]
        preferred = {
            "preactresnet18": "layer4.1.conv2",
            "resnet18": "layer4.1.conv2",
            "resnet34": "layer4.2.conv2",
        }.get(str(self.args.model).lower())
        if preferred in modules:
            return preferred, modules[preferred]
        convolutions = [(name, module) for name, module in modules.items() if isinstance(module, nn.Conv2d)]
        if not convolutions:
            raise RuntimeError("PGBD requires a convolutional bottleneck.")
        name, module = convolutions[-1]
        logging.warning("Auto-selected final convolution %s as the PGBD bottleneck.", name)
        return name, module

    @torch.no_grad()
    def _estimate_prototypes(
        self, model: nn.Module, tap: ActivationTap, loader
    ) -> torch.Tensor:
        model.eval()
        banks: Dict[int, List[torch.Tensor]] = defaultdict(list)
        counts = defaultdict(int)
        limit = int(self.args.prototype_samples_per_class)
        for batch in loader:
            images, labels = unpack_batch(batch)
            images = images.to(self.args.device, non_blocking=self.args.non_blocking)
            model(images)
            features = pooled_flatten(tap.value, int(self.args.activation_pool_size)).cpu()
            for feature, label in zip(features, labels.long().cpu()):
                class_id = int(label.item())
                if counts[class_id] < limit:
                    banks[class_id].append(feature)
                    counts[class_id] += 1
            if len(counts) == int(self.args.num_classes) and all(
                counts[index] >= limit for index in range(int(self.args.num_classes))
            ):
                break
        missing = [index for index in range(int(self.args.num_classes)) if not banks[index]]
        if missing:
            raise RuntimeError(
                "Reserved clean subset has no prototype samples for classes: %s. "
                "Increase --ratio or provide a class-balanced --index." % missing
            )
        class_centers = []
        for class_id in range(int(self.args.num_classes)):
            samples = torch.stack(banks[class_id]).float()
            class_centers.append(torch_kmeans(samples, int(self.args.knn_k)))
        max_k = max(center.shape[0] for center in class_centers)
        padded = []
        for center in class_centers:
            if center.shape[0] < max_k:
                center = torch.cat([center, center[-1:].repeat(max_k - center.shape[0], 1)])
            padded.append(center)
        prototypes = torch.stack(padded)
        logging.info("Estimated PGBD prototypes with shape %s", tuple(prototypes.shape))
        return prototypes

    def _build_pavs(self, prototypes: torch.Tensor, target: int) -> torch.Tensor:
        means = prototypes.mean(dim=1)
        if target < 0:
            raise ValueError("A concrete target is required while constructing PAVs.")
        pavs = means - means[int(target)].unsqueeze(0)
        pavs[int(target)].zero_()
        return F.normalize(pavs, dim=1, eps=1e-8)

    def _update_prototypes_and_pavs(
        self,
        previous_prototypes: torch.Tensor,
        current_prototypes: torch.Tensor,
        previous_pavs: Optional[torch.Tensor],
        target: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Apply the official optional weighted prototype/PAV update rules."""
        delta = float(self.args.delta)
        if self.args.prototype_ema is not None:
            delta = float(self.args.prototype_ema)
        if bool(self.args.weight_proto):
            prototypes = delta * current_prototypes + (1.0 - delta) * previous_prototypes
        else:
            prototypes = current_prototypes
        current_pavs = self._build_pavs(prototypes, target)
        if bool(self.args.weight_pav) and previous_pavs is not None:
            pavs = delta * current_pavs + (1.0 - delta) * previous_pavs.cpu()
            pavs = F.normalize(pavs, dim=1, eps=1e-8)
        else:
            pavs = current_pavs
        return prototypes, pavs

    def _prototype_distance_loss(
        self, features: torch.Tensor, labels: torch.Tensor, prototypes: torch.Tensor
    ) -> torch.Tensor:
        selected = prototypes[labels]
        distances = (features.unsqueeze(1) - selected).square().mean(dim=2)
        # The official prototype branch sums MSE to all K class centers.
        return distances.sum()

    def _pav_loss(
        self,
        activation: torch.Tensor,
        labels: torch.Tensor,
        prototypes: torch.Tensor,
        pavs: torch.Tensor,
        target: int,
    ) -> torch.Tensor:
        features = pooled_flatten(activation, int(self.args.activation_pool_size))
        proto_loss = self._prototype_distance_loss(features, labels, prototypes)
        gradients = torch.autograd.grad(
            proto_loss, activation, retain_graph=True, create_graph=True
        )[0]
        gradient_vectors = pooled_flatten(gradients, int(self.args.activation_pool_size))
        directions = pavs[labels]
        cosine = F.cosine_similarity(gradient_vectors, directions, dim=1, eps=1e-8)
        valid = torch.ones_like(cosine, dtype=torch.bool)
        if target >= 0:
            valid = labels != int(target)
        cosine = cosine[valid]
        if cosine.numel() == 0:
            return activation.sum() * 0.0
        mode = str(self.args.loss_type).lower()
        if mode == "l1_cos":
            return cosine.abs().sum()
        if mode == "l2_cos":
            return cosine.square().sum()
        return -cosine.sum()

    @torch.no_grad()
    def _clean_validation(self, model: nn.Module, loader) -> Dict[str, float]:
        model.eval()
        total = correct = 0
        loss_sum = 0.0
        for batch in loader:
            images, labels = unpack_batch(batch)
            images = images.to(self.args.device, non_blocking=self.args.non_blocking)
            labels = labels.long().to(self.args.device, non_blocking=self.args.non_blocking)
            logits = model(images)
            loss_sum += float(F.cross_entropy(logits, labels, reduction="sum").item())
            correct += int((logits.argmax(dim=1) == labels).sum().item())
            total += int(labels.numel())
        return {"loss": loss_sum / max(total, 1), "acc": correct / max(total, 1)}

    @torch.no_grad()
    def _eval(self, model: nn.Module, clean_loader, bd_loader) -> Dict[str, float]:
        clean = self._clean_validation(model, clean_loader)
        model.eval()
        bd_correct = bd_total = 0
        for batch in bd_loader:
            images, labels = unpack_batch(batch)
            images = images.to(self.args.device, non_blocking=self.args.non_blocking)
            predictions = model(images).argmax(dim=1).cpu()
            labels = labels.long().cpu()
            bd_correct += int((predictions == labels).sum().item())
            bd_total += int(labels.numel())
        wrapped = bd_loader.dataset.wrapped_dataset
        old_switch = getattr(wrapped, "getitem_all_switch", False)
        ra_correct = ra_total = 0
        try:
            wrapped.getitem_all_switch = True
            for batch in bd_loader:
                images, original_labels = unpack_batch(batch)
                images = images.to(self.args.device, non_blocking=self.args.non_blocking)
                predictions = model(images).argmax(dim=1).cpu()
                original_labels = original_labels.long().cpu()
                ra_correct += int((predictions == original_labels).sum().item())
                ra_total += int(original_labels.numel())
        finally:
            wrapped.getitem_all_switch = old_switch
        return {
            "acc": float(clean["acc"]),
            "clean_loss": float(clean["loss"]),
            "asr": float(bd_correct / max(bd_total, 1)),
            "ra": float(ra_correct / max(ra_total, 1)),
        }

    @staticmethod
    def _write_csv(path: str, rows: Sequence[Dict[str, float]]) -> None:
        if not rows:
            return
        fields = sorted({key for row in rows for key in row})
        with open(path, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)

    def mitigation(self) -> Dict[str, Any]:
        args = self.args
        fix_random(int(args.random_seed))
        random.seed(int(args.random_seed))
        model = self._build_model()
        configured_target = self._resolve_target()
        # Official NT-PGBD cycles a concrete target through all classes.
        initial_target = (
            int(configured_target)
            if configured_target >= 0
            else int(args.random_seed) % int(args.num_classes)
        )
        train_loader, proto_loader, val_loader, clean_loader, bd_loader = self._build_loaders()
        bottleneck_name, bottleneck_module = self._select_bottleneck(model)
        tap = ActivationTap(bottleneck_module)
        logging.info("PGBD bottleneck: %s", bottleneck_name)

        baseline_metrics = self._eval(model, clean_loader, bd_loader)
        logging.info("PGBD baseline metrics: %s", baseline_metrics)
        prototypes = self._estimate_prototypes(model, tap, proto_loader)
        pavs = self._build_pavs(prototypes, initial_target).to(args.device)
        prototypes_device = prototypes.to(args.device)
        optimizer = torch.optim.SGD(
            model.parameters(),
            lr=float(args.lr),
            momentum=float(args.momentum),
            weight_decay=float(args.weight_decay),
        )
        history: List[Dict[str, float]] = []
        for epoch in range(1, int(args.epochs) + 1):
            active_target = (
                (initial_target + epoch - 1) % int(args.num_classes)
                if bool(args.no_target)
                else initial_target
            )
            if bool(args.no_target):
                pavs = self._build_pavs(prototypes, active_target).to(args.device)
            if bool(args.update_pav) and epoch > 1 and (epoch - 1) % int(args.update_gap) == 0:
                updated = self._estimate_prototypes(model, tap, proto_loader)
                prototypes, updated_pavs = self._update_prototypes_and_pavs(
                    prototypes, updated, pavs, active_target
                )
                prototypes_device = prototypes.to(args.device)
                pavs = updated_pavs.to(args.device)

            model.train()
            totals = defaultdict(float)
            sample_count = 0
            for batch in train_loader:
                images, labels = unpack_batch(batch)
                images = images.to(args.device, non_blocking=args.non_blocking)
                labels = labels.long().to(args.device, non_blocking=args.non_blocking)
                optimizer.zero_grad(set_to_none=True)
                logits = model(images)
                ce = F.cross_entropy(logits, labels)
                pav_loss = self._pav_loss(
                    tap.value, labels, prototypes_device, pavs, active_target
                ) if bool(args.use_pav_loss) else ce.new_zeros(())
                loss = (
                    (ce if bool(args.use_gt_loss) else ce.new_zeros(()))
                    + float(args.lambda_pav) * pav_loss
                )
                loss.backward()
                if float(args.max_grad_norm) > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), float(args.max_grad_norm))
                optimizer.step()
                batch_size = int(labels.numel())
                totals["loss"] += float(loss.item()) * batch_size
                totals["ce"] += float(ce.item()) * batch_size
                totals["pav"] += float(pav_loss.item()) * batch_size
                totals["correct"] += float((logits.argmax(dim=1) == labels).sum().item())
                sample_count += batch_size

            val = self._clean_validation(model, val_loader)
            row = {
                "epoch": float(epoch),
                "train_loss": totals["loss"] / max(sample_count, 1),
                "train_ce": totals["ce"] / max(sample_count, 1),
                "train_pav": totals["pav"] / max(sample_count, 1),
                "train_acc": totals["correct"] / max(sample_count, 1),
                "val_loss": float(val["loss"]),
                "val_acc": float(val["acc"]),
                "active_target": float(active_target),
            }
            history.append(row)
            logging.info("Epoch %03d PGBD: %s", epoch, row)
            if int(args.frequency_save) > 0 and epoch % int(args.frequency_save) == 0:
                torch.save(
                    unwrap_model(model).state_dict(),
                    os.path.join(args.checkpoint_save, "epoch_%03d.pt" % epoch),
                )

        tap.close()
        final_metrics = self._eval(model, clean_loader, bd_loader)
        selected_epoch = int(args.epochs)
        final_metrics["selected_epoch"] = float(selected_epoch)
        logging.info("PGBD final metrics: %s", final_metrics)
        save_defense_result(
            model_name=args.model,
            num_classes=args.num_classes,
            model=unwrap_model(model).cpu().state_dict(),
            save_path=args.save_path,
        )
        self._write_csv(os.path.join(args.save_path, "pgbd_history.csv"), history)
        artifact = {
            "method": "PGBD-BackdoorBench-prototype",
            "upstream": "PGBD ICCV 2025",
            "variant": "prototype_pav",
            "result_file": self.result_file,
            "target_label": int(configured_target),
            "no_target": bool(args.no_target),
            "bottleneck": bottleneck_name,
            "prototypes": prototypes,
            "pavs": pavs.detach().cpu(),
            "baseline_metrics": baseline_metrics,
            "final_metrics": final_metrics,
            "history": history,
            "args": dict(args.__dict__),
        }
        torch.save(artifact, os.path.join(args.save_path, "pgbd_artifact.pt"))
        summary = {
            key: value for key, value in artifact.items()
            if key not in {"prototypes", "pavs", "history", "args"}
        }
        summary["selected_epoch"] = selected_epoch
        summary["reserved_clean_train_count"] = len(train_loader.dataset)
        summary["reserved_clean_val_count"] = len(val_loader.dataset)
        summary["uses_bd_test_for_training"] = False
        summary["uses_bd_test_for_selection"] = False
        summary["uses_real_trigger"] = False
        with open(os.path.join(args.save_path, "pgbd_summary.json"), "w", encoding="utf-8") as handle:
            json.dump(summary, handle, indent=2, ensure_ascii=False)

        print("\n" + "=" * 68)
        print("PGBD BACKDOORBENCH RESULTS".center(68))
        print("=" * 68)
        print("Bottleneck                       : %s" % bottleneck_name)
        print("Selected epoch                   : %d (last epoch)" % selected_epoch)
        print("Baseline ACC / ASR / RA          : %.2f%% / %.2f%% / %.2f%%" % (
            100 * baseline_metrics["acc"], 100 * baseline_metrics["asr"], 100 * baseline_metrics["ra"]
        ))
        print("Final ACC / ASR / RA             : %.2f%% / %.2f%% / %.2f%%" % (
            100 * final_metrics["acc"], 100 * final_metrics["asr"], 100 * final_metrics["ra"]
        ))
        print("Results directory                : %s" % args.save_path)
        print("=" * 68)
        return {"model": model, "metrics": final_metrics, "summary": summary}

    def defense(self, result_file: str) -> Dict[str, Any]:
        if self.result is None or self.result_file != result_file:
            self.set_result(result_file)
        self.set_logger()
        return self.mitigation()


PGBD = pgbd


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="PGBD for BackdoorBench")
    pgbd.add_arguments(parser)
    cli_args = parser.parse_args()
    method = pgbd(cli_args)
    if method.args.result_file is None:
        method.args.result_file = "defense_test_badnet"
    method.defense(method.args.result_file)
