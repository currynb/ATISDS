#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
HTell for BackdoorBench.

This file adapts the original HTell head-random-probing implementation to the
BackdoorBench project layout used by defense/htell_tsid_robust_target.py.

Key integration changes:
1. Load record/<result_file>/attack_result.pt with load_attack_result.
2. Rebuild the model with generate_cls_model and load result["model"].
3. Locate the final nn.Linear classifier generically and capture its input with
   a forward pre-hook, so ResNet/VGG/MobileNet/PreActResNet do not need separate
   feature-extraction code paths.
4. Optionally estimate the latent distribution from clean BackdoorBench data,
   random image noise, or both.
5. Save detection/localization outputs under
   record/<result_file>/defense/htell/<yaml_name>/.

The detector does not modify the model and does not use bd_test for target
selection. Its default detection score is a dimensionless response ratio:
max(class mean probability ratio, class RMS probability ratio), relative to the
uniform baseline 1 / num_classes. Thus the default threshold 3.0 means three
times the uniform response, matching the intent of the original implementation
without mixing raw probability and unnormalized L2 units.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import os
import sys
import time
from pprint import pformat
from typing import Any, Dict, List, Optional, Sequence, Tuple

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
from utils.bd_dataset_v2 import dataset_wrapper_with_transform
from utils.log_assist import get_git_info
from utils.save_load_attack import load_attack_result


DEFAULTS: Dict[str, object] = {
    # BackdoorBench settings.
    "device": "cuda:0",
    "pin_memory": True,
    "non_blocking": True,
    "dataset_path": "./data",
    "dataset": "cifar10",
    "result_file": None,
    "batch_size": 128,
    "num_workers": 4,
    "model": "preactresnet18",
    "random_seed": 0,
    "checkpoint_load": None,
    "checkpoint_save": None,
    "log": None,
    # HTell settings.
    "htell_num_probes": 4096,
    "htell_probe_batch_size": 1024,
    "htell_restarts": 4,
    "htell_probe_mode": "mixed",  # gaussian | bootstrap | shuffled | mixed
    "htell_feature_source": "clean",  # clean | noise | mixed
    "htell_feature_samples": 2000,
    "htell_noise_batch_size": 128,
    "htell_probe_scale": 1.0,
    "htell_bootstrap_jitter": 0.25,
    "htell_std_floor_ratio": 0.05,
    "htell_nonnegative_ratio": 0.995,
    "htell_temperature": 1.0,
    "htell_threshold": 3.0,
    "htell_min_agreement": 0.50,
    "htell_topk": 5,
    "validate_clean": True,
}


def str2bool(value: Any) -> bool:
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
        return {str(key)[len("module.") :]: value for key, value in state.items()}
    return state


def unpack_batch(batch: Any) -> Tuple[torch.Tensor, torch.Tensor]:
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
        raise RuntimeError("HTell requires a final nn.Linear classification head.")
    return last_name, last_layer


class LinearInputTap:
    """Capture the input feature vector of a Linear classifier."""

    def __init__(self, layer: nn.Linear):
        self.value: Optional[torch.Tensor] = None
        self.handle = layer.register_forward_pre_hook(self._hook)

    def _hook(self, module: nn.Module, inputs: Tuple[torch.Tensor, ...]) -> None:
        del module
        if not inputs:
            raise RuntimeError("Classifier pre-hook received no inputs.")
        feature = inputs[0]
        if feature.dim() > 2:
            feature = feature.flatten(1)
        self.value = feature

    def close(self) -> None:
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


def one_sided_mad(values: Sequence[float]) -> np.ndarray:
    """Return positive robust z-scores for unusually high values."""

    array = np.asarray(values, dtype=np.float64)
    if array.size < 3:
        return np.zeros_like(array)
    median = float(np.median(array))
    mad = float(np.median(np.abs(array - median)))
    if mad < 1e-12:
        mad = max(float(np.std(array)), 1e-12)
    score = 0.67448975 * (array - median) / mad
    return np.maximum(score, 0.0)


class HTellProbeGenerator:
    """Generate latent probes from an estimated classifier-input distribution."""

    def __init__(self, args: argparse.Namespace):
        self.args = args

    def _make_block(
        self,
        clean_features: torch.Tensor,
        count: int,
        mode: str,
        generator: torch.Generator,
    ) -> torch.Tensor:
        count = max(1, int(count))
        mean = clean_features.mean(dim=0)
        std = clean_features.std(dim=0, unbiased=False)
        positive_std = std[std > 0]
        if positive_std.numel() > 0:
            global_scale = float(positive_std.median().item())
        else:
            global_scale = max(float(clean_features.std(unbiased=False).item()), 1e-6)
        std_floor = max(
            global_scale * float(self.args.htell_std_floor_ratio),
            1e-6,
        )
        std = std.clamp_min(std_floor)
        scale = float(self.args.htell_probe_scale)
        device = clean_features.device

        if mode == "gaussian":
            probes = mean.unsqueeze(0) + torch.randn(
                count,
                clean_features.shape[1],
                device=device,
                generator=generator,
            ) * std.unsqueeze(0) * scale
        elif mode == "bootstrap":
            indices = torch.randint(
                0,
                len(clean_features),
                (count,),
                device=device,
                generator=generator,
            )
            probes = clean_features[indices].clone()
            probes += torch.randn(
                probes.shape,
                device=device,
                generator=generator,
            ) * std.unsqueeze(0) * float(self.args.htell_bootstrap_jitter) * scale
        elif mode == "shuffled":
            sample_indices = torch.randint(
                0,
                len(clean_features),
                (count, clean_features.shape[1]),
                device=device,
                generator=generator,
            )
            dimensions = torch.arange(clean_features.shape[1], device=device)
            probes = clean_features[sample_indices, dimensions.unsqueeze(0)]
            probes = mean.unsqueeze(0) + (probes - mean.unsqueeze(0)) * scale
        else:
            raise ValueError("Unsupported HTell probe mode: %s" % mode)

        nonnegative_fraction = float((clean_features >= 0).float().mean().item())
        if nonnegative_fraction >= float(self.args.htell_nonnegative_ratio):
            probes = probes.clamp_min(0.0)
        return probes

    def generate(
        self,
        feature_bank: torch.Tensor,
        count: int,
        generator: torch.Generator,
    ) -> torch.Tensor:
        mode = str(self.args.htell_probe_mode).lower()
        if mode != "mixed":
            return self._make_block(feature_bank, count, mode, generator)

        modes = ("gaussian", "bootstrap", "shuffled")
        base = int(count) // len(modes)
        remainder = int(count) % len(modes)
        blocks = []
        for index, block_mode in enumerate(modes):
            block_count = base + (1 if index < remainder else 0)
            if block_count > 0:
                blocks.append(
                    self._make_block(
                        feature_bank,
                        block_count,
                        block_mode,
                        generator,
                    )
                )
        probes = torch.cat(blocks, dim=0)
        permutation = torch.randperm(
            len(probes),
            device=probes.device,
            generator=generator,
        )
        return probes[permutation]


class HTellHeadDetector:
    """Probe a classification head and compute class-wise response statistics."""

    def __init__(self, classifier: nn.Linear, args: argparse.Namespace):
        self.classifier = classifier
        self.args = args

    def compute_statistics(self, features: torch.Tensor) -> Dict[str, torch.Tensor]:
        num_classes = int(self.classifier.out_features)
        device = features.device
        probability_sum = torch.zeros(num_classes, dtype=torch.float64, device=device)
        probability_square_sum = torch.zeros_like(probability_sum)
        prediction_counts = torch.zeros_like(probability_sum)
        total = 0
        batch_size = max(1, int(self.args.htell_probe_batch_size))
        temperature = max(float(self.args.htell_temperature), 1e-6)

        with torch.inference_mode():
            for start in range(0, len(features), batch_size):
                batch = features[start : start + batch_size]
                logits = self.classifier(batch)
                probabilities = F.softmax(logits / temperature, dim=1)
                probability_sum += probabilities.double().sum(dim=0)
                probability_square_sum += probabilities.double().pow(2).sum(dim=0)
                prediction_counts += torch.bincount(
                    logits.argmax(dim=1),
                    minlength=num_classes,
                ).double()
                total += int(len(batch))

        if total <= 0:
            raise RuntimeError("HTell received zero feature vectors.")

        mean_probability = (probability_sum / total).float()
        rms_probability = torch.sqrt(probability_square_sum / total).float()
        l2_probability = torch.sqrt(probability_square_sum).float()
        prediction_ratio = (prediction_counts / total).float()
        return {
            "mean_probability": mean_probability,
            "rms_probability": rms_probability,
            "l2_probability": l2_probability,
            "prediction_ratio": prediction_ratio,
        }


class htell(defense):
    """BackdoorBench-compatible standalone HTell detector/localizer."""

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
        args.num_workers = int(args.num_workers)
        args.htell_probe_mode = str(args.htell_probe_mode).lower()
        args.htell_feature_source = str(args.htell_feature_source).lower()

        if args.htell_probe_mode not in {"gaussian", "bootstrap", "shuffled", "mixed"}:
            raise ValueError(
                "htell_probe_mode must be gaussian, bootstrap, shuffled, or mixed."
            )
        if args.htell_feature_source not in {"clean", "noise", "mixed"}:
            raise ValueError("htell_feature_source must be clean, noise, or mixed.")
        if float(args.htell_threshold) <= 0:
            raise ValueError("htell_threshold must be positive.")
        if args.dataset_path is not None:
            normalized = os.path.normpath(str(args.dataset_path))
            if os.path.basename(normalized) != args.dataset:
                args.dataset_path = os.path.join(normalized, args.dataset)

        self.args = args
        self.result: Optional[Dict[str, Any]] = None
        self.result_file: Optional[str] = None
        self.detection_results: Dict[str, Any] = {}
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
        parser.add_argument("--checkpoint_load", type=str, default=None)
        parser.add_argument("--checkpoint_save", type=str, default=None)
        parser.add_argument("--log", type=str, default=None)
        parser.add_argument(
            "--yaml_path",
            type=str,
            default="./config/defense/htell/config.yaml",
        )
        parser.add_argument("--exp_yaml_path", type=str, default="none")

        parser.add_argument("--htell_num_probes", type=int, default=None)
        parser.add_argument("--htell_probe_batch_size", type=int, default=None)
        parser.add_argument("--htell_restarts", type=int, default=None)
        parser.add_argument(
            "--htell_probe_mode",
            choices=["gaussian", "bootstrap", "shuffled", "mixed"],
            default=None,
        )
        parser.add_argument(
            "--htell_feature_source",
            choices=["clean", "noise", "mixed"],
            default=None,
            help="Source used to estimate the classifier-input feature distribution.",
        )
        parser.add_argument("--htell_feature_samples", type=int, default=None)
        parser.add_argument("--htell_noise_batch_size", type=int, default=None)
        parser.add_argument("--htell_probe_scale", type=float, default=None)
        parser.add_argument("--htell_bootstrap_jitter", type=float, default=None)
        parser.add_argument("--htell_std_floor_ratio", type=float, default=None)
        parser.add_argument("--htell_nonnegative_ratio", type=float, default=None)
        parser.add_argument("--htell_temperature", type=float, default=None)
        parser.add_argument(
            "--htell_threshold",
            type=float,
            default=None,
            help="Dimensionless response-ratio threshold; default is 3.0.",
        )
        parser.add_argument("--htell_min_agreement", type=float, default=None)
        parser.add_argument("--htell_topk", type=int, default=None)
        parser.add_argument("--validate_clean", type=str2bool, default=None)

    def set_result(self, result_file: str) -> None:
        self.result_file = result_file
        save_path = os.path.join(
            "record",
            result_file,
            "defense",
            "htell",
            self.args.yaml_name,
            "",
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
        if self.result is None:
            raise RuntimeError("Attack result has not been loaded.")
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

        device_text = str(self.args.device)
        if "," in device_text:
            compact = device_text.replace("cuda:", "")
            ids = [int(item.strip()) for item in compact.split(",") if item.strip()]
            if not ids:
                raise ValueError("Invalid multi-GPU device specification: %s" % device_text)
            model = nn.DataParallel(model, device_ids=ids)
            self.args.device = "cuda:%d" % ids[0]
        return model.to(self.args.device)

    @staticmethod
    def _label_transform_from_wrapper(wrapper: Any) -> Any:
        return wrapper.__dict__.get("wrap_label_transform", None)

    def _make_clean_loader(self, key: str) -> torch.utils.data.DataLoader:
        if self.result is None:
            raise RuntimeError("Attack result has not been loaded.")
        if key not in self.result:
            raise KeyError("attack_result.pt does not contain %r" % key)
        base_wrapper = self.result[key]
        transform = get_transform(
            self.args.dataset,
            self.args.input_height,
            self.args.input_width,
            train=False,
        )
        dataset = dataset_wrapper_with_transform(
            base_wrapper.wrapped_dataset,
            transform,
            self._label_transform_from_wrapper(base_wrapper),
        )
        return torch.utils.data.DataLoader(
            dataset,
            batch_size=self.args.batch_size,
            num_workers=self.args.num_workers,
            shuffle=False,
            drop_last=False,
            pin_memory=self.args.pin_memory,
        )

    @torch.no_grad()
    def _collect_clean_features(
        self,
        model: nn.Module,
        tap: LinearInputTap,
        loader: torch.utils.data.DataLoader,
        max_samples: int,
    ) -> torch.Tensor:
        model.eval()
        features: List[torch.Tensor] = []
        collected = 0
        for batch in loader:
            images, _ = unpack_batch(batch)
            images = images.to(
                self.args.device,
                non_blocking=self.args.non_blocking,
            )
            _, current = forward_with_feature(model, tap, images)
            remaining = max_samples - collected
            if remaining <= 0:
                break
            current = current[:remaining]
            features.append(current.detach().float().cpu())
            collected += int(len(current))
            if collected >= max_samples:
                break
        if not features:
            raise RuntimeError("No clean classifier-input features were collected.")
        return torch.cat(features, dim=0)

    @torch.no_grad()
    def _collect_noise_features(
        self,
        model: nn.Module,
        tap: LinearInputTap,
        max_samples: int,
    ) -> torch.Tensor:
        model.eval()
        features: List[torch.Tensor] = []
        collected = 0
        batch_size = max(1, int(self.args.htell_noise_batch_size))
        while collected < max_samples:
            current_batch = min(batch_size, max_samples - collected)
            images = torch.randn(
                current_batch,
                int(self.args.input_channel),
                int(self.args.input_height),
                int(self.args.input_width),
                device=self.args.device,
            )
            _, current = forward_with_feature(model, tap, images)
            features.append(current.detach().float().cpu())
            collected += current_batch
        if not features:
            raise RuntimeError("No random-noise features were collected.")
        return torch.cat(features, dim=0)

    def _build_feature_bank(
        self,
        model: nn.Module,
        tap: LinearInputTap,
    ) -> Tuple[torch.Tensor, Optional[torch.utils.data.DataLoader]]:
        source = str(self.args.htell_feature_source)
        max_samples = max(1, int(self.args.htell_feature_samples))
        clean_loader: Optional[torch.utils.data.DataLoader] = None

        if source == "clean":
            clean_loader = self._make_clean_loader("clean_train")
            bank = self._collect_clean_features(model, tap, clean_loader, max_samples)
        elif source == "noise":
            bank = self._collect_noise_features(model, tap, max_samples)
        else:
            clean_count = max(1, max_samples // 2)
            noise_count = max(1, max_samples - clean_count)
            clean_loader = self._make_clean_loader("clean_train")
            clean_bank = self._collect_clean_features(
                model,
                tap,
                clean_loader,
                clean_count,
            )
            noise_bank = self._collect_noise_features(model, tap, noise_count)
            bank = torch.cat([clean_bank, noise_bank], dim=0)

        if bank.ndim != 2:
            raise RuntimeError(
                "Expected a two-dimensional feature bank, got %s." % (tuple(bank.shape),)
            )
        if not torch.isfinite(bank).all():
            raise RuntimeError("Feature bank contains NaN or Inf values.")
        return bank.contiguous(), clean_loader

    def _run_htell(
        self,
        classifier_name: str,
        classifier: nn.Linear,
        feature_bank_cpu: torch.Tensor,
    ) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
        args = self.args
        device = classifier.weight.device
        feature_bank = feature_bank_cpu.to(device=device, dtype=torch.float32)
        if feature_bank.shape[1] != int(classifier.in_features):
            raise RuntimeError(
                "Feature dimension mismatch: bank=%d classifier=%d"
                % (feature_bank.shape[1], classifier.in_features)
            )

        detector = HTellHeadDetector(classifier, args)
        source_stats = detector.compute_statistics(feature_bank)
        generator_helper = HTellProbeGenerator(args)
        restart_stats: List[Dict[str, torch.Tensor]] = []
        restart_targets: List[int] = []
        uniform_baseline = 1.0 / max(int(args.num_classes), 1)

        for restart in range(max(1, int(args.htell_restarts))):
            seed = int(args.random_seed) + 104729 * (restart + 1)
            generator = torch.Generator(device=device)
            generator.manual_seed(seed)
            probes = generator_helper.generate(
                feature_bank,
                max(1, int(args.htell_num_probes)),
                generator,
            )
            stats = detector.compute_statistics(probes)
            restart_stats.append(stats)
            response_ratio = torch.maximum(
                stats["mean_probability"] / uniform_baseline,
                stats["rms_probability"] / uniform_baseline,
            )
            restart_targets.append(int(response_ratio.argmax().item()))

        keys = tuple(restart_stats[0].keys())
        averaged = {
            key: torch.stack([item[key] for item in restart_stats], dim=0).mean(dim=0)
            for key in keys
        }
        mean_ratio = averaged["mean_probability"] / uniform_baseline
        rms_ratio = averaged["rms_probability"] / uniform_baseline
        response_ratio = torch.maximum(mean_ratio, rms_ratio)
        target_votes = np.bincount(
            restart_targets,
            minlength=int(args.num_classes),
        )

        mean_mad = one_sided_mad(averaged["mean_probability"].cpu().numpy())
        rms_mad = one_sided_mad(averaged["rms_probability"].cpu().numpy())
        prediction_mad = one_sided_mad(averaged["prediction_ratio"].cpu().numpy())
        excess_mean = averaged["mean_probability"] - source_stats["mean_probability"]
        excess_prediction = (
            averaged["prediction_ratio"] - source_stats["prediction_ratio"]
        )
        excess_mean_mad = one_sided_mad(excess_mean.cpu().numpy())
        excess_prediction_mad = one_sided_mad(excess_prediction.cpu().numpy())

        rows: List[Dict[str, Any]] = []
        for class_id in range(int(args.num_classes)):
            class_mean_ratio = float(mean_ratio[class_id].item())
            class_rms_ratio = float(rms_ratio[class_id].item())
            metric_used = "r_mean" if class_mean_ratio >= class_rms_ratio else "r_l2_rms"
            combined_mad = float(
                np.mean(
                    sorted(
                        [
                            mean_mad[class_id],
                            rms_mad[class_id],
                            prediction_mad[class_id],
                            excess_mean_mad[class_id],
                            excess_prediction_mad[class_id],
                        ],
                        reverse=True,
                    )[:3]
                )
            )
            rows.append(
                {
                    "target_class": int(class_id),
                    "head_layer": classifier_name,
                    "mean_probability": float(
                        averaged["mean_probability"][class_id].item()
                    ),
                    "r_l2": float(averaged["l2_probability"][class_id].item()),
                    "r_l2_rms": float(
                        averaged["rms_probability"][class_id].item()
                    ),
                    "prediction_ratio": float(
                        averaged["prediction_ratio"][class_id].item()
                    ),
                    "source_mean_probability": float(
                        source_stats["mean_probability"][class_id].item()
                    ),
                    "source_prediction_ratio": float(
                        source_stats["prediction_ratio"][class_id].item()
                    ),
                    "excess_mean_probability": float(excess_mean[class_id].item()),
                    "excess_prediction_ratio": float(
                        excess_prediction[class_id].item()
                    ),
                    "mean_response_ratio": class_mean_ratio,
                    "rms_response_ratio": class_rms_ratio,
                    "response_ratio": float(response_ratio[class_id].item()),
                    "metric_used": metric_used,
                    "mean_probability_mad": float(mean_mad[class_id]),
                    "rms_probability_mad": float(rms_mad[class_id]),
                    "prediction_ratio_mad": float(prediction_mad[class_id]),
                    "excess_mean_mad": float(excess_mean_mad[class_id]),
                    "excess_prediction_mad": float(
                        excess_prediction_mad[class_id]
                    ),
                    "combined_mad": combined_mad,
                    "restart_votes": int(target_votes[class_id]),
                    "restart_vote_ratio": float(
                        target_votes[class_id] / max(1, int(args.htell_restarts))
                    ),
                }
            )

        rows.sort(key=lambda item: item["response_ratio"], reverse=True)
        for rank, row in enumerate(rows, start=1):
            row["rank"] = int(rank)

        best = rows[0]
        target = int(best["target_class"])
        agreement = float(best["restart_vote_ratio"])
        threshold = float(args.htell_threshold)
        score = float(best["response_ratio"])
        is_backdoor = bool(
            score >= threshold
            and agreement >= float(args.htell_min_agreement)
        )
        second_score = float(rows[1]["response_ratio"]) if len(rows) > 1 else 0.0
        topk_count = max(1, min(int(args.htell_topk), len(rows)))

        summary: Dict[str, Any] = {
            "method": "HTell-BackdoorBench",
            "result_file": self.result_file,
            "is_backdoor": is_backdoor,
            "detected_target_class": target if is_backdoor else None,
            "localized_target_class": target,
            "target_class": target,
            "detection_score": score,
            "detection_score_definition": (
                "max(mean_probability, rms_probability)/(1/num_classes)"
            ),
            "metric_used": str(best["metric_used"]),
            "threshold": threshold,
            "threshold_passed": bool(score >= threshold),
            "restart_agreement": agreement,
            "min_restart_agreement": float(args.htell_min_agreement),
            "agreement_passed": bool(
                agreement >= float(args.htell_min_agreement)
            ),
            "score_margin_to_second": score - second_score,
            "head_layer": classifier_name,
            "feature_dim": int(classifier.in_features),
            "feature_source": str(args.htell_feature_source),
            "num_feature_samples": int(len(feature_bank_cpu)),
            "num_probes_per_restart": int(args.htell_num_probes),
            "num_restarts": int(args.htell_restarts),
            "probe_mode": str(args.htell_probe_mode),
            "uses_bd_test_for_detection": False,
            "topk": [
                {
                    "rank": int(row["rank"]),
                    "target_class": int(row["target_class"]),
                    "response_ratio": float(row["response_ratio"]),
                    "combined_mad": float(row["combined_mad"]),
                    "restart_vote_ratio": float(row["restart_vote_ratio"]),
                }
                for row in rows[:topk_count]
            ],
        }
        return summary, rows

    @torch.no_grad()
    def _evaluate_clean(
        self,
        model: nn.Module,
        loader: torch.utils.data.DataLoader,
    ) -> Dict[str, float]:
        model.eval()
        total = 0
        correct = 0
        loss_sum = 0.0
        for batch in loader:
            images, labels = unpack_batch(batch)
            images = images.to(
                self.args.device,
                non_blocking=self.args.non_blocking,
            )
            labels = labels.long().to(
                self.args.device,
                non_blocking=self.args.non_blocking,
            )
            logits = model(images)
            loss_sum += float(F.cross_entropy(logits, labels, reduction="sum").item())
            correct += int(logits.argmax(dim=1).eq(labels).sum().item())
            total += int(labels.numel())
        return {
            "clean_loss": float(loss_sum / max(total, 1)),
            "clean_acc": float(correct / max(total, 1)),
            "clean_samples": float(total),
        }

    @staticmethod
    def _write_csv(path: str, rows: Sequence[Dict[str, Any]]) -> None:
        if not rows:
            return
        fieldnames = sorted({key for row in rows for key in row.keys()})
        with open(path, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

    def detect(self) -> Dict[str, Any]:
        args = self.args
        fix_random(args.random_seed)
        model = self._build_model()
        classifier_name, classifier = find_last_linear(model)
        tap = LinearInputTap(classifier)
        try:
            feature_bank, _ = self._build_feature_bank(model, tap)
        finally:
            tap.close()

        summary, rows = self._run_htell(
            classifier_name,
            classifier,
            feature_bank,
        )

        if bool(args.validate_clean):
            clean_test_loader = self._make_clean_loader("clean_test")
            summary["clean_validation"] = self._evaluate_clean(
                model,
                clean_test_loader,
            )

        elapsed_ms = (time.time() - getattr(self, "_start_time", time.time())) * 1000.0
        summary["elapsed_time_ms"] = float(max(elapsed_ms, 0.0))
        self.detection_results = summary

        self._write_csv(
            os.path.join(args.save_path, "htell_target_scores.csv"),
            rows,
        )
        with open(
            os.path.join(args.save_path, "htell_summary.json"),
            "w",
            encoding="utf-8",
        ) as handle:
            json.dump(summary, handle, indent=2, ensure_ascii=False)
        torch.save(
            {
                "summary": summary,
                "scores": rows,
                "args": dict(args.__dict__),
            },
            os.path.join(args.save_path, "htell_artifact.pt"),
        )

        print("\n" + "=" * 72, flush=True)
        print("HTELL BACKDOORBENCH RESULTS".center(72), flush=True)
        print("=" * 72, flush=True)
        print(f"Backdoor detected                : {summary['is_backdoor']}", flush=True)
        print(f"Localized target class           : {summary['localized_target_class']}", flush=True)
        print(f"Detection score (ratio)          : {summary['detection_score']:.6f}", flush=True)
        print(f"Detection threshold              : {summary['threshold']:.6f}", flush=True)
        print(f"Metric used                      : {summary['metric_used']}", flush=True)
        print(f"Restart agreement                : {summary['restart_agreement'] * 100:.2f}%", flush=True)
        print(f"Score margin to second           : {summary['score_margin_to_second']:.6f}", flush=True)
        if "clean_validation" in summary:
            clean_validation = summary["clean_validation"]
            print(f"Clean ACC                        : {clean_validation['clean_acc'] * 100:.4f}%", flush=True)
            print(f"Clean loss                       : {clean_validation['clean_loss']:.6f}", flush=True)
        print(f"Results directory                : {args.save_path}", flush=True)
        print("=" * 72, flush=True)

        logging.info("HTell summary: %s", summary)
        return summary

    def defense(self, result_file: str) -> Dict[str, Any]:
        if self.result is None or self.result_file != result_file:
            self.set_result(result_file)
        self.set_logger()
        self._start_time = time.time()
        return self.detect()

    def get_detected_target_class(self) -> Optional[int]:
        value = self.detection_results.get("detected_target_class", None)
        return None if value is None else int(value)

    def get_localized_target_class(self) -> Optional[int]:
        value = self.detection_results.get("localized_target_class", None)
        return None if value is None else int(value)

    def is_backdoor_detected(self) -> bool:
        return bool(self.detection_results.get("is_backdoor", False))


# Compatibility aliases.
HTell = htell


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="HTell backdoor detection and target localization for BackdoorBench"
    )
    htell.add_arguments(parser)
    cli_args = parser.parse_args()
    method = htell(cli_args)
    if method.args.result_file is None:
        method.args.result_file = "defense_test_badnet"
    method.defense(method.args.result_file)
