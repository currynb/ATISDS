"""Shared I/O for the locally ported ULRL and CGD implementations."""

import hashlib
import json
import math
import re
from pathlib import Path


def sha256(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def torch_load(path):
    import torch
    try:
        return torch.load(str(path), map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(str(path), map_location="cpu")


def load_attack_result_compat(path):
    """Scope the old framework loader to trusted local checkpoints on CPU.

    Some newer teacher environments default torch.load to weights_only=True;
    BackdoorBench checkpoints also contain dataset state and NumPy arrays.
    """
    import torch
    from unittest.mock import patch
    from utils.save_load_attack import load_attack_result
    native_load = torch.load

    def load(*args, **kwargs):
        kwargs.setdefault('map_location', 'cpu')
        try:
            return native_load(*args, weights_only=False, **kwargs)
        except TypeError:
            return native_load(*args, **kwargs)

    with patch.object(torch, 'load', load):
        return load_attack_result(str(path))


def validate_attack(path, dataset, model, num_classes):
    saved = torch_load(path)
    actual = saved.get("clean_data"), saved.get("model_name"), saved.get("num_classes")
    if actual != (dataset, model, num_classes):
        raise ValueError("Attack checkpoint dataset/model/classes differ: %r" % (actual,))
    return sha256(path)


def new_output(result_file, method, run_name):
    for value in (result_file, method, run_name):
        if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", value):
            raise ValueError("Result/method/run names must be single safe directory names")
    directory = Path("record") / result_file / "defense" / method / run_name
    if directory.exists():
        raise FileExistsError("Preserving existing defense output; choose a new --run_name: " + str(directory))
    directory.mkdir(parents=True)
    return directory


def evaluate(model, clean_loader, bd_loader, device, non_blocking=True):
    """Use one backdoor pass; its fifth field contains the original labels."""
    import torch
    from utils.trainer_cls import given_dataloader_test, test_given_dataloader_on_mix, all_acc
    criterion = torch.nn.CrossEntropyLoss()
    clean, _, _ = given_dataloader_test(model, clean_loader, criterion, device=device,
                                       non_blocking=non_blocking, verbose=0)
    bd, predictions, labels, _, _, originals = test_given_dataloader_on_mix(
        model, bd_loader, criterion, device=device, non_blocking=non_blocking, verbose=1)
    metrics = {"acc": float(clean["test_acc"]), "asr": float(all_acc(predictions, labels)),
               "ra": float(all_acc(predictions, originals)),
               "clean_loss": float(clean["test_loss_avg_over_batch"]),
               "bd_loss": float(bd["test_loss_avg_over_batch"])}
    if any(not math.isfinite(value) for value in metrics.values()):
        raise ValueError("Non-finite evaluation metrics")
    return metrics


def validate_teacher(directory, attack_path, dataset, model, num_classes, count, order_hash, classes=None):
    """Fail closed on teacher files for another checkpoint or sample order."""
    directory = Path(directory)
    manifest = json.loads((directory / "teacher_manifest.json").read_text(encoding="utf-8"))
    expected = {"dataset": dataset, "victim_model": model, "num_classes": num_classes,
                "sample_count": count, "train_order_sha256": order_hash,
                "attack_sha256": sha256(attack_path)}
    if any(manifest.get(key) != value for key, value in expected.items()):
        raise ValueError("CGD teacher checkpoint/dataset/sample-order mismatch")
    if dataset == 'pavebench':
        from dataset.pavebench import CLASSES
        classes = list(CLASSES)
    if classes is not None and manifest.get('classes') != list(classes):
        raise ValueError('CGD teacher class-column order differs from ' + dataset)
    for name in ("logits.pt", "clean_indices.json", "entropy_score.json"):
        if manifest["files"].get(name) != sha256(directory / name):
            raise ValueError("CGD teacher file has changed: " + name)
    data = torch_load(directory / "logits.pt")
    logits = data["logits_clip"]
    if tuple(logits.shape) != (count, num_classes) or data["num_classes"] != num_classes:
        raise ValueError("CGD teacher logits must have one row per bd_train item and one column per class")
    import torch
    if not torch.isfinite(logits).all():
        raise ValueError("Non-finite CGD teacher logits")
    indices = json.loads((directory / "clean_indices.json").read_text(encoding="utf-8"))
    scores = json.loads((directory / "entropy_score.json").read_text(encoding="utf-8"))
    if not indices or any(type(i) is not int or not 0 <= i < count for i in indices):
        raise ValueError("Invalid/empty CGD inferred-clean indices")
    if set(scores) != {str(i) for i in range(count)}:
        raise ValueError("CGD entropy scores do not cover all bd_train items")
    if any(len(row) != 2 or any(not math.isfinite(float(v)) or not 0 < float(v) <= 1
                              for v in row) for row in scores.values()):
        raise ValueError("Invalid CGD rank-normalized entropy scores")
    return manifest
