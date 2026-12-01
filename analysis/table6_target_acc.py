#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Export target-class clean accuracy from TSID summaries or saved checkpoints.

Summary mode uses only the Python standard library. Checkpoint mode imports the
project's training dependencies lazily and never runs defense or training.
"""

import argparse
import csv
import inspect
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def read_json(path):
    with path.open(encoding="utf-8-sig") as handle:
        return json.load(handle)


def checked_label(value):
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError("target_label must be the non-negative integer attack target")
    return value


def checked_accuracy(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("target_clean_acc must be a number in [0, 1]")
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError("target_clean_acc must be finite and in [0, 1]")
    return float(value)


def summary_metrics(path, target):
    summary = read_json(path)
    saved_target = checked_label(summary["target_label"])
    if saved_target != target:
        raise ValueError(
            "summary measures localized class %d, but the true attack target is %d; "
            "use --mode checkpoint (or auto) to evaluate the true target"
            % (saved_target, target)
        )
    # final_metrics is the selected model on clean_test; selection_* uses the
    # reserved clean training subset and must not be used for the paper table.
    before = checked_accuracy(summary["baseline_metrics"]["target_clean_acc"])
    after = checked_accuracy(summary["final_metrics"]["target_clean_acc"])
    return before, after, {}


def torch_load_cpu(torch, path):
    kwargs = {"map_location": "cpu"}
    if "weights_only" in inspect.signature(torch.load).parameters:
        kwargs["weights_only"] = False
    return torch.load(str(path), **kwargs)


def normalize_state(state):
    if state and all(key.startswith("module.") for key in state):
        return {key[len("module."):]: value for key, value in state.items()}
    return state


def clean_dataset(attack, dataset_path):
    from utils.aggregate_block.dataset_and_transform_generate import (
        dataset_and_transform_generate,
    )
    from utils.bd_dataset_v2 import dataset_wrapper_with_transform

    dataset = attack["clean_data"]
    if dataset_path:
        data_dir = Path(dataset_path)
        if data_dir.name != dataset:
            data_dir = data_dir / dataset
    else:
        # Match load_attack_result's relocation of the saved data/... suffix to
        # the current project. No poisoned dataset is reconstructed or evaluated.
        parts = str(attack["data_path"]).replace("\\", "/").split("/")
        if "data" not in parts:
            raise ValueError("Saved data_path has no data/ segment; pass --dataset_path")
        data_dir = REPO_ROOT.joinpath(*parts[parts.index("data"):])
    settings = SimpleNamespace(
        dataset=dataset, dataset_path=str(data_dir), img_size=attack["img_size"]
    )
    _, _, _, test_set, image_transform, label_transform = dataset_and_transform_generate(settings)
    return dataset_wrapper_with_transform(test_set, image_transform, label_transform)


def evaluate_pair(torch, before_model, after_model, loader, target, device):
    """Evaluate both models on exactly the same clean target-class images."""
    before_model.eval()
    after_model.eval()
    total = before_correct = after_correct = 0
    with torch.no_grad():
        for batch in loader:
            images, labels = batch[:2]
            labels = labels.long()
            mask = labels == target
            count = int(mask.sum().item())
            if not count:
                continue
            images = images[mask].to(device)
            labels = labels[mask].to(device)
            before_correct += int((before_model(images).argmax(1) == labels).sum().item())
            after_correct += int((after_model(images).argmax(1) == labels).sum().item())
            total += count
    if total == 0:
        raise ValueError("The clean test set contains no samples of target class %d" % target)
    return before_correct / total, after_correct / total, {
        "target_total": total,
        "before_correct": before_correct,
        "after_correct": after_correct,
    }


def checkpoint_metrics(attack_path, defense_path, target, args):
    import torch
    from utils.aggregate_block.model_trainer_generate import generate_cls_model

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable; pass --device cpu or use your experiment environment")
    attack = torch_load_cpu(torch, attack_path)
    purified = torch_load_cpu(torch, defense_path)
    for key in ("model_name", "num_classes"):
        if attack[key] != purified[key]:
            raise ValueError("Attack and defense checkpoints disagree on %s" % key)
    if target >= int(attack["num_classes"]):
        raise ValueError("target_label is outside the checkpoint's class range")
    models = []
    for checkpoint in (attack, purified):
        model = generate_cls_model(checkpoint["model_name"], checkpoint["num_classes"])
        # Strict loading prevents reporting results for a partially loaded model.
        model.load_state_dict(normalize_state(checkpoint["model"]), strict=True)
        models.append(model.to(device))
    loader = torch.utils.data.DataLoader(
        clean_dataset(attack, args.dataset_path),
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        shuffle=False,
        drop_last=False,
        pin_memory=device.type == "cuda",
    )
    return evaluate_pair(torch, models[0], models[1], loader, target, device)


def collect_rows(config, args):
    experiments = config["experiments"]
    if not isinstance(experiments, list) or not experiments:
        raise ValueError("Manifest experiments must be a non-empty list")
    if args.expected_runs is not None and len(experiments) != args.expected_runs:
        raise ValueError("Expected %d experiments, found %d" % (args.expected_runs, len(experiments)))
    record_root = Path(config.get("record_root", "record"))
    defense_subdir = config.get("defense_subdir", "tsid_v2/default")
    rows = []
    seen = set()
    for experiment in experiments:
        name = experiment["attack"]
        target = checked_label(experiment["target_label"])
        run_dir = record_root / experiment["result_file"]
        defense_dir = run_dir / "defense" / experiment.get("defense_subdir", defense_subdir)
        identity = str(defense_dir.resolve())
        if identity in seen:
            raise ValueError("Duplicate experiment: %s" % defense_dir)
        seen.add(identity)
        summary_path = defense_dir / "tsid_v2_summary.json"
        attack_path = run_dir / "attack_result.pt"
        defense_path = defense_dir / "defense_result.pt"
        source = "summary"
        try:
            if args.mode == "checkpoint":
                source = "checkpoint"
            else:
                try:
                    before, after, counts = summary_metrics(summary_path, target)
                except (OSError, ValueError, KeyError, TypeError) as exc:
                    if args.mode == "summary":
                        raise
                    print("[%s] Summary unavailable: %s; evaluating checkpoints." % (name, exc), file=sys.stderr)
                    source = "checkpoint"
            if source == "checkpoint":
                before, after, counts = checkpoint_metrics(attack_path, defense_path, target, args)
        except Exception as exc:
            raise ValueError("%s (%s): %s" % (name, defense_dir, exc)) from exc
        rows.append({
            "attack": name,
            "target_label": target,
            "before_acc_pct": 100.0 * before,
            "after_acc_pct": 100.0 * after,
            "delta_pp": 100.0 * (after - before),
            "target_total": counts.get("target_total", ""),
            "before_correct": counts.get("before_correct", ""),
            "after_correct": counts.get("after_correct", ""),
            "source": source,
            "result_file": experiment["result_file"],
            "defense_dir": str(defense_dir),
        })
    return rows


def write_outputs(rows, prefix):
    prefix = Path(prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    csv_path = Path(str(prefix) + ".csv")
    md_path = Path(str(prefix) + ".md")
    with csv_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    lines = [
        "| 攻击 | 净化前目标类ACC↑（%） | 净化后目标类ACC↑（%） | 变化（百分点） |",
        "| --- | ---: | ---: | ---: |",
    ]
    for row in rows:
        name = str(row["attack"]).replace("|", "\\|").replace("\n", " ")
        lines.append("| %s | %.2f | %.2f | %+.2f |" % (
            name, row["before_acc_pct"], row["after_acc_pct"], row["delta_pp"]
        ))
    table = "\n".join(lines) + "\n"
    md_path.write_text(table, encoding="utf-8")
    return table, csv_path, md_path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, help="JSON experiment manifest; paths relative to the working directory")
    parser.add_argument("--mode", choices=("summary", "checkpoint", "auto"), default="summary")
    parser.add_argument("--output_prefix", default="analysis/output/table6_target_acc")
    parser.add_argument("--expected_runs", type=int, help="Require this number of rows, e.g. 8")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dataset_path", help="Override the clean data root (or dataset directory) for checkpoint mode")
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--num_workers", type=int, default=0)
    args = parser.parse_args(argv)
    if args.batch_size <= 0 or args.num_workers < 0:
        parser.error("batch_size must be positive and num_workers non-negative")
    try:
        rows = collect_rows(read_json(Path(args.manifest)), args)
        table, csv_path, md_path = write_outputs(rows, args.output_prefix)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(1, "Table 6 export failed: %s\n" % exc)
    print(table)
    print("Saved: %s\nSaved: %s" % (csv_path, md_path))
    return 0


if __name__ == "__main__":
    sys.exit(main())
