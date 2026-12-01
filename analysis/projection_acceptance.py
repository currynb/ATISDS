#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Analyze saved TSID projection decisions and paired evaluation stages; no training."""

import argparse
import csv
import glob
import hashlib
import json
import math
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path


METRICS = ("acc", "asr", "ra")
STAGES = ("baseline", "projected", "final")
DATASETS = {"cifar10": "CIFAR-10", "cifar100": "CIFAR-100", "tiny": "Tiny-ImageNet"}


def mean(values):
    return statistics.mean(values) if values else ""


def infer_labels(record):
    dataset = "not_recorded"
    for token, name in (("cifar100", "CIFAR-100"), ("tiny", "Tiny-ImageNet"), ("cifar10", "CIFAR-10")):
        if token in record.lower():
            dataset = name
            break
    if record in {"badnet_demo", "blended_demo", "ssba_demo", "wanet_demo", "bpp_demo", "lf_demo"}:
        dataset = "CIFAR-10"
    for prefix, name in (("adaptive_patch", "Adaptive-Patch"), ("adaptive_blend", "Adaptive-Blend"),
                         ("badnet", "BadNets"), ("blended", "Blended"), ("ssba", "SSBA"),
                         ("wanet", "WaNet"), ("bpp", "BPP"), ("lf", "LF")):
        if record.lower().startswith(prefix):
            return dataset, name
    return dataset, record


def read_run(path, metadata=None, dataset=None, model=None):
    metadata = metadata or {}
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    validation = data["projection_validation"]
    accepted = validation["accepted"]
    if type(accepted) is not bool:
        raise ValueError("projection_validation.accepted must be boolean: %s" % path)
    record = data["result_file"]
    if metadata.get("result_file", record) != record:
        raise ValueError("CSV result_file does not match JSON: %s" % path)
    guessed_dataset, attack = infer_labels(record)
    saved_args = data.get("args", {})
    dataset = metadata.get("dataset") or dataset or data.get("dataset") or saved_args.get("dataset") or guessed_dataset
    selected = int(data["selected_shared_rank"])
    effective = int(data["effective_shared_rank"])
    alpha = data["alpha"]
    if selected < 0 or effective < 0 or effective > selected or len(alpha) != selected:
        raise ValueError("Inconsistent direction ranks / alpha length: %s" % path)
    if any(type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1 for value in alpha):
        raise ValueError("Invalid alpha: %s" % path)
    if not accepted and effective != 0:
        raise ValueError("Rejected projection has nonzero effective rank: %s" % path)
    # The original mitigation() passes an empty basis/alpha to projection when
    # rejected. Never report an optimizer's proposed strengths as applied ones.
    application = data.get('projection_application', {})
    configured = application.get('enabled_by_config', data.get('selective_projection_enabled', True))
    hat_alpha = list(alpha) if configured and accepted and effective > 0 else [0.0] * selected
    if 'applied_alpha' in application and application['applied_alpha'] != hat_alpha:
        raise ValueError('Projection application metadata disagrees with alpha/gate: %s' % path)
    enabled = accepted and effective > 0 and any(value > 1e-12 for value in hat_alpha)
    row = {
        "dataset": DATASETS.get(dataset, dataset),
        "model": metadata.get("model") or model or data.get("model") or saved_args.get("model") or "not_recorded",
        "attack": metadata.get("attack") or attack,
        "result_file": record,
        "seed_label": metadata.get("random_seed", data.get("random_seed", saved_args.get("random_seed", ""))),
        "seed_evidence": metadata.get("seed_evidence", "source metadata only; no seed inferred from filename"),
        "source": str(path.resolve()),
        "candidate_rank": data.get("shared_info", {}).get("candidate_rank", ""),
        "selected_rank": selected,
        "effective_rank": effective,
        "accepted": accepted,
        "projection_enabled": enabled,
        "projection_configured": bool(configured),
        "active_alpha_count": sum(value > 1e-12 for value in hat_alpha),
        "alpha_saved": json.dumps(alpha),
        "hat_alpha": json.dumps(hat_alpha),
        "hat_alpha_mean": mean(hat_alpha) if hat_alpha else 0.0,
        "hat_alpha_max": max(hat_alpha, default=0.0),
        "hat_alpha_l2": math.sqrt(sum(value * value for value in hat_alpha)),
        "hat_alpha_mean_nonzero": mean([value for value in hat_alpha if value > 1e-12]),
        "reason": validation["reason"],
        "direction_fallback_reason": data.get("shared_info", {}).get("fallback_reason", ""),
        "selected_alpha_scale": validation.get("selected_alpha_scale", ""),
    }
    for stage in STAGES:
        for metric in METRICS:
            value = data[stage + "_metrics"][metric]
            if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError("Invalid %s.%s: %s" % (stage, metric, path))
            row[stage + "_" + metric + "_pct"] = 100.0 * value
    for metric in METRICS:
        row["projection_delta_" + metric + "_pp"] = row["projected_" + metric + "_pct"] - row["baseline_" + metric + "_pct"]
        row["recovery_delta_" + metric + "_pp"] = row["final_" + metric + "_pct"] - row["projected_" + metric + "_pct"]
    trials = []
    for trial in validation.get("scale_trials", []):
        item = {"source": row["source"], "dataset": row["dataset"], "attack": row["attack"],
                "run_accepted": accepted, "scale": trial["scale"], "alpha_mean": trial["alpha_mean"],
                "feasible": trial["feasible"], "clean_acc": trial["clean_acc"],
                "clean_floor": validation.get("clean_acc_floor", ""),
                "target_clean_acc": trial["target_clean_acc"],
                "target_floor": validation.get("target_clean_acc_floor", ""),
                "relative_cf_ce_improvement": trial.get("holdout_relative_cf_ce_improvement", trial.get("relative_cf_ce_improvement", ""))}
        item["clean_floor_pass"] = item["clean_acc"] >= item["clean_floor"] if item["clean_floor"] != "" else ""
        item["target_floor_pass"] = item["target_clean_acc"] >= item["target_floor"] if item["target_floor"] != "" else ""
        trials.append(item)
    return row, trials, hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def summarize(rows, keys):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[key] for key in keys)].append(row)
    result = []
    for labels, group in groups.items():
        accepted = [row for row in group if row["accepted"]]
        row = dict(zip(keys, labels))
        row.update(n=len(group), accepted_n=len(accepted), rejected_n=len(group)-len(accepted),
                   enabled_n=sum(item["projection_enabled"] for item in group),
                   acceptance_pct=100*len(accepted)/len(group),
                   selected_rank_mean=mean([item["selected_rank"] for item in group]),
                   effective_rank_mean=mean([item["effective_rank"] for item in group]),
                   hat_alpha_mean_all=mean([item["hat_alpha_mean"] for item in group]),
                   hat_alpha_mean_accepted=mean([item["hat_alpha_mean"] for item in accepted]))
        positive = [value for item in group for value in json.loads(item['hat_alpha']) if value > 1e-12]
        row['nonzero_alpha_count'] = len(positive)
        row['nonzero_alpha_mean'] = mean(positive)
        row['execution_pct'] = 100 * row['enabled_n'] / len(group)
        for stage in STAGES:
            for metric in METRICS:
                row[stage+"_"+metric+"_pct"] = mean([item[stage+"_"+metric+"_pct"] for item in group])
        result.append(row)
    return result


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        if rows:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def export_report(rows, trials, hashes, output):
    output.mkdir(parents=True, exist_ok=True)
    acceptance = summarize(rows, ["dataset", "model"])
    experiments = summarize(rows, ["dataset", "model", "attack", "result_file"])
    statuses = summarize(rows, ["dataset", "model", "accepted"])
    reasons = Counter((row["dataset"], row["model"], row["reason"], row["direction_fallback_reason"])
                      for row in rows if not row["accepted"])
    failure_rows = [{"dataset": key[0], "model": key[1], "reason": key[2],
                     "direction_fallback_reason": key[3], "n": count} for key, count in reasons.items()]
    for name, content in (("projection_runs.csv", rows), ("projection_acceptance.csv", acceptance),
                          ("projection_by_experiment.csv", experiments), ("projection_by_status.csv", statuses),
                          ("projection_rejections.csv", failure_rows), ("projection_scale_trials.csv", trials)):
        write_csv(output/name, content)
    lines = ["# Projection Acceptance and Failure Analysis", "",
             "| Dataset | Model | Runs | Accepted | Enabled | Acceptance (%) | Selected directions (mean) | Recovery directions (mean) | Nonzero applied alpha (pooled mean) |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for row in acceptance:
        strength = "%.4f" % row["nonzero_alpha_mean"] if row["nonzero_alpha_mean"] != "" else "—"
        lines.append("| %s | %s | %d | %d | %d | %.2f | %.2f | %.2f | %s |" % (
            row["dataset"], row["model"], row["n"], row["accepted_n"], row["enabled_n"],
            row["acceptance_pct"], row["selected_rank_mean"], row["effective_rank_mean"], strength))
    lines += ["", "Paired stage means within each dataset/status subgroup (percentages):", "",
              "| Dataset | Model | Accepted | N | Stage | ACC | ASR | RA |", "| --- | --- | --- | ---: | --- | ---: | ---: | ---: |"]
    for row in statuses:
        for stage in STAGES:
            lines.append("| %s | %s | %s | %d | %s | %.2f | %.2f | %.2f |" % (
                row["dataset"], row["model"], row["accepted"], row["n"], stage,
                row[stage+"_acc_pct"], row[stage+"_asr_pct"], row[stage+"_ra_pct"]))
    lines += ["", "Rejection reasons:", "", "| Dataset | Model | Reason | Direction fallback detail | N |",
              "| --- | --- | --- | --- | ---: |"]
    for row in failure_rows:
        lines.append("| %s | %s | %s | %s | %d |" % (row["dataset"], row["model"], row["reason"], row["direction_fallback_reason"], row["n"]))
    lines += ["", "Interpretation:",
              "- selected_rank counts directions before validation; effective_rank is the recovery basis enabled by the gate. A no-soft-projection ablation can retain that recovery basis while applying no initial projection. Nonzero-alpha mean pools only positive coefficients actually applied by initial projection. Other alpha mean columns retain their per-run averaging definitions.",
              "- baseline_metrics -> projected_metrics measures the immediate projection-stage change on the same run; projected_metrics -> final_metrics measures the subsequent recovery-stage change. Delta CSV columns use after minus before, in percentage points.",
              "- Acceptance is a clean/CF-holdout gate; it is not proof of a large test-ASR improvement. Report the stage metrics alongside the acceptance rate.",
              "- Accepted and rejected runs have different attacks/difficulty. Their final means are descriptive, not a causal comparison. A paired full-method versus no-projection recovery ablation is required to isolate projection's effect on final performance.",
              "- Some JSON files omit model/dataset/seed metadata. Source CSV labels or explicit --model/--dataset options can supply them; otherwise dataset/attack naming conventions are used and unavailable model/seed labels remain unrecorded.",
              "- Scale trials retain recorded feasibility and clean/target floor checks. Missing CF-improvement/strength thresholds are not guessed from current Python defaults.",
              "- Input selection defines the scope. The script does not add excluded attacks or skip rejected runs."]
    duplicates = sum(count-1 for count in Counter(hashes).values() if count>1)
    if duplicates:
        lines.append("- WARNING: %d repeated JSON payloads were detected. Check for copied/default/ablation files before using pooled counts." % duplicates)
    (output/"projection_analysis.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    audit = {"runs":len(rows), "accepted":sum(row["accepted"] for row in rows),
             "enabled":sum(row["projection_enabled"] for row in rows),
             "reasons":dict(Counter(row["reason"] for row in rows)), "duplicate_payload_count":duplicates,
             "sources":[row["source"] for row in rows]}
    (output/"projection_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    return audit, acceptance


def main(argv=None):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--input_csv", help="Existing run list with source/summary path and optional dataset/model/seed columns")
    inputs.add_argument("--summaries", nargs="+", help="JSON paths or quoted glob patterns; select only the final full-method runs")
    parser.add_argument("--dataset", help="Dataset label fallback for JSONs without metadata")
    parser.add_argument("--model", help="Model label fallback for JSONs without metadata")
    parser.add_argument("--output_dir", default="analysis/output/projection_acceptance")
    args = parser.parse_args(argv)
    try:
        if args.input_csv:
            with Path(args.input_csv).open(encoding="utf-8-sig", newline="") as handle:
                entries = [(Path(row.get("source") or row["summary"]), row) for row in csv.DictReader(handle)]
        else:
            entries = []
            for pattern in args.summaries:
                matches = sorted(glob.glob(pattern, recursive=True))
                if not matches:
                    raise ValueError("No files match: %s" % pattern)
                entries.extend((Path(path), {}) for path in matches)
        if not entries:
            raise ValueError("No input runs")
        rows, trials, hashes, seen = [], [], [], set()
        for path, metadata in entries:
            if str(path.resolve()) in seen:
                raise ValueError("Duplicate source path: %s" % path)
            seen.add(str(path.resolve()))
            row, run_trials, digest = read_run(path, metadata, args.dataset, args.model)
            rows.append(row)
            trials.extend(run_trials)
            hashes.append(digest)
        audit, acceptance = export_report(rows, trials, hashes, Path(args.output_dir))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(1, "Projection analysis failed: %s\n" % exc)
    print("Runs=%d; accepted=%d (%.2f%%); enabled=%d" % (audit["runs"], audit["accepted"], 100*audit["accepted"]/audit["runs"], audit["enabled"]))
    print("Reasons:", audit["reasons"])
    for row in acceptance:
        print("%s: %d/%d accepted; mean ASR %.2f -> %.2f -> %.2f%%" % (
            row["dataset"],row["accepted_n"],row["n"],row["baseline_asr_pct"],row["projected_asr_pct"],row["final_asr_pct"]))
    print("Saved:", Path(args.output_dir).resolve())
    return 0


if __name__ == "__main__":
    sys.exit(main())
