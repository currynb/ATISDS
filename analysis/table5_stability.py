#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Plan/run defense seeds on fixed attack checkpoints and export Table V."""

import argparse
import csv
import hashlib
import json
import math
import os
import re
import shlex
import statistics
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
METRICS = ("acc", "asr", "ra")
DATASETS = {"cifar10": "CIFAR-10", "cifar100": "CIFAR-100", "tiny": "Tiny-ImageNet"}
RESERVED = {"exp_yaml_path", "yaml_path", "yaml_name", "save_path", "checkpoint_save", "checkpoint_load", "log", "result_file", "dataset"}


def resolve(path):
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def read_json(path):
    return Path(path).read_text(encoding="utf-8-sig")


def load_manifest(path):
    config = json.loads(read_json(path))
    seeds = config["seeds"]
    if (len(seeds) != 3 or any(type(seed) is not int or seed < 0 for seed in seeds)
            or len(set(seeds)) != 3):
        raise ValueError("Table V requires exactly three distinct non-negative integer seeds")
    if not config["experiments"]:
        raise ValueError("experiments cannot be empty")
    return config


def build_jobs(config, work_dir, python):
    base = {}
    if config.get("base_config"):
        path = resolve(config["base_config"])
        if path.suffix.lower() == ".json":
            base = json.loads(read_json(path))
        else:
            import yaml
            base = yaml.safe_load(path.read_text(encoding="utf-8-sig")) or {}
        # Standard project YAMLs also contain dataset and output paths. Each
        # job gets its own routing from the manifest; retain algorithm settings.
        base = {key: value for key, value in base.items() if key not in RESERVED}
    common = dict(base)
    common.update(config.get("settings", {}))
    script = resolve(config.get("defense_script", "defense/htell_tsid_robust_target.py"))
    jobs, groups, paths = [], set(), set()
    for index, experiment in enumerate(config["experiments"]):
        dataset, attack = experiment["dataset"], experiment["attack"]
        group = (dataset, attack)
        if dataset not in DATASETS or group in groups:
            raise ValueError("Invalid or duplicate dataset/attack group: %s" % (group,))
        groups.add(group)
        params = dict(common)
        params.update(experiment.get("settings", {}))
        conflicts = RESERVED.intersection(params)
        if conflicts:
            raise ValueError("Remove output/routing keys from settings/base_config: %s" % sorted(conflicts))
        params.setdefault("target_label", -1)
        record = experiment["result_file"]
        for seed in config["seeds"]:
            name = experiment.get("run_name", "table5_seed{seed}").format(seed=seed)
            if not re.fullmatch(r"[A-Za-z0-9_.-]+", name) or name in {".", ".."}:
                raise ValueError("run_name must be a simple directory name")
            out_dir = ROOT / "record" / record / "defense" / config.get("defense_subdir", "tsid_v2") / name
            summary = out_dir / config.get("summary_name", "tsid_v2_summary.json")
            identity = str(summary.resolve())
            if identity in paths:
                raise ValueError("Seeds/runs share an output path: %s" % summary)
            paths.add(identity)
            seed_config = work_dir / "configs" / str(index) / (name + ".yaml")
            settings = dict(params, dataset=dataset, result_file=record, random_seed=seed)
            # JSON is valid YAML. Loading the same complete settings in both
            # stages avoids the original script's CLI/exp-YAML precedence trap.
            command = [python, str(script), "--yaml_path", str(seed_config),
                       "--exp_yaml_path", str(seed_config)]
            jobs.append({"dataset": dataset, "attack": attack, "seed": seed,
                         "result_file": record, "attack_checkpoint": ROOT / "record" / record / "attack_result.pt",
                         "summary": summary, "config": seed_config, "settings": settings, "command": command})
    return jobs


def fingerprint(job):
    payload = {"settings": job["settings"], "command_script": job["command"][1]}
    payload["script_sha256"] = hashlib.sha256(Path(job["command"][1]).read_bytes()).hexdigest()
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def prepare(jobs, work_dir):
    for job in jobs:
        job["config"].parent.mkdir(parents=True, exist_ok=True)
        job["config"].write_text(json.dumps(job["settings"], indent=2) + "\n", encoding="utf-8")
        exists = job["attack_checkpoint"].is_file()
        print("[%s] %s / %s / seed=%d" % ("READY" if exists else "MISSING ATTACK", job["dataset"], job["attack"], job["seed"]))
        print(subprocess.list2cmdline(job["command"]) if os.name == "nt" else " ".join(shlex.quote(arg) for arg in job["command"]))
    serializable = [{key: str(value) if isinstance(value, Path) else value for key, value in job.items()} for job in jobs]
    (work_dir / "plan.json").write_text(json.dumps(serializable, indent=2), encoding="utf-8")
    print("Planned %d defense runs; configs and plan saved to %s" % (len(jobs), work_dir))


def read_result(job):
    summary = json.loads(read_json(job["summary"]))
    if summary.get("result_file") != job["result_file"]:
        raise ValueError("Summary belongs to another attack checkpoint: %s" % job["summary"])
    # New runner results carry a receipt. Older results must have a log that
    # confirms the seed and dataset; folder names alone are not evidence.
    receipt_path = job["summary"].parent / "table5_run.json"
    if receipt_path.is_file():
        receipt = json.loads(read_json(receipt_path))
        if receipt["fingerprint"] != fingerprint(job):
            raise ValueError("Saved run uses another script/settings: %s" % receipt_path)
        if receipt["summary_sha256"] != hashlib.sha256(job["summary"].read_bytes()).hexdigest():
            raise ValueError("Summary changed after the run receipt was saved: %s" % job["summary"])
        evidence = str(receipt_path)
    else:
        logs = list((job["summary"].parent / "log").glob("*.log"))
        seeds, datasets = set(), set()
        for path in logs:
            text = path.read_text(encoding="utf-8", errors="replace")
            seeds.update(int(value) for value in re.findall(r"['\"]random_seed['\"]\s*:\s*(\d+)", text))
            datasets.update(re.findall(r"['\"]dataset['\"]\s*:\s*['\"]([^'\"]+)['\"]", text))
        if seeds != {job["seed"]} or datasets != {job["dataset"]}:
            raise ValueError("Logs do not unambiguously confirm seed/dataset for %s" % job["summary"])
        evidence = "legacy logs (check paper settings manually)"
    values = {}
    for metric in METRICS:
        value = summary["final_metrics"][metric]
        if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError("Invalid final_metrics.%s in %s; expected a fraction in [0,1]" % (metric, job["summary"]))
        values[metric + "_pct"] = 100 * value
    return dict(dataset=job["dataset"], attack=job["attack"], seed=job["seed"],
                result_file=job["result_file"], summary=str(job["summary"]),
                seed_evidence=evidence, **values)


def run_jobs(jobs, skip_existing):
    missing = sorted({str(job["attack_checkpoint"]) for job in jobs if not job["attack_checkpoint"].is_file()})
    if missing:
        raise ValueError("Missing attack checkpoints (fill manifest with real directories):\n" + "\n".join(missing))
    for job in jobs:
        if job["summary"].exists():
            if not skip_existing:
                raise ValueError("Output already exists: %s; use --skip_existing after checking settings" % job["summary"])
            read_result(job)
    for job in jobs:
        if skip_existing and job["summary"].exists():
            print("Skip completed: %s" % job["summary"])
            continue
        print("Running %s / %s / seed=%d" % (job["dataset"], job["attack"], job["seed"]), flush=True)
        environment = dict(os.environ, PYTHONHASHSEED=str(job["seed"]))
        subprocess.run(job["command"], cwd=str(ROOT), env=environment, check=True)
        # Verify the seed in the actual logs before recording successful completion.
        read_result(job)
        receipt = {"fingerprint": fingerprint(job), "settings": job["settings"],
                   "summary_sha256": hashlib.sha256(job["summary"].read_bytes()).hexdigest()}
        (job["summary"].parent / "table5_run.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")


def aggregate(raw, seeds):
    grouped = {}
    for row in raw:
        grouped.setdefault((row["dataset"], row["attack"]), []).append(row)
    rows = []
    for (dataset, attack), runs in grouped.items():
        if len(runs) != len(seeds) or {run["seed"] for run in runs} != set(seeds):
            raise ValueError("Missing or duplicate seeds for %s / %s" % (dataset, attack))
        row = {"dataset": DATASETS[dataset], "attack": attack, "n": len(runs)}
        for metric in METRICS:
            values = [run[metric + "_pct"] for run in runs]
            row[metric + "_mean_pct"] = statistics.mean(values)
            row[metric + "_std_pct"] = statistics.stdev(values)  # sample std, ddof=1
        rows.append(row)
    return rows


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def collect(jobs, seeds, work_dir):
    # Read every run before writing anything: missing runs must not yield a
    # table accidentally based on only one/two seeds or a subset of attacks.
    raw = [read_result(job) for job in jobs]
    rows = aggregate(raw, seeds)
    work_dir.mkdir(parents=True, exist_ok=True)
    write_csv(work_dir / "table5_raw.csv", raw)
    write_csv(work_dir / "table5_summary.csv", rows)
    lines = [
        "TABLE V. STATISTICAL STABILITY OF ATISDS ACROSS THREE DEFENSE SEEDS (%, MEAN ± SAMPLE STD)",
        "", "| Dataset | Attack | ACC ↑ | ASR ↓ | RA ↑ |", "| --- | --- | ---: | ---: | ---: |",
    ]
    for row in rows:
        cells = ["%.2f ± %.2f" % (row[key + "_mean_pct"], row[key + "_std_pct"]) for key in METRICS]
        lines.append("| %s | %s | %s |" % (row["dataset"], row["attack"], " | ".join(cells)))
    lines += ["", "Fixed attack checkpoint per dataset/attack; defense seeds: %s. Sample standard deviation uses ddof=1." % seeds]
    table = "\n".join(lines) + "\n"
    (work_dir / "table5.md").write_text(table, encoding="utf-8")
    print(table)
    print("Saved %d rows (%d runs) to %s" % (len(rows), len(raw), work_dir))


def main(argv=None):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "run", "collect"))
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--work_dir", default="analysis/output/table5_stability")
    parser.add_argument("--python", default=sys.executable, help="Python executable in the original experiment environment")
    parser.add_argument("--skip_existing", action="store_true")
    args = parser.parse_args(argv)
    try:
        config = load_manifest(resolve(args.manifest))
        work_dir = resolve(args.work_dir)
        jobs = build_jobs(config, work_dir, args.python)
        if args.action in ("plan", "run"):
            prepare(jobs, work_dir)
        if args.action == "run":
            run_jobs(jobs, args.skip_existing)
        if args.action in ("run", "collect"):
            collect(jobs, config["seeds"], work_dir)
    except (OSError, ValueError, KeyError, TypeError, subprocess.CalledProcessError) as exc:
        parser.exit(1, "Table V failed: %s\n" % exc)
    return 0


if __name__ == "__main__":
    sys.exit(main())
