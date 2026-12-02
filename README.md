# ATISDS

Code for **Backdoor Purification via Attack-Target Identification and Selective Direction Suppression**.

The complete defense implementation and entry point is `defense/atisds.py`, with public class `ATISDS` and default configuration `config/defense/atisds/config.yaml`. Run all commands from the repository root.

[中文使用说明](README_zh.md) · [Complete reproduction commands](docs/REPRODUCING.md)

## Installation

Use Linux, Python 3.8, and a CUDA GPU for the full experiments. The project environment used PyTorch 2.4.1 / torchvision 0.19.1 with CUDA 12.1 wheels. Install the appropriate PyTorch build for your machine before the remaining dependencies:

```bash
conda create -n atisds python=3.8 -y
conda activate atisds
python -m pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
```

Full training and SSBA resource preparation require a GPU. Download datasets and train attack models with the commands below.

## Download, train, purify

```bash
# Download only the datasets needed for the main 3 x 8 experiments.
python scripts/download_data.py --datasets cifar10 cifar100 tiny

# Inspect the plan; creates YAML/index/manifest files, trains nothing.
python scripts/paper.py plan --suite main

# Smallest complete research run: one attack and dataset (full training schedule).
python scripts/paper.py train --suite main --datasets cifar10 --attacks badnet --device cuda:0
python scripts/paper.py run --suite main --datasets cifar10 --attacks badnet --device cuda:0

# All 24 attack models, followed by all 24 ATISDS defenses.
# SSBA trains its own genuine encoder/decoder and must pass its quality gate.
python scripts/paper.py train --suite main --prepare_resources --device cuda:0
python scripts/paper.py run --suite main --device cuda:0
python scripts/paper.py report --suite main
```

Defaults: PreActResNet18, all-to-one target 0, poisoning ratio 10%, trusted clean **training** subset 5%, attack seed 0 and defense seed 0. ATISDS receives `target_label=-1` and must infer the target; the known attack target is used for attack generation and final scoring. Generated names, configs, trusted indices and plans are explicit in `analysis/output/paper/paper_v1/main/`.

One generated checkpoint is `record/badnet_cifar10_preactresnet18_seed0_paper_p100/attack_result.pt`; its default ATISDS output is `record/<result_file>/defense/tsid_v2/paper_v1_full_seed0/`. Keep the **entire attack record**, including poisoned image folders: `attack_result.pt` references those files.

For compatibility with saved experiments, `tsid_v2` remains the result storage name and `TSID-v3` the artifact format tag. New summaries also identify the method as `method_name: ATISDS`. `defense/htell_tsid_robust_target.py` forwards old commands to the ATISDS implementation.

Use a distinct `--attack_tag` when changing attack training settings and a distinct `--tag` for a different defense protocol. Existing incomplete outputs are preserved. `--train_epochs` is only for a smoke check and does not reproduce the paper's training schedule.

## Paper experiments

| Suite | Scope | Entry |
|---|---|---|
| Main purification | 3 datasets x 8 attacks | `scripts/paper.py --suite main` |
| Target localization | 4 datasets x 11 attacks | `scripts/targets.py` |
| Component ablations | CIFAR-10, 4 attacks, 6 variants | `scripts/paper.py --suite ablation` |
| Target clean accuracy | full clean test set; true attack target | `analysis/tacc_preservation.py` |
| Architecture transfer | CIFAR-10, 5 attacks x 5 models | `scripts/paper.py --suite architectures` |
| Clean-data ratio | CIFAR-10, 8 attacks, 1–5% | `scripts/paper.py --suite clean-ratio` |
| Poisoning ratio | CIFAR-10, 5 attacks, 1/5/10/15/20% | `scripts/paper.py --suite poison-rate` |
| Defense seed stability | 3 datasets x 5 attacks x seeds 0/1/2 | `scripts/paper.py --suite stability` |
| Matched 1% budget | CIFAR-10/CIFAR-100, 8 attacks | `scripts/paper.py --suite budget1` |

FT, ANP, NAD, NPD, ULRL, LMR, MCR and the PGBD prototype/PAV adapter are included. Their upstream/native settings and output formats are retained; the launcher shares the trusted index reservation. PGBD is explicitly a **known-target** comparator. ULRL's unordered candidate sets are scored as **unique-localization success**, not Top-1 accuracy.

SSBA may need longer encoder training if decoder validation fails. ReFool requires importing the official reflection archive. See the [reproduction guide](docs/REPRODUCING.md) for resource preparation, other experiments and output paths.
