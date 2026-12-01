# LMR

LMR is a script-based research repository for two-stage backdoor analysis:

1. localize the suspicious backdoor target label with a lightweight script
2. run LMR purification to suppress the backdoor while preserving clean accuracy

This repository was extracted and cleaned from a larger private workspace, so the code is shareable, but some datasets and checkpoints still need to be prepared locally before running.

## Overview

Recommended workflow:

1. prepare the Python environment
2. prepare datasets and checkpoints
3. run `LMR_backdoor_localization.py`
4. read the suspicious target label from the output
5. update `lmr_defense/config.py`
6. run `LMR.py`


## Figures

### 1. LMR framework

This figure summarizes the overall LMR purification pipeline: identify the suspicious backdoor target, construct pruning and masking operations, and perform the two-stage purification process.

![LMR framework](fig/LMR_fram.png)

Files:

- `fig/LMR_fram.png`
- `fig/LMR_fram.pdf`

### 2. Attack examples

This figure shows representative attack-related examples used to illustrate the backdoor setting and trigger behavior at the example level.

![Attack examples](fig/attack_examples.png)

Files:

- `fig/attack_examples.png`
- `fig/attack_examples.pdf`

### 3. Backdoor examples

This figure shows additional backdoor-related examples for visual understanding of poisoned or triggered inputs and the experimental setting.

![Backdoor examples](fig/backdoor_examples.png)

Files:

- `fig/backdoor_examples.png`
- `fig/backdoor_examples.pdf`

## Environment Requirements

This repository was aligned to the current `base` environment on this machine:

- Python `3.13.5`
- CUDA available: `True`
- CUDA version used by PyTorch: `11.8`
- visible GPUs: `4`
- `torch 2.7.1+cu118`
- `torchvision 0.22.1+cu118`
- `numpy 2.1.3`
- `Pillow 11.1.0`
- `matplotlib 3.10.0`
- `timm` available


### Create a conda environment

```bash
cd /data/zgyang/LMR
conda create -n lmr python=3.13 -y
conda activate lmr
pip install --upgrade pip
pip install --index-url https://download.pytorch.org/whl/cu118 torch==2.7.1 torchvision==0.22.1
pip install -r requirements.txt
```

## Prepare Data and Checkpoints

This repository does not include large datasets or large private checkpoint collections.

Before running the scripts, make sure the paths used in the config files actually exist on your machine.

The most important paths are:

- `DATA_ROOT`
- `CKPT_PATH`
- `SAVE_DIR`

For the current LMR purification pipeline, edit:

- `lmr_defense/config.py`

Typical fields to check:

- `DATA_ROOT="/data/zgyang/My_code/data"`
- `CKPT_PATH="/data/zgyang/My_code/pic/badnets_resnet18_cifar10/best_asr.pth"`
- `TARGET_LABEL=1`
- `PATCH_SIZE=3`
- `SAVE_DIR="global_unlearn_no_trigger_badnets_resnet_cifar10_out"`

If your local directory structure is different, update these values before running anything.

You can also use `dependency_inventory.txt` as a checklist for missing local resources.

## Quick Start

Minimal end-to-end workflow:

```bash
cd /data/zgyang/LMR
python LMR_backdoor_localization.py
# read the suspicious target label from the output
# edit lmr_defense/config.py and set TARGET_LABEL and CKPT_PATH
python LMR.py
```

## Step-by-Step Execution Guide

### Step 1: Enter the repository

```bash
cd /data/zgyang/LMR
```

### Step 2: Run backdoor localization first

Primary command:

```bash
python LMR_backdoor_localization.py
```
- LMR purification needs a target label
- the localization script gives you a low-cost way to estimate that target before purification

### Step 3: Run LMR purification

Command:

```bash
python LMR.py
```

This will:

- load the backdoored checkpoint
- evaluate clean accuracy and triggered behavior
- build pruning masks
- generate theory figures
- run the two-phase purification procedure
- save final outputs to `SAVE_DIR`

### Step 4: Check outputs

Outputs are written to the folder defined by `SAVE_DIR`.

Typical files include:

- `last.pth`
- `best_clean_weights.pth`
- `best_asr_weights.pth`
- `weights_only.pth`
- `per_class_clean_curves.png`
- `per_class_trig_curves.png`
- `per_class_curves.npz`
- multiple theory plot folders such as `theory_epoch_000/`