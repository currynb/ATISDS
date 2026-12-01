# Reproducing the experiments

Run from the repository root after following the installation commands in the README. Download datasets and train the attack models below before running defenses. The default checkpoint names are generated automatically by `scripts/paper.py`.

## 1. Datasets and attack resources

```bash
python scripts/download_data.py --datasets cifar10 cifar100 tiny gtsrb
```

Expected counts: CIFAR-10/CIFAR-100 50,000 train / 10,000 test; Tiny-ImageNet 100,000 train / 10,000 labeled validation examples used as the benchmark test split; GTSRB 39,209 train / 12,630 test. Roots are `data/cifar10`, `data/cifar100`, `data/tiny/tiny-imagenet-200` and `data/gtsrb/{Train,Test}`. CIFAR uses torchvision's download/checksums; Tiny uses the original archive's MD5; the GTSRB importer verifies ZIP integrity and split counts. Network availability and provider availability are external requirements.

Small trigger patterns needed by BadNets, Blended, Adaptive-Blend, Adaptive-Patch and LF are retained under `resource/retrain44/static`. They are attack assets, not datasets or trained classifiers. SSBA and ReFool resources are created separately:

```bash
# Main training prepares SSBA's genuine encoder/decoder and replacement arrays.
python scripts/paper.py train --suite main --prepare_resources --ssba_epochs 20 --device cuda:0

# ReFool: obtain the selected R_adv archive from the official Resources link,
# then import the archive (do this before the 44-model localization training).
python scripts/prepare_reflections.py --archive /path/to/official_reflections.zip
```

Official reflection source: [ReFool Resources](https://github.com/DreamtaleCore/Refool). The upstream selected-reflection link requires an access key; this repository does not redistribute those images or bypass the download step. A provider-supplied direct ZIP URL can instead be passed with `--url`.

SSBA's decoder bit accuracy must reach the recorded 90% minimum. Twenty epochs are an initial resource setting, not a promise of passing. On failure, inspect `resource/retrain44/ssba/<dataset>_seed0_e20/manifest.json`. The included resume helper can refine a failed encoder without silently accepting bad resources:

```bash
# Example: same checkpoint namespace, dataset, model, poisoning rate and resource
# directory as the main generated plan. Omitting other attacks changes no models.
python analysis/retrain44_ssba_resume.py run \
  --datasets cifar10 --attacks ssba --model preactresnet18 \
  --seed 0 --pratio 0.1 --tag paper_p100 --ssba_epochs 20 \
  --prepare_resources --device cuda:0 --ssba_refine_epochs 20
```

Encoder refinement settings and quality measurements are saved with the resources.

## 2. Main purification: 3 x 8

```bash
python scripts/paper.py plan --suite main
python scripts/paper.py train --suite main --prepare_resources --device cuda:0
python scripts/paper.py run --suite main --device cuda:0
python scripts/paper.py report --suite main
```

The plan fixes an attack checkpoint per dataset/attack/model/poisoning rate and a shared trusted training index list per dataset/ratio/defense seed. Neither test images nor attack target labels are used to choose ATISDS directions or checkpoints. Default attack epochs are taken from the dataset prototype YAML: CIFAR-10/CIFAR-100 100, GTSRB 50, Tiny 200. InputAware and Blind retain their own native training procedure; Blind is not a fixed randomly sampled poison-fraction attack.

The generated `plan.json` records every case and the core source hash. `results.csv` reports ACC/ASR/RA in **percent** and marks missing runs explicitly. Native summary metrics are fractions; do not multiply a percent result a second time.

## 3. Main baseline comparisons

```bash
python scripts/baselines.py plan --methods ft anp nad npd ulrl lmr mcr pgbd
python scripts/baselines.py run --methods ft anp nad npd ulrl lmr mcr pgbd --device cuda:0
```

All methods receive the same trusted index reservation. Each adapter may split or cap that allowed pool according to its own protocol. LMR is the migrated author-provided implementation, using clean-only mask construction and a fixed 15+35 epoch schedule; test ASR does not switch its training stage. PGBD implements the prototype/PAV branch and is supplied known target 0, which must be identified as oracle information when reporting it. Its optional teacher/pseudo-label branch is not implemented here.

FT/MCR/ULRL/PGBD write tagged native subdirectories. ANP/NAD/NPD retain fixed `defense/<method>/` directories: the launcher refuses to overwrite an existing directory. For those methods a new `--tag` changes the config but not the native save directory; archive the previous method directory yourself or use separate attack records/checkouts for another protocol.

Use each method's native JSON or evaluation CSV/summary for its metrics. Preserve NPD's `plug_layer.pt` as well as the base classifier: omitting the learned polarizer is not NPD inference. The launcher uses the included baseline defaults. Fresh training with these defaults may differ from historical paper runs where individual settings are unavailable.

## 4. Target localization: 4 x 11

```bash
python scripts/paper.py plan --suite localization
python scripts/paper.py train --suite localization --prepare_resources --device cuda:0
python scripts/targets.py run --method atisds --device cuda:0
python scripts/targets.py run --method lmr --device cuda:0
python scripts/targets.py run --method ulrl --device cuda:0
python scripts/targets.py report --method atisds
```

The eight main attacks are extended with InputAware, ReFool and Blind, and GTSRB is added. The existing 24 checkpoint names are reused; only the missing models are trained. Target-only ATISDS runs its normal localization/refinement front end and stops before direction projection and recovery. LMR/ULRL also have target-only paths. The true target is read **after prediction**, only for scoring. Reports are `analysis/output/paper_targets/paper_targets_v1/<method>_{results,accuracy}.{json,csv}`. An incomplete dataset does not receive a full-dataset accuracy.

LMR and ATISDS yield single-target accuracy. ULRL returns up to two unordered candidates: a singleton matching the target is a unique-localization success; a set containing the target is a candidate-set hit. A two-element set is not a Top-1 prediction. The report preserves both outcomes in per-record rows.

Optional available HTell noise adapter:

```bash
python scripts/targets.py run --method htell_noise --device cuda:0
```

This explicitly sets `htell_feature_source=noise` and `validate_clean=false`. The local adapter's default is different. Its equivalence to the original historical HTell result in the paper is **unverified**, so report it as an adapter experiment rather than a recovered original baseline.

## 5. Component ablation

```bash
python scripts/paper.py train --suite ablation --prepare_resources --device cuda:0
python scripts/paper.py run --suite ablation --device cuda:0
```

CIFAR-10 x BadNets/LF/SSBA/WaNet, with six variants. `no_reference` sets semantic rank to zero. `no_reentry` disables recovery direction losses and hard re-projection. `no_direction` disables **both initial selective projection and recovery direction constraints**, while keeping proxy construction and recovery. Disabling only initial soft projection is a separate control and must not be mislabeled as recovery-only.

## 6. Target-class clean accuracy (TACC)

Run the full 24 main defenses first. Reuse their saved artifacts to generate the missing no-reference controls with paired indices/probes/settings:

```bash
python analysis/tacc_preservation.py run-controls \
  --record_list analysis/output/paper/paper_v1/main/records.json \
  --full_run paper_v1_full_seed0 --no_reference_run paper_tacc_no_reference_seed0 \
  --methods no_reference --seed 0 --device cuda:0 \
  --output_dir analysis/output/paper_tacc

python analysis/tacc_preservation.py evaluate \
  --record_list analysis/output/paper/paper_v1/main/records.json \
  --full_run paper_v1_full_seed0 --no_reference_run paper_tacc_no_reference_seed0 \
  --methods no_defense no_reference atisds --seed 0 --device cuda:0 \
  --dataset_path ./data --output_dir analysis/output/paper_tacc
```

TACC uses **all clean test examples whose true label equals the true attack target**, rather than the automatically localized target. Evaluation trains nothing; the preceding control command does run recovery to obtain a missing model. Paired means require all methods for the same attacks. Hard projection remains an optional diagnostic in the legacy helper; it is not a row in the final paper's target-preservation table.

## 7. Architecture, ratios and stability

For each suite, run `plan`, `train`, `run`, then `report` using the same arguments. Attack models shared with earlier suites are reused after provenance checks.

```bash
python scripts/paper.py plan --suite architectures
python scripts/paper.py plan --suite clean-ratio
python scripts/paper.py plan --suite poison-rate
python scripts/paper.py plan --suite stability
python scripts/paper.py plan --suite budget1
```

| Suite | Exact generated scope |
|---|---|
| architectures | CIFAR-10 x BadNets/Blended/WaNet/BPP/SSBA x PreActResNet18/VGG16/MobileNetV3-Large/ResNet34/ResNet18 |
| clean-ratio | CIFAR-10 x 8 main attacks x 1/2/3/4/5% trusted clean train data |
| poison-rate | CIFAR-10 x BadNets/Blended/WaNet/BPP/SSBA x 1/5/10/15/20% poison |
| stability | 3 main datasets x Adaptive-Patch/BadNets/Blended/SSBA/WaNet x defense seeds 0/1/2 |
| budget1 | CIFAR-10/CIFAR-100 x 8 main attacks x 1% trusted clean train data |

Stability fixes the attack checkpoint at seed 0 and varies purification randomness, including the trusted subset. `stability_mean_std.csv` uses the **sample standard deviation (ddof=1)**; all three distinct seeds are required. It does not measure attack-training variability.

Matched LMR at 1% uses the generated budget1 record list and its own ratio set to 0.01:

```bash
python scripts/baselines.py run --methods lmr \
  --records analysis/output/paper/paper_v1/budget1/records.json \
  --ratio 0.01 --tag paper_budget1_lmr_v1 --device cuda:0
```

After reporting a sensitivity suite, generate plots from its measured CSV-equivalent JSON:

```bash
python scripts/plot_results.py --suite clean-ratio
python scripts/plot_results.py --suite poison-rate
```

## 8. t-SNE

```bash
python scripts/plot_tsne.py \
  --result_file badnet_cifar10_preactresnet18_seed0_paper_p100 \
  --run_name paper_v1_full_seed0 --device cuda:0
```

The offline plotting helper uses the same 1,795 clean / 200 triggered examples in both panels, extracts the final classifier input, and saves sample identities and checkpoint hashes. Embeddings are fitted separately and their coordinates are not directly comparable across panels. Resampling and new t-SNE fits produce a new figure. No model selection uses this plot.

## 9. Existing checkpoints and interrupted runs

Native method entry points remain available. To evaluate existing historical names, provide your own dataset-to-record JSON to the baseline/target/TACC helpers. Validate dataset/model metadata and retain referenced poisoned image files. Never rename CIFAR-10 SSBA to CIFAR-100 SSBA to satisfy a missing path.

Use a new `--attack_tag` for altered attack schedules/resources and a new `--tag` for changed defense settings. The scripts preserve incompatible or incomplete outputs instead of replacing them. A run is complete only when its native checkpoint/summary/artifact and protocol checks pass; do not count a directory alone as a finished experiment.
