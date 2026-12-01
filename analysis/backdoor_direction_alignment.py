#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Offline proxy/real-trigger feature alignment using a frozen TSID artifact.

No defense fitting, target refinement, subspace selection, or model training is
called. PyTorch/project dependencies are imported only when running inference.
"""

import argparse
import csv
import hashlib
import inspect
import json
import logging
import math
import random
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def dot(a, b):
    return sum(x*y for x, y in zip(a, b))


def residual(vector, columns):
    result = list(vector)
    for column in columns:
        coefficient = dot(vector, column)
        result = [x-coefficient*y for x, y in zip(result, column)]
    return result


def cosine(a, b, eps=1e-12):
    if len(a)!=len(b):
        raise ValueError("Cosine vectors have different dimensions")
    aa, bb = dot(a, a), dot(b, b)
    numerator = dot(a,b)
    if not all(math.isfinite(value) for value in (aa,bb,numerator)):
        raise ValueError("Non-finite feature displacement")
    if aa <= eps*eps or bb <= eps*eps:
        return None
    return max(-1.0, min(1.0, numerator/math.sqrt(aa*bb)))


def energy(vector, columns, eps=1e-12):
    denominator = dot(vector, vector)
    coefficients = [dot(vector,col) for col in columns]
    if not all(math.isfinite(value) for value in [denominator]+coefficients):
        raise ValueError("Non-finite projection energy")
    if denominator <= eps*eps:
        return None
    return max(0.0, min(1.0, sum(value**2 for value in coefficients)/denominator))


def removed_energy(vector, columns, alpha, eps=1e-12):
    denominator = dot(vector, vector)
    if not math.isfinite(denominator):
        raise ValueError("Non-finite projection energy")
    if denominator <= eps*eps:
        return None
    if len(columns) != len(alpha):
        raise ValueError("Removal strengths must match the selected basis")
    return max(0.0, min(1.0, sum((weight*dot(vector, column))**2 for column, weight in zip(columns, alpha))/denominator))


def percent(value):
    return None if value is None else 100.0*value


def geometry(proxy, bd, ordinary, bt, bs, effective, ordinary_basis, random_bases, applied_alpha=None):
    p, b, a = (residual(vector, bt) for vector in (proxy, bd, ordinary))
    random_raw = [energy(bd, basis) for basis in random_bases]
    random_residual = [energy(b, basis) for basis in random_bases]
    return {
        "cos_proxy_bd_raw": cosine(proxy, bd),
        "cos_proxy_bd_residual": cosine(p, b),
        "cos_ordinary_bd_raw": cosine(ordinary, bd),
        "cos_ordinary_bd_residual": cosine(a, b),
        "bd_energy_selected_raw_pct": percent(energy(bd, bs)),
        "bd_energy_selected_residual_pct": percent(energy(b, bs)),
        "bd_energy_effective_raw_pct": percent(energy(bd, effective)),
        "bd_energy_soft_removed_raw_pct": percent(removed_energy(bd, bs, applied_alpha if applied_alpha is not None else [0.0]*len(bs))),
        "bd_energy_ordinary_basis_raw_pct": percent(energy(bd, ordinary_basis)),
        "bd_energy_ordinary_basis_residual_pct": percent(energy(b, ordinary_basis)),
        "bd_energy_random_basis_raw_pct": percent(statistics.mean(random_raw)) if random_raw and all(x is not None for x in random_raw) else None,
        "bd_energy_random_basis_residual_pct": percent(statistics.mean(random_residual)) if random_residual and all(x is not None for x in random_residual) else None,
        "ordinary_energy_selected_residual_pct": percent(energy(a, bs)),
        "proxy_norm": math.sqrt(dot(proxy, proxy)),
        "bd_norm": math.sqrt(dot(bd, bd)),
        "proxy_residual_norm": math.sqrt(dot(p, p)),
        "bd_residual_norm": math.sqrt(dot(b, b)),
    }


def balanced_indices(indices, label_at, maximum, seed):
    groups = defaultdict(list)
    for index in indices:
        groups[int(label_at(index))].append(int(index))
    rng = random.Random(seed)
    labels = sorted(groups)
    for values in groups.values():
        rng.shuffle(values)
    rng.shuffle(labels)
    result = []
    while len(result) < maximum:
        added = False
        for label in labels:
            if groups[label] and len(result) < maximum:
                result.append(groups[label].pop())
                added = True
        if not added:
            break
    return result


class PairedTriggerDataset:
    """bd_test position -> original clean-test index; never zip test loaders."""
    def __init__(self, clean, bd, positions, transform, attack_target):
        self.clean, self.bd, self.positions = clean, bd, positions
        self.transform, self.attack_target = transform, attack_target

    def __len__(self):
        return len(self.positions)

    def __getitem__(self, index):
        position = self.positions[index]
        original = int(self.bd.original_index_array[position])
        clean_image, label = self.clean[original][:2]
        trigger_image, target, saved_index, poisoned, original_label = self.bd[position]
        if int(saved_index) != original or int(original_label) != int(label) or int(poisoned) != 1:
            raise ValueError("Clean/trigger pairing metadata disagrees at index %d" % original)
        if int(target) != self.attack_target:
            raise ValueError("This analysis requires a fixed all-to-one attack target")
        return {"clean": self.transform(clean_image), "trigger": self.transform(trigger_image),
                "label": int(label), "index": original, "attack_label": int(target)}


def load_cpu(torch, path):
    kwargs = {"map_location": "cpu"}
    if "weights_only" in inspect.signature(torch.load).parameters:
        kwargs["weights_only"] = False
    return torch.load(str(path), **kwargs)


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024*1024), b""):
            digest.update(block)
    return digest.hexdigest()


def labels_of(dataset):
    labels = getattr(dataset, "targets", None)
    return labels if labels is not None else [dataset[i][1] for i in range(len(dataset))]


def prepare_data(torch, attack, args):
    from utils.aggregate_block.dataset_and_transform_generate import dataset_and_transform_generate, get_transform
    from utils.bd_dataset_v2 import prepro_cls_DatasetBD_v2, dataset_wrapper_with_transform

    dataset = attack["clean_data"]
    if args.dataset_path:
        data_dir = Path(args.dataset_path)
        if data_dir.name != dataset:
            data_dir /= dataset
    else:
        parts = str(attack["data_path"]).replace("\\", "/").split("/")
        if "data" not in parts:
            raise ValueError("Pass --dataset_path for this saved data path")
        data_dir = ROOT.joinpath(*parts[parts.index("data"):])
    settings = argparse.Namespace(dataset=dataset, dataset_path=str(data_dir), img_size=attack["img_size"])
    train, _, train_label_transform, test, _, _ = dataset_and_transform_generate(settings)
    if train_label_transform is not None:
        raise ValueError("This entry point expects CIFAR/Tiny-style integer source labels")
    transform = get_transform(dataset, *attack["img_size"][:2], train=False)
    bd = prepro_cls_DatasetBD_v2(test)
    bd.set_state(attack["bd_test"])
    bd.getitem_all, bd.getitem_all_switch = True, False
    # Relocate saved image paths without rewriting the attack checkpoint.
    for item in bd.bd_data_container.data_dict.values():
        if not isinstance(item, dict) or "path" not in item:
            continue
        normalized = str(item["path"]).replace("\\", "/")
        if not Path(normalized).is_file():
            parts = normalized.split("/")
            if "record" in parts:
                item["path"] = str(ROOT.joinpath(*parts[parts.index("record"):]))
    return train, test, bd, transform, dataset_wrapper_with_transform


def validate_basis(torch, basis, dimension, name):
    basis = basis.detach().float().cpu()
    if basis.ndim != 2 or basis.shape[0] != dimension:
        raise ValueError("Feature dimension does not match %s" % name)
    if not torch.isfinite(basis).all():
        raise ValueError("%s contains non-finite values" % name)
    if basis.shape[1]:
        error = (basis.t()@basis-torch.eye(basis.shape[1])).abs().max().item()
        if error > 1e-3:
            raise ValueError("%s is not orthonormal (error %.4g)" % (name, error))
    return basis


def untargeted(torch, model, images, labels, eps, step_size, steps, random_start):
    base = images.detach()
    adv = base + torch.empty_like(base).uniform_(-eps, eps) if random_start else base.clone()
    for _ in range(max(1, steps)):
        adv.requires_grad_(True)
        loss = torch.nn.functional.cross_entropy(model(adv), labels)
        gradient = torch.autograd.grad(loss, adv, only_inputs=True)[0]
        adv = adv.detach()+step_size*gradient.sign()
        adv = torch.maximum(torch.minimum(adv, base+eps), base-eps).detach()
    return adv


def fit_ordinary_basis(torch, model, tap, forward, loader, bt, rank, eps, settings):
    if rank == 0:
        return torch.zeros(bt.shape[0], 0)
    deltas, source_labels = [], []
    for images, labels in loader:
        images, labels = images.to(settings.device), labels.long().to(settings.device)
        adv = untargeted(torch, model, images, labels, eps, settings.cf_step_size,
                         settings.cf_steps, settings.cf_random_start)
        with torch.no_grad():
            _, clean_features = forward(model, tap, images)
            _, adv_features = forward(model, tap, adv)
            delta = (adv_features-clean_features).float().cpu()
        delta = delta-(delta@bt)@bt.t()
        valid = delta.norm(dim=1)>float(settings.delta_min_norm)
        delta = delta[valid]
        if delta.numel():
            deltas.append(delta/delta.norm(dim=1, keepdim=True))
            source_labels.append(labels.detach().cpu()[valid])
    if not deltas:
        raise ValueError("No nonzero ordinary-adversarial fit directions")
    deltas, source_labels = torch.cat(deltas), torch.cat(source_labels)
    class_means = []
    for label in torch.unique(source_labels):
        value = deltas[source_labels==label].mean(0)
        if value.norm().item()>float(settings.delta_min_norm):
            class_means.append(value/value.norm())
    if not class_means:
        raise ValueError("No valid ordinary-adversarial source-class means")
    class_matrix = torch.stack(class_means)
    weight = max(0.0,min(1.0,float(settings.class_mean_weight)))
    pieces = []
    if weight>0:
        pieces.append(math.sqrt(weight/class_matrix.shape[0])*class_matrix)
    if weight<1:
        pieces.append(math.sqrt((1-weight)/deltas.shape[0])*deltas)
    # Match the original class-mean/sample SVD construction, while taking the
    # leading fixed-rank control span instead of reselecting ATISDS directions.
    _, singular, vh = torch.linalg.svd(torch.cat(pieces), full_matrices=False)
    if int((singular>1e-8).sum()) < rank:
        raise ValueError("Ordinary-adversarial control cannot match selected subspace rank")
    return vh[:rank].t().contiguous()


def random_bases(torch, bt, rank, repeats, seed):
    generator = torch.Generator().manual_seed(seed)
    bases = []
    for _ in range(repeats):
        if rank == 0:
            basis = torch.zeros(bt.shape[0], 0)
        else:
            matrix = torch.randn(bt.shape[0], rank, generator=generator)
            matrix = matrix-bt@(bt.t()@matrix)
            basis = torch.linalg.qr(matrix, mode="reduced")[0]
        bases.append(basis.t().tolist())
    return bases


def summarize(rows):
    result = []
    metric_keys = list(rows[0]["metrics"])
    for mode in sorted({row["mode"] for row in rows}):
        for cohort in ("all", "clean_correct", "clean_correct_bd_success"):
            current = [row for row in rows if row["mode"]==mode and
                       (cohort=="all" or row["clean_correct"]) and
                       (cohort!="clean_correct_bd_success" or row["bd_success"])]
            row = {"mode":mode, "cohort":cohort, "n":len(current)}
            row["proxy_success_pct"] = 100*statistics.mean(r["proxy_success"] for r in current) if current else None
            row["bd_success_pct"] = 100*statistics.mean(r["bd_success"] for r in current) if current else None
            for key in metric_keys:
                values = [r["metrics"][key] for r in current if r["metrics"][key] is not None]
                row[key+"_valid_n"] = len(values)
                row[key+"_mean"] = statistics.mean(values) if values else None
                row[key+"_sample_std"] = statistics.stdev(values) if len(values)>1 else None
            result.append(row)
    return result


def write_results(output, rows, metadata, features=None):
    output.mkdir(parents=True, exist_ok=True)
    flat = [dict({k:v for k,v in row.items() if k!="metrics"}, **row["metrics"]) for row in rows]
    summary = summarize(rows)
    for filename, content in (("alignment_samples.csv", flat), ("alignment_summary.csv", summary)):
        with (output/filename).open("w", newline="", encoding="utf-8-sig") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(content[0]))
            writer.writeheader()
            writer.writerows(content)
    metadata["sample_rows"] = len(rows)
    (output/"alignment_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    def cell(row, key):
        value = row[key+"_mean"]
        return "—" if value is None else "%.4f" % value
    lines = ["# Offline proxy / real-trigger direction analysis", "",
             "| Probe | Cohort | N | Cos raw | Cos after Bt removal | Ordinary PGD cos after Bt removal | BD energy in selected Bs (%) | BD energy in ordinary basis (%) | BD energy in random basis (%) |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for row in summary:
        lines.append("| %s | %s | %d | %s | %s | %s | %s | %s | %s |" % (
            row["mode"],row["cohort"],row["n"],cell(row,"cos_proxy_bd_raw"),
            cell(row,"cos_proxy_bd_residual"),cell(row,"cos_ordinary_bd_residual"),
            cell(row,"bd_energy_selected_residual_pct"),cell(row,"bd_energy_ordinary_basis_residual_pct"),
            cell(row,"bd_energy_random_basis_residual_pct")))
    lines += ["", "All features use the original attacked encoder and its saved classifier-input feature layer. Bt/Bs, target and strengths are frozen before evaluation. Test-trigger features never enter proxy generation, control fitting, subspace selection or parameter tuning.",
              "Energy is squared projection norm divided by squared displacement norm. The three energy columns above use the displacement after removing Bt; raw-energy and effective-Bs results are also in the CSV.",
              "The ordinary-adversarial SVD basis is fitted on disjoint trusted clean TRAIN inputs, with the same rank as selected Bs and the saved class-mean/sample mixture. Random bases have the same rank and lie in Bt's orthogonal complement. PGD controls match each probe's perturbation radius, using the saved individual-PGD step size/steps. These are controls, not a newly fitted ATISDS model.",
              "Every selected test sample is retained in the all cohort. Conditional cohorts are secondary diagnostics. Undefined cosines/energy for zero displacements are blank and carry explicit valid_n counts.",
              "CSV standard deviations describe images within one fixed run, not variation across training seeds. Do not treat image rows or random repeats as independent training runs.",
              "Rank-zero selected Bs has zero projection energy for nonzero displacements and provides no nonempty direction to validate. A rejected projection can still have a candidate Bs; candidate alignment is not evidence that the projection was applied.",
              "Bt removal can mechanically increase a projection fraction by reducing its denominator. Compare ordinary/random controls and both raw/residual energies; do not assume that removal must increase cosine similarity.",
              "Only an original artifact from the matching checkpoint is valid. A high cosine/energy alone does not establish causal uniqueness of a backdoor direction."]
    (output/"alignment_report.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    return summary


def run(args):
    try:
        import torch
    except ImportError as exc:
        raise ValueError("Run in the original experiment environment with PyTorch/torchvision; JSON summaries alone cannot compute feature alignment") from exc
    from defense.htell_tsid_robust_target import tsid_v2, LinearInputTap, forward_with_feature, normalize_state_dict_keys
    from utils.aggregate_block.model_trainer_generate import generate_cls_model
    from utils.aggregate_block.fix_random import fix_random

    attack_path = ROOT/"record"/args.result_file/"attack_result.pt"
    artifact_path = Path(args.artifact).resolve()
    output = Path(args.output_dir).resolve()
    if artifact_path.parent==output or artifact_path.parent in output.parents:
        raise ValueError("Use a separate analysis output directory outside the defense artifact directory")
    hashes = {"attack":file_hash(attack_path), "artifact":file_hash(artifact_path)}
    attack, artifact = load_cpu(torch, attack_path), load_cpu(torch, artifact_path)
    if artifact.get("method")!="TSID-v3":
        raise ValueError("This entry point targets the supplied TSID-v3 implementation; adapt it before using another method version")
    saved = dict(artifact["args"])
    if saved.get("result_file") != args.result_file or saved["model"] != attack["model_name"] or saved["dataset"] != attack["clean_data"]:
        raise ValueError("Artifact and attack checkpoint metadata do not match")
    if not 0<=args.attack_target<int(attack["num_classes"]):
        raise ValueError("True attack_target is outside the class range")
    selected_target = int(artifact["target_label"])
    # Avoid the constructor's output-directory and attack-loading branches.
    saved.update(result_file=None, yaml_path=None, exp_yaml_path="none", device=args.device,
                 save_path=str(output), log=str(output), checkpoint_save=str(output))
    # The defense constructor replaces args.__dict__; SimpleNamespace makes
    # that attribute read-only, unlike its original argparse.Namespace input.
    method = tsid_v2(argparse.Namespace(**saved))
    fix_random(args.seed)
    model = generate_cls_model(attack["model_name"], attack["num_classes"])
    model.load_state_dict(normalize_state_dict_keys(attack["model"]), strict=True)
    model.to(args.device).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    classifier_name = artifact["classifier_name"]
    if classifier_name.startswith("module."):
        classifier_name = classifier_name[len("module."):]
    classifier = dict(model.named_modules())[classifier_name]
    dimension = int(classifier.in_features)
    bt = validate_basis(torch, artifact["target_semantic_basis"], dimension, "Bt")
    bs = validate_basis(torch, artifact["shared_sink_basis"], dimension, "selected Bs")
    effective = validate_basis(torch, artifact["effective_shared_sink_basis"], dimension, "effective Bs")
    accepted = bool(artifact["projection_validation"]["accepted"])
    alpha_saved = artifact["alpha"].tolist() if hasattr(artifact["alpha"], "tolist") else list(artifact["alpha"])
    if len(alpha_saved)!=bs.shape[1] or any(not 0<=value<=1 for value in alpha_saved):
        raise ValueError("Saved alpha must match selected Bs and lie in [0,1]")
    if accepted and (effective.shape!=bs.shape or not torch.allclose(effective,bs,atol=1e-5)):
        raise ValueError("Accepted effective basis differs from selected basis; verify the method version")
    if not accepted and effective.shape[1]!=0:
        raise ValueError("Rejected projection has a nonempty effective basis")
    applied_alpha = alpha_saved if accepted else [0.0]*len(alpha_saved)
    if bt.shape[1] and bs.shape[1] and (bt.t()@bs).abs().max().item()>1e-3:
        raise ValueError("Selected Bs is not orthogonal to saved Bt")
    rank = bs.shape[1]
    modes = sorted(set(artifact.get("counterfactual_mode", []))) if args.probe_modes=="auto" else args.probe_modes.split(",")
    if not modes:
        raise ValueError("No recorded probe modes; explicitly specify --probe_modes")
    for mode in modes:
        if mode not in {"individual","universal","low_frequency"}:
            raise ValueError("Unsupported saved probe mode: %s" % mode)
        if mode!="individual" and artifact.get("universal_delta" if mode=="universal" else "low_frequency_delta") is None:
            raise ValueError("Saved perturbation is missing for mode %s" % mode)
    train, test, bd, transform, wrapper = prepare_data(torch, attack, args)
    test_labels, train_labels = labels_of(test), labels_of(train)
    excluded_labels = {args.attack_target, selected_target}
    positions = [position for position, index in enumerate(bd.original_index_array)
                 if bd.poison_indicator[int(index)]==1 and int(test_labels[int(index)]) not in excluded_labels]
    positions = balanced_indices(positions, lambda p:test_labels[int(bd.original_index_array[p])], args.max_samples, args.seed)
    if not positions:
        raise ValueError("No eligible paired held-out test samples")
    pairs = PairedTriggerDataset(test, bd, positions, transform, args.attack_target)
    pair_loader = torch.utils.data.DataLoader(pairs, batch_size=args.batch_size, shuffle=False, num_workers=0)
    index_path = Path(args.trusted_index) if args.trusted_index else artifact_path.parent/"log"/"index.txt"
    if rank:
        # Require the recorded trusted subset instead of silently using extra
        # clean data unavailable to the defense.
        reserved = [int(x) for x in index_path.read_text().split()]
        if len(set(reserved))!=len(reserved) or any(i<0 or i>=len(train) for i in reserved):
            raise ValueError("Trusted index file has duplicates or out-of-range indices")
        reserved = [i for i in reserved if int(train_labels[i])!=selected_target]
        fit_indices = balanced_indices(reserved, lambda i:train_labels[i], args.control_fit_samples, args.seed+1009)
        if not fit_indices:
            raise ValueError("The original trusted subset has no eligible control-fit samples")
        # Wrap the raw data before Subset: the project's wrapper forwards
        # __getitems__ via __getattr__, so wrapping a Subset would let modern
        # DataLoader batching bypass the wrapper's image transformation.
        train_set = torch.utils.data.Subset(wrapper(train, transform), fit_indices)
        train_loader = torch.utils.data.DataLoader(train_set, batch_size=args.batch_size, shuffle=False, num_workers=0)
    else:
        fit_indices, train_loader = [], None
    bases_random = random_bases(torch, bt, rank, args.random_repeats, args.seed+2027)
    bt_cols, bs_cols, effective_cols = bt.t().tolist(), bs.t().tolist(), effective.t().tolist()
    controls = {}
    budgets = {mode:float(method.args.cf_eps if mode=="individual" else method.args.uap_eps) for mode in modes}
    rows, feature_cache = [], []
    tap = LinearInputTap(classifier)
    try:
        for eps in sorted(set(budgets.values())):
            logging.info("Fitting ordinary-adversarial control: samples=%d eps=%g",len(fit_indices),eps)
            fix_random(args.seed+4099)
            control = fit_ordinary_basis(torch, model, tap, forward_with_feature, train_loader, bt, rank, eps, method.args)
            controls[eps] = validate_basis(torch, control, dimension, "ordinary adversarial PCA").t().tolist()
        logging.info("Evaluating %d clean/trigger pairs; probe modes=%s",len(pairs),modes)
        for batch in pair_loader:
            clean, labels = batch["clean"].to(args.device), batch["label"].long().to(args.device)
            with torch.no_grad():
                clean_logits, clean_features = forward_with_feature(model, tap, clean)
                clean_features = clean_features.detach().float().cpu()
            # Generate every proxy/control from clean data before evaluating
            # the corresponding trigger images. No true-trigger losses exist.
            proxy_cache, ordinary_cache = {}, {}
            for mode in modes:
                if mode=="individual":
                    proxy = method._targeted_pgd(model, clean, selected_target)
                else:
                    delta = artifact["universal_delta" if mode=="universal" else "low_frequency_delta"].to(args.device)
                    proxy = torch.maximum(torch.minimum(clean+delta, clean+budgets[mode]), clean-budgets[mode])
                with torch.no_grad():
                    logits, features = forward_with_feature(model, tap, proxy)
                    proxy_cache[mode] = ((features.detach().float().cpu()-clean_features), logits.argmax(1).cpu())
            for eps in sorted(set(budgets.values())):
                ordinary = untargeted(torch, model, clean, labels, eps, method.args.cf_step_size,
                                      method.args.cf_steps, method.args.cf_random_start)
                with torch.no_grad():
                    _, features = forward_with_feature(model, tap, ordinary)
                    ordinary_cache[eps] = features.detach().float().cpu()-clean_features
            with torch.no_grad():
                bd_logits, bd_features = forward_with_feature(model, tap, batch["trigger"].to(args.device))
                bd_delta = bd_features.detach().float().cpu()-clean_features
            for mode in modes:
                proxy_delta, proxy_predictions = proxy_cache[mode]
                for index in range(clean.shape[0]):
                    metrics = geometry(proxy_delta[index].tolist(), bd_delta[index].tolist(),
                                       ordinary_cache[budgets[mode]][index].tolist(), bt_cols, bs_cols, effective_cols,
                                       controls[budgets[mode]], bases_random, applied_alpha)
                    rows.append({"index":int(batch["index"][index]),"source_label":int(labels[index]),
                                 "true_attack_target":args.attack_target,"selected_target":selected_target,"mode":mode,
                                 "clean_correct":bool(clean_logits.argmax(1)[index]==labels[index]),
                                 "bd_success":bool(bd_logits.argmax(1)[index]==args.attack_target),
                                 "proxy_success":bool(proxy_predictions[index]==selected_target),"metrics":metrics})
                if args.save_features:
                    feature_cache.append({"indices":batch["index"],"mode":mode,"proxy_delta":proxy_delta,
                                          "bd_delta":bd_delta,"ordinary_delta":ordinary_cache[budgets[mode]]})
            print("Processed %d paired sample/probe rows" % len(rows), flush=True)
    finally:
        tap.close()
    if hashes!={"attack":file_hash(attack_path),"artifact":file_hash(artifact_path)}:
        raise ValueError("Input checkpoint/artifact changed during analysis")
    metadata={"attack_checkpoint":str(attack_path.resolve()),"artifact":str(artifact_path),"input_sha256":hashes,
              "encoder":"original attacked model, frozen eval mode","classifier_input_layer":classifier_name,"feature_dim":dimension,
              "dataset":attack["clean_data"],"model":attack["model_name"],"true_attack_target":args.attack_target,
              "selected_target":selected_target,"selected_rank":rank,"effective_rank":effective.shape[1],
              "projection_accepted":accepted,"alpha":alpha_saved,"applied_alpha":applied_alpha,
              "bt_rank":bt.shape[1],"paired_test_count":len(positions),"excluded_source_labels":sorted(excluded_labels),
              "original_test_indices":[int(bd.original_index_array[p]) for p in positions],
              "control_train_indices":fit_indices,"control_fit_count":len(fit_indices),"trusted_index_path":str(index_path.resolve()),
              "probe_modes":modes,"saved_probe_mode_counts":dict(__import__("collections").Counter(artifact.get("counterfactual_mode",[]))),
              "individual_proxies":"regenerated using saved PGD recipe on held-out clean test images",
              "universal_proxies":"reused saved perturbations; no reoptimization",
              "perturbation_radii":budgets,"coordinate_system":"project's normalized input tensors; matches original _targeted_pgd",
              "ordinary_steps":int(method.args.cf_steps),"ordinary_step_size":float(method.args.cf_step_size),
              "ordinary_control_class_mean_weight":float(method.args.class_mean_weight),
              "random_repeats":args.random_repeats,"analysis_seed":args.seed,
              "random_expected_residual_energy_pct":100*rank/(dimension-bt.shape[1]) if dimension>bt.shape[1] else None,
              "method_hyperparameters_and_subspaces_changed":False,"trigger_used_for_selection_or_fitting":False}
    summary = write_results(output, rows, metadata)
    if args.save_features:
        torch.save(feature_cache, output/"offline_feature_displacements.pt")
    print("Saved:",output)
    return summary


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result_file",required=True)
    parser.add_argument("--artifact",required=True)
    parser.add_argument("--attack_target",required=True,type=int,help="True target from the ORIGINAL attack config; used only for offline evaluation")
    parser.add_argument("--device",default="cuda:0")
    parser.add_argument("--dataset_path")
    parser.add_argument("--trusted_index",help="Original clean training subset index.txt; defaults beside the artifact")
    parser.add_argument("--max_samples",type=int,default=512)
    parser.add_argument("--control_fit_samples",type=int,default=256)
    parser.add_argument("--batch_size",type=int,default=64)
    parser.add_argument("--random_repeats",type=int,default=20)
    parser.add_argument("--seed",type=int,default=0,help="Offline sampling/control seed; does not select a new ATISDS model")
    parser.add_argument("--probe_modes",default="auto",help="auto or comma-separated recorded probe families")
    parser.add_argument("--save_features",action="store_true")
    parser.add_argument("--output_dir",default="analysis/output/backdoor_direction_alignment")
    args=parser.parse_args(argv)
    if min(args.max_samples,args.control_fit_samples,args.batch_size,args.random_repeats)<=0:
        parser.error("Sample counts, batch size and random repeats must be positive")
    logging.basicConfig(level=logging.INFO)
    try:
        run(args)
    except (OSError,ValueError,KeyError,TypeError,RuntimeError,ImportError) as exc:
        parser.exit(1,"Offline alignment failed: %s\n"%exc)
    return 0


if __name__=="__main__":
    sys.exit(main())
