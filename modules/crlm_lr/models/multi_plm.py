"""Run locked cross-validation with concatenated features or a calibrated pLM ensemble."""

import json
import math
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from statistics import fmean
from typing import Any

import numpy as np
import torch
import yaml
from scipy.stats import spearmanr
from sklearn.metrics import brier_score_loss
from torch.nn import functional as F

from crlm_lr.data.schema import CanonicalDataset, load_canonical
from crlm_lr.data.splits import CVSplits, get_fold_data, load_splits
from crlm_lr.features.store import FeatureBundle, load_feature_bundle
from crlm_lr.graph.builder import _cosine_similarity, _edges_from_cosine, build_hetero_graph
from crlm_lr.models.crlm_model import CRLMModel
from crlm_lr.models.sequence_branch import compress_and_standardize_residues, standardize_global_features
from crlm_lr.training.cv_runner import PROJECT_ROOT, _atomic_file, _completed_fold, _write_json, feature_bundle_sha256
from crlm_lr.training.metrics import aggregate_cv_metrics, compute_binary_metrics, format_summary_markdown
from crlm_lr.training.trainer import (
    ModelInputs, fit_model, prepare_model_inputs, train_and_evaluate_fold, training_amp_dtype,
)


def calibrate_ensemble_on_val(val_logits: np.ndarray, y_true: np.ndarray) -> tuple[list[float], float]:
    """Fit positive extractor weights and an intercept to held-out logits."""
    logits = torch.as_tensor(val_logits, dtype=torch.float64)  # [N_val, K]
    labels = torch.as_tensor(y_true, dtype=torch.float64)  # [N_val]
    if logits.ndim != 2 or logits.shape[1] < 2 or labels.shape != logits.shape[:1]:
        raise ValueError("ensemble calibration requires logits [N_val, K] with K >= 2 and labels [N_val]")
    if not torch.isfinite(logits).all():
        raise ValueError("ensemble calibration logits contain NaN or Inf")
    if labels.unique().tolist() != [0., 1.]:
        raise ValueError("ensemble calibration requires both binary labels 0 and 1")

    k = logits.size(1)
    initial = math.log(math.expm1(1.0 / k))
    params = logits.new_tensor([initial] * k + [0.0], requires_grad=True)  # [K + 1]
    optimizer = torch.optim.LBFGS([params], max_iter=100, line_search_fn="strong_wolfe",
                                  tolerance_grad=1e-10, tolerance_change=1e-12)

    def closure() -> torch.Tensor:
        optimizer.zero_grad()
        weights = F.softplus(params[:k])  # [K]
        scores = logits @ weights + params[k]  # [N_val]
        loss = F.binary_cross_entropy_with_logits(scores, labels) + 1e-4 * weights.square().sum()
        loss.backward()
        return loss

    optimizer.step(closure)
    weights = F.softplus(params[:k].detach()).tolist()
    bias = float(params[k].detach())
    if min(weights) <= 0 or not all(map(math.isfinite, (*weights, bias))):
        raise ValueError("ensemble calibration produced invalid weights or bias")
    return weights, bias


def _validate_bundles(bundles: Sequence[FeatureBundle], allow_same_extractor: bool = False) -> None:
    if len(bundles) < 2:
        raise ValueError("multi-pLM cross-validation requires at least two feature bundles")
    if not allow_same_extractor and len({bundle.extractor_name for bundle in bundles}) != len(bundles):
        raise ValueError("multi-pLM feature bundles must have unique extractor names")
    first = bundles[0]
    for bundle in bundles[1:]:
        if bundle.dataset_name != first.dataset_name or bundle.dataset_sha256 != first.dataset_sha256:
            raise ValueError(f"{bundle.extractor_name}: dataset_name and dataset_sha256 must match {first.extractor_name}")
        if (len(bundle.ligand_global), len(bundle.receptor_global)) != (len(first.ligand_global), len(first.receptor_global)):
            raise ValueError(f"{bundle.extractor_name}: ligand and receptor counts must match {first.extractor_name}")


def _member_diversity_metrics(member_probs: Sequence[np.ndarray], threshold: float) -> dict[str, float | None]:
    """Compute pairwise member probability correlation and binary prediction disagreement on CPU arrays."""
    k = len(member_probs)
    if k < 2:
        raise ValueError("member diversity metrics require at least two ensemble members")
    arrays = [np.asarray(probs, dtype=np.float64) for probs in member_probs]
    shape = arrays[0].shape
    if arrays[0].ndim != 1 or shape[0] == 0 or any(arr.shape != shape for arr in arrays):
        raise ValueError("member probability arrays must be nonempty 1D vectors of matching length")
    if any(not np.isfinite(arr).all() for arr in arrays):
        raise ValueError("member probabilities contain NaN or Inf")
    pearsons: list[float] = []
    spearmans: list[float] = []
    disagreements: list[float] = []
    n_pairs = k * (k - 1) // 2
    for i in range(k):
        p_i = arrays[i]
        pred_i = p_i >= threshold
        const_i = bool(np.all(p_i == p_i[0]))
        for j in range(i + 1, k):
            p_j = arrays[j]
            disagreements.append(float(np.mean(pred_i != (p_j >= threshold))))
            if not const_i and not bool(np.all(p_j == p_j[0])):
                pearson = float(np.corrcoef(p_i, p_j)[0, 1])
                spearman = float(spearmanr(p_i, p_j).statistic)
                if math.isfinite(pearson):
                    pearsons.append(pearson)
                if math.isfinite(spearman):
                    spearmans.append(spearman)
    return {
        "member_prob_pearson": fmean(pearsons) if len(pearsons) == n_pairs else None,
        "member_prob_spearman": fmean(spearmans) if len(spearmans) == n_pairs else None,
        "member_error_disagreement": fmean(disagreements),
    }


def _uses_residues(cfg: dict[str, Any]) -> bool:
    model = cfg["model"]
    return model["use_residue_branch"] and model["mode"] not in {"graph_only", "topology_only"}


def prepare_concat_multi_plm_inputs(
    bundles: Sequence[FeatureBundle], cfg: dict[str, Any], device: torch.device, train_pairs: np.ndarray,
) -> ModelInputs:
    """Join standardized features and average each extractor's sequence similarities."""
    _validate_bundles(bundles)
    bases=[prepare_model_inputs(bundle,cfg,device,train_pairs) for bundle in bundles]
    updates={}
    for relation in ['ll','rr']:
        for scale in ['5_rn','15_rn','30_rn','15_sn','p16']:
            name='sim_'+relation+'_'+scale
            updates[name]=torch.stack([getattr(base.graph,name) for base in bases]).mean(0)
    if cfg['model']['use_sim_edges'] and cfg['model']['mode']!='seq_only':
        for col,(relation,role) in enumerate([('ll','ligand'),('rr','receptor')]):
            ids=torch.tensor(np.unique(train_pairs[:,col]),device=device,dtype=torch.long)
            cosine=torch.stack([_cosine_similarity(torch.as_tensor(getattr(bundle,role+'_global'),device=device).index_select(0,ids),cfg['graph'].get('zscore_similarity',True)) for bundle in bundles]).mean(0)
            edges,weights=_edges_from_cosine(cosine,cfg['graph']['sim_top_k'],cfg['graph']['sim_min_cosine'])
            updates[relation+'_edge_index']=ids[edges];updates[relation+'_edge_weight']=weights
    residues={}
    if _uses_residues(cfg):
        for role in ['ligand','receptor']:
            masks=[base.residues[role+'_mask'] for base in bases]
            if any(not torch.equal(mask,masks[0]) for mask in masks):raise ValueError('extractor residue masks do not align')
            dtype=torch.bfloat16 if any(base.residues[role+'_res'].dtype==torch.bfloat16 for base in bases) else torch.float16
            residues[role+'_res']=torch.cat([base.residues[role+'_res'].to(dtype) for base in bases],dim=2)  # [N,S,sum(D)]
            residues[role+'_mask']=masks[0]
    return ModelInputs(torch.cat([base.ligand for base in bases],dim=1),torch.cat([base.receptor for base in bases],dim=1),residues,replace(bases[0].graph,**updates),{'members':[base.preprocessing_audit for base in bases]})


def _predict(
    model: CRLMModel, inputs: ModelInputs, pairs: torch.Tensor, batch_size: int,
    amp_dtype: torch.dtype | None, inv_scale: float = 1.0,
) -> dict[str, torch.Tensor]:
    return model.predict_logits(
        inputs.ligand, inputs.receptor, pairs, inputs.graph, inputs.residues, batch_size, amp_dtype, inv_scale=inv_scale,
    )


def _ensemble_fold(
    dataset: CanonicalDataset, splits: CVSplits, bundles: Sequence[FeatureBundle], bases: Sequence[ModelInputs],
    repeat_id: int, fold_id: int, cfg: dict[str, Any], device: torch.device,
) -> dict[str, Any]:
    fold = get_fold_data(dataset, splits, repeat_id, fold_id)
    training = cfg["training"]
    batch_size = training["batch_size"]
    amp_dtype = training_amp_dtype(device, training)
    seed = int(splits.repeat_seeds[repeat_id]) * 10 + fold_id
    validation = fold["val_inner_pairs"], fold["val_inner_labels"]
    val_indices = torch.as_tensor(validation[0], dtype=torch.long, device=device)  # [N_val, 2]
    inner_models, best_epochs, val_scores, val_logits = [], [], [], []
    bases=[prepare_model_inputs(bundle,cfg,device,fold['train_inner_pairs']) for bundle in bundles]
    outer_bases=[prepare_model_inputs(bundle,cfg,device,fold['train_outer_pairs']) for bundle in bundles]
    for k, base in enumerate(bases):
        inputs = replace(base, graph=base.graph.with_interactions(fold["train_inner_pos_pairs"]))
        inner, best_epoch, best_score = fit_model(
            inputs, fold["train_inner_pairs"], fold["train_inner_labels"], cfg, seed + k * 1000,
            training["epochs"], amp_dtype, validation=validation,
        )
        inner_models.append(inner)
        best_epochs.append(best_epoch)
        val_scores.append(best_score)
        val_logits.append(_predict(inner, inputs, val_indices, batch_size, amp_dtype)["final_logit"])  # [N_val]

    val_matrix = torch.stack(val_logits, dim=1).numpy()  # [N_val, K]
    weights, bias = calibrate_ensemble_on_val(val_matrix, validation[1])
    test_pairs, test_labels = fold["test_outer_pairs"], fold["test_outer_labels"]
    test_indices = torch.as_tensor(test_pairs, dtype=torch.long, device=device)  # [N_test, 2]
    inv_scale = max(len(fold["train_inner_pos_pairs"]), 1) / max(len(fold["train_outer_pos_pairs"]), 1)
    bundle_logits, refit_epochs, member_probs = [], [], []
    threshold = cfg["cv"]["threshold"]
    has_duplicate_names = len({bundle.extractor_name for bundle in bundles}) != len(bundles)
    per_extractor_metrics = {}
    for k, (bundle, base, inner, best_epoch) in enumerate(zip(bundles, bases, inner_models, best_epochs, strict=True)):
        inputs = replace(base, graph=base.graph.with_interactions(fold["train_outer_pos_pairs"]))
        outer_inputs=replace(outer_bases[k],graph=outer_bases[k].graph.with_interactions(fold['train_outer_pos_pairs']))
        logits = _predict(inner, inputs, test_indices, batch_size, amp_dtype, inv_scale)
        epochs = 0
        if training.get("refit_outer", True):
            epochs = max(best_epoch, training.get("min_refit_epochs", 4))
            outer, _, _ = fit_model(
                outer_inputs, fold["train_outer_pairs"], fold["train_outer_labels"], cfg,
                seed + k * 1000 + 10000, epochs, amp_dtype,
            )
            if inner.fusion is not None:
                outer.fusion.load_state_dict(inner.fusion.state_dict())
            refit_logits = _predict(outer, outer_inputs, test_indices, batch_size, amp_dtype)
            logits = {
                name: torch.stack((values, refit_logits[name])).mean(0)  # [N_test]
                for name, values in logits.items() if name != "final_logit"
            }
        with torch.inference_mode():
            if inner.fusion is not None:
                final, _ = inner.fusion(logits["seq_logit"].to(device), logits["graph_logit"].to(device))
                logits["final_logit"] = final.cpu()  # [N_test]
            else:
                logits["final_logit"] = logits["seq_logit" if inner.mode == "seq_only" else "graph_logit"]
        member_prob = logits["final_logit"].sigmoid().numpy()  # [N_test]
        member_probs.append(member_prob)
        metric_key = f"{bundle.extractor_name}#{k}" if has_duplicate_names else bundle.extractor_name
        per_extractor_metrics[metric_key] = compute_binary_metrics(test_labels, member_prob, threshold)
        bundle_logits.append(logits)
        refit_epochs.append(epochs)

    weight_tensor = torch.tensor(weights, dtype=torch.float64)  # [K]
    scores = {
        name: torch.stack([row[name] for row in bundle_logits], dim=1).double() @ weight_tensor  # [N_test]
        for name in ("final_logit", "seq_logit", "graph_logit") if all(name in row for row in bundle_logits)
    }
    scores["final_logit"] += bias
    probs = {}
    for name, values in scores.items():
        if not torch.isfinite(values).all():
            raise RuntimeError(f"ensemble produced non-finite outer {name}")
        probs[name] = values.sigmoid().numpy()  # [N_test]
    metrics = {name: compute_binary_metrics(test_labels, values, threshold) for name, values in probs.items()}
    diversity = _member_diversity_metrics(member_probs, threshold)
    return {
        "repeat_id": repeat_id, "fold_id": fold_id, "seed": seed,
        "best_epoch": fmean(best_epochs), "best_epochs": best_epochs, "best_val_score": fmean(val_scores),
        "refit_epochs": refit_epochs, "metrics": metrics["final_logit"],
        "brier_score": float(brier_score_loss(test_labels, probs["final_logit"])),
        "seq_metrics": metrics.get("seq_logit"), "graph_metrics": metrics.get("graph_logit"),
        "ensemble_weights": weights, "ensemble_bias": bias, "per_extractor_metrics": per_extractor_metrics,
        "preprocessing_audit": {'inner':[b.preprocessing_audit for b in bases],'outer':[b.preprocessing_audit for b in outer_bases]},
        **diversity,
        "test_probs": probs["final_logit"], "test_labels": test_labels, "test_pairs": test_pairs,
    }


def run_multi_plm_cv(
    dataset_key: str, extractor_h5s: Sequence[Path], out_dir: Path, datasets_config: Path, model_config: Path,
    fusion_strategy: str = "ensemble", device_str: str = "auto", repeat_start: int = 0, repeat_end: int | None = None,
    overrides: dict[str, Any] | None = None, splits_path: Path | None = None, allow_same_extractor: bool = False,
) -> dict[str, Any]:
    """Run the half-open repeat range and summarize all folds matching this run's identity."""
    if fusion_strategy not in ("ensemble", "concat"):
        raise ValueError(f"unknown multi-pLM fusion strategy {fusion_strategy!r}")
    if allow_same_extractor and fusion_strategy != "ensemble":
        raise ValueError("allow_same_extractor is only supported with fusion_strategy='ensemble'")
    if len(extractor_h5s) < 2:
        raise ValueError("multi-pLM cross-validation requires at least two feature bundles")
    datasets_cfg = yaml.safe_load(datasets_config.read_text(encoding="utf-8"))
    cfg = yaml.safe_load(model_config.read_text(encoding="utf-8"))
    for section, options in (overrides or {}).items():
        cfg[section].update(options)

    spec = datasets_cfg["datasets"][dataset_key]
    processed_dir = PROJECT_ROOT / datasets_cfg["processed_root"] / dataset_key
    dataset = load_canonical(processed_dir)
    if dataset.dataset_name != dataset_key:
        raise ValueError(f"{processed_dir}: expected dataset {dataset_key}, got {dataset.dataset_name}")
    resolved_splits = splits_path if splits_path is not None else processed_dir / "splits.npz"
    splits = load_splits(resolved_splits, expected_dataset_sha256=dataset.dataset_sha256)
    if splits.dataset_name != dataset_key:
        raise ValueError(f"{resolved_splits}: expected dataset {dataset_key}, got {splits.dataset_name}")
    bundles = [
        load_feature_bundle(
            path, expected_dataset_sha256=dataset.dataset_sha256,
            expected_n_ligands=len(dataset.ligand_ids), expected_n_receptors=len(dataset.receptor_ids),
        )
        for path in extractor_h5s
    ]
    _validate_bundles(bundles, allow_same_extractor=allow_same_extractor)
    if bundles[0].dataset_name != dataset_key:
        raise ValueError(f"{extractor_h5s[0]}: expected dataset {dataset_key}, got {bundles[0].dataset_name}")
    if repeat_end is None:
        repeat_end = splits.n_repeats
    if not 0 <= repeat_start <= repeat_end <= splits.n_repeats:
        raise ValueError(f"repeat range [{repeat_start}, {repeat_end}) outside {splits.n_repeats} repeats")
    if device_str == "auto":
        device_str = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_str)

    extractor_names = [bundle.extractor_name for bundle in bundles]
    metadata: dict[str, Any] = {
        "dataset_key": dataset_key, "dataset_sha256": dataset.dataset_sha256, "splits_sha256": splits.splits_sha256,
        "extractor_name": "+".join(extractor_names), "extractor_names": extractor_names, "fusion_strategy": fusion_strategy,
        "features_sha256": [feature_bundle_sha256(bundle) for bundle in bundles],
    }
    if allow_same_extractor:
        metadata["allow_same_extractor"] = True
    if _uses_residues(cfg):
        for bundle in bundles:
            if not bundle.has_residue_features:
                raise ValueError(f"use_residue_branch requires residue features, missing from {bundle.extractor_name}")
    identity = {**metadata, "cfg": json.loads(json.dumps(cfg, allow_nan=False))}
    folds_dir = out_dir / "folds"
    folds_dir.mkdir(parents=True, exist_ok=True)
    _write_json(out_dir / "run_meta.json", identity)
    checkpoints = [
        (r, f, folds_dir / f"r{r:02d}_f{f}.json", int((splits.fold_ids[r] == f).sum()))
        for r in range(splits.n_repeats) for f in range(splits.n_folds)
    ]
    prepared, bases = None, None
    completed = {}
    for r, f, checkpoint, expected_n_test in checkpoints:
        if not repeat_start <= r < repeat_end:
            continue
        result = _completed_fold(checkpoint, identity, expected_n_test)
        if result is None:
            if fusion_strategy == 'concat':
                def factory(pairs):return prepare_concat_multi_plm_inputs(bundles,cfg,device,pairs)
                result=train_and_evaluate_fold(dataset,splits,bundles[0],r,f,cfg,device,input_builder=factory)
            else:
                result=_ensemble_fold(dataset,splits,bundles,None,r,f,cfg,device)
            predictions = {key: result.pop(key) for key in ("test_probs", "test_labels", "test_pairs")}
            # Publish the completion marker after the prediction archive is in place.
            with _atomic_file(folds_dir / f"{checkpoint.stem}_preds.npz") as stream:
                np.savez_compressed(stream, **predictions)
                checkpoint.unlink(missing_ok=True)
            _write_json(checkpoint, {**identity, **result})
        completed[checkpoint.stem] = result

    folds = {}
    for r, _, checkpoint, expected_n_test in checkpoints:
        if repeat_start <= r < repeat_end:
            result = completed[checkpoint.stem]
        else:
            result = _completed_fold(checkpoint, identity, expected_n_test)
        if result is not None:
            folds[checkpoint.stem] = result

    mode = cfg["model"]["mode"]
    summary = {
        **metadata, "mode": mode, "completed_folds": list(folds),
        **aggregate_cv_metrics(list(folds.values()), spec.get("benchmark_targets")),
    }
    _write_json(out_dir / "summary.json", summary)
    markdown = format_summary_markdown(dataset.display_name, metadata["extractor_name"], mode, summary)
    with _atomic_file(out_dir / "summary.md") as stream:
        stream.write(markdown.encode("utf-8"))
    return summary
