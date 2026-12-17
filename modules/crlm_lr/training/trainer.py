"""Fit interaction models, calibrate on inner validation, and evaluate outer folds."""

import math
import random
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from crlm_lr.data.schema import CanonicalDataset
from crlm_lr.data.splits import CVSplits, get_fold_data
from crlm_lr.features.store import FeatureBundle
from crlm_lr.graph.builder import HeteroGraphData, build_hetero_graph
from crlm_lr.models.crlm_model import CRLMModel
from crlm_lr.models.fusion import ScoreLevelFusion
from crlm_lr.models.graph_branch import compute_hetero_relational_features
from crlm_lr.models.sequence_branch import compress_and_standardize_residues, standardize_global_features
from crlm_lr.training.metrics import compute_binary_metrics
from sklearn.metrics import brier_score_loss


def set_deterministic_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def calibrate_fusion_on_val(
    seq_logits: np.ndarray, graph_logits: np.ndarray, y_true: np.ndarray,
) -> tuple[float, float, float]:
    """Fit positive branch weights and an intercept to held-out branch logits."""
    seq, graph, labels = (torch.as_tensor(a, dtype=torch.float64) for a in (seq_logits, graph_logits, y_true))
    if seq.ndim != 1 or seq.shape != graph.shape or seq.shape != labels.shape:
        raise ValueError("calibration logits and labels must have matching shapes [N]")
    if not torch.isfinite(seq).all() or not torch.isfinite(graph).all():
        raise ValueError("non-finite calibration logits")
    if labels.unique().tolist() != [0., 1.]:
        raise ValueError("calibration requires both binary labels 0 and 1")
    initial = math.log(math.expm1(0.5))
    params = torch.tensor([initial, initial, 0.], dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.LBFGS([params], max_iter=100, line_search_fn="strong_wolfe",
                                  tolerance_grad=1e-10, tolerance_change=1e-12)

    def closure() -> torch.Tensor:
        optimizer.zero_grad()
        weights = F.softplus(params[:2])  # [2]
        scores = weights[0] * seq + weights[1] * graph + params[2]  # [N_val]
        loss = F.binary_cross_entropy_with_logits(scores, labels) + 1e-4 * weights.square().sum()
        loss.backward()
        return loss

    optimizer.step(closure)
    w_seq, w_graph = F.softplus(params[:2].detach()).tolist()
    bias = params[2].item()
    if not all(map(math.isfinite, (w_seq, w_graph, bias))) or min(w_seq, w_graph) <= 0:
        raise ValueError("fusion calibration produced invalid weights or bias")
    return w_seq, w_graph, bias


@torch.no_grad()
def set_fusion_params(fusion: ScoreLevelFusion, w_seq: float, w_graph: float, bias: float) -> None:
    if fusion.fusion_type != "learned" or min(w_seq, w_graph) <= 0 or not all(map(math.isfinite, (w_seq, w_graph, bias))):
        raise ValueError("setting learned fusion requires positive finite weights and a finite bias")
    for raw, weight in ((fusion.raw_w_seq, w_seq), (fusion.raw_w_graph, w_graph)):
        raw.fill_(weight + math.log(-math.expm1(-weight)))  # log(expm1(weight)), stable for large weights
    fusion.bias.fill_(bias)


@dataclass(frozen=True)
class ModelInputs:
    ligand: torch.Tensor
    receptor: torch.Tensor
    residues: dict[str, torch.Tensor]
    graph: HeteroGraphData
    preprocessing_audit: dict | None = None


def prepare_model_inputs(features: FeatureBundle, cfg: dict[str, Any], device: torch.device,
                         train_pairs: np.ndarray | None = None) -> ModelInputs:
    """Fit preprocessing only on explicitly supplied stage-training endpoints."""
    from crlm_lr.training.strict_inputs import fit_stage_inputs
    if train_pairs is None:
        raise ValueError("train_pairs are required for training-only preprocessing")
    inputs, audit = fit_stage_inputs(features, cfg, device, train_pairs, ModelInputs)
    return replace(inputs, preprocessing_audit=audit)


def training_amp_dtype(device: torch.device, training: dict[str, Any]) -> torch.dtype | None:
    if device.type != "cuda":
        return None
    return {"float32": None, "bfloat16": torch.bfloat16, "float16": torch.float16}[training["amp_dtype"]]


def fit_model(
    inputs: ModelInputs, train_pairs: np.ndarray, train_labels: np.ndarray, cfg: dict[str, Any],
    seed: int, epochs: int, amp_dtype: torch.dtype | None, validation: tuple[np.ndarray, np.ndarray] | None = None,
) -> tuple[CRLMModel, int, float | None]:
    """Train on this graph, optionally selecting and calibrating a checkpoint on a held-out partition."""
    training = cfg["training"]
    batch_size, patience = training["batch_size"], training["early_stop_patience"]
    if epochs < 1 or batch_size < 1 or patience < 0:
        raise ValueError(f"invalid training schedule: epochs={epochs}, batch_size={batch_size}, patience={patience}")
    set_deterministic_seed(seed)
    ligand, receptor, graph = inputs.ligand, inputs.receptor, inputs.graph
    device = ligand.device
    shuffle = torch.Generator(device=device).manual_seed(seed)
    pairs = torch.as_tensor(train_pairs, dtype=torch.long, device=device)  # [N, 2]
    labels = torch.as_tensor(train_labels, dtype=torch.float32, device=device)  # [N]
    model = CRLMModel(ligand.size(1), **cfg["model"]).to(device)
    main = [p for name, p in model.named_parameters() if not name.startswith("fusion.")]
    groups = [{"params": main}]
    if model.fusion is not None and model.fusion.fusion_type == "learned":
        groups.append({"params": model.fusion.parameters(), "lr": training["lr"] * 8, "weight_decay": 0.0})
    optimizer = torch.optim.AdamW(groups, lr=training["lr"], weight_decay=training["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=amp_dtype == torch.float16)
    best_epoch, best_score = 0, -math.inf
    val_rel = None
    if validation is not None:
        val_pairs = torch.as_tensor(validation[0], dtype=torch.long, device=device)  # [N_val, 2]
        val_labels = validation[1]
        if model.graph_branch is not None and model.graph_branch.use_topology_features:
            with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                val_rel = compute_hetero_relational_features(graph.lr_edge_index, graph, model.use_sim_edges)
    for epoch in range(1, epochs + 1):
        model.train()
        order = torch.randperm(len(pairs), device=device, generator=shuffle)  # [N]
        for indices in order.split(batch_size):
            targets = labels[indices]  # [B]
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                output = model(ligand, receptor, pairs[indices], graph, **inputs.residues,
                               edge_dropout=cfg["graph"].get("train_edge_dropout", 0.0))
            loss = F.binary_cross_entropy_with_logits(output["final_logit"].float(), targets)
            if model.mode == "full":
                for branch in ("seq", "graph"):
                    aux = F.binary_cross_entropy_with_logits(output[f"{branch}_logit"].float(), targets)
                    loss = loss + training[f"aux_{branch}_loss_weight"] * aux
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite training loss for seed {seed} at epoch {epoch}")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), training["grad_clip_norm"], error_if_nonfinite=True)
            scaler.step(optimizer)
            scaler.update()
        scheduler.step()

        if validation is None:
            continue
        logits = model.predict_logits(ligand, receptor, val_pairs, graph, inputs.residues, batch_size, amp_dtype, val_rel)
        metrics = compute_binary_metrics(val_labels, logits["final_logit"].sigmoid().numpy(), cfg["cv"]["threshold"])
        score = 0.5 * (metrics["auc"] + metrics["aupr"])
        if score > best_score:
            best_epoch, best_score = epoch, score
            best_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
            best_logits = logits
        elif epoch - best_epoch >= patience:
            break

    if validation is None:
        return model, epochs, None
    model.load_state_dict(best_state)
    if model.fusion is not None and model.fusion.fusion_type == "learned":
        params = calibrate_fusion_on_val(best_logits["seq_logit"].numpy(), best_logits["graph_logit"].numpy(), val_labels)
        set_fusion_params(model.fusion, *params)
    return model, best_epoch, best_score


def train_and_evaluate_fold(
    dataset: CanonicalDataset, splits: CVSplits, features: FeatureBundle,
    repeat_id: int, fold_id: int, cfg: dict[str, Any], device: torch.device, *, prepared: ModelInputs | None = None, input_builder=None,
) -> dict[str, Any]:
    """Select on inner validation, optionally refit on outer training, then score the outer test pairs."""
    if not (dataset.dataset_sha256 == splits.dataset_sha256 == features.dataset_sha256):
        raise ValueError(
            f"{dataset.dataset_name}: dataset_sha256 mismatch, canonical={dataset.dataset_sha256}, "
            f"splits={splits.dataset_sha256}, features={features.dataset_sha256}"
        )
    if prepared is not None:
        raise ValueError("cross-fold prepared inputs are forbidden in strict protocol")
    fold = get_fold_data(dataset, splits, repeat_id, fold_id)
    from crlm_lr.data.strict_protocol import physical_pair_groups
    for left, right in (("train_outer", "test_outer"), ("train_inner", "val_inner")):
        if set(physical_pair_groups(dataset, fold[left + "_pairs"])) & set(physical_pair_groups(dataset, fold[right + "_pairs"])):
            raise ValueError("physical sequence-pair groups overlap between " + left + " and " + right)
    base = prepare_model_inputs(features, cfg, device, fold["train_inner_pairs"]) if input_builder is None else input_builder(fold["train_inner_pairs"])
    training = cfg["training"]
    seed = int(splits.repeat_seeds[repeat_id]) * 10 + fold_id
    amp_dtype = training_amp_dtype(device, training)
    inner_graph = base.graph.with_interactions(fold["train_inner_pos_pairs"])
    inner, best_epoch, best_score = fit_model(
        replace(base, graph=inner_graph),
        fold["train_inner_pairs"], fold["train_inner_labels"], cfg, seed, training["epochs"], amp_dtype,
        validation=(fold["val_inner_pairs"], fold["val_inner_labels"]),
    )
    outer_base = prepare_model_inputs(features, cfg, device, fold["train_outer_pairs"]) if input_builder is None else input_builder(fold["train_outer_pairs"])
    outer_graph = outer_base.graph.with_interactions(fold["train_outer_pos_pairs"])
    inner_test_graph = base.graph.with_interactions(fold["train_outer_pos_pairs"])
    inner_inv_scale = max(len(fold["train_inner_pos_pairs"]), 1) / max(len(fold["train_outer_pos_pairs"]), 1)
    model_specs = [(inner, inner_inv_scale, base, inner_test_graph)]
    refit_epochs = 0
    if training.get("refit_outer", True):
        refit_epochs = max(best_epoch, training.get("min_refit_epochs", 4))
        outer, _, _ = fit_model(
            replace(outer_base, graph=outer_graph),
            fold["train_outer_pairs"], fold["train_outer_labels"], cfg, seed + 10000, refit_epochs, amp_dtype,
        )
        if inner.fusion is not None:
            outer.fusion.load_state_dict(inner.fusion.state_dict())
        model_specs.append((outer, 1.0, outer_base, outer_graph))

    test_pairs, test_labels = fold["test_outer_pairs"], fold["test_outer_labels"]
    indices = torch.as_tensor(test_pairs, dtype=torch.long, device=device)  # [N_test, 2]
    predictions = [
        m.predict_logits(
            stage_base.ligand, stage_base.receptor, indices, stage_graph, stage_base.residues,
            training["batch_size"], amp_dtype, inv_scale=scale,
        )
        for m, scale, stage_base, stage_graph in model_specs
    ]
    logits = {name: torch.stack([p[name] for p in predictions]).mean(0) for name in predictions[0] if name != "final_logit"}
    weights = None
    fusion_bias: float | None = None
    with torch.inference_mode():
        if inner.fusion is not None:
            inner.fusion.eval()
            combined, weights = inner.fusion(logits["seq_logit"].to(device), logits["graph_logit"].to(device))
            logits["final_logit"] = combined.cpu()
            fusion_bias = float(inner.fusion.bias.detach().cpu()) if inner.fusion.fusion_type == "learned" else 0.0
        else:
            logits["final_logit"] = logits["seq_logit" if inner.mode == "seq_only" else "graph_logit"]
    probs = {name: value.sigmoid().numpy() for name, value in logits.items()}
    metrics = {name: compute_binary_metrics(test_labels, p, cfg["cv"]["threshold"]) for name, p in probs.items()}
    brier_score = float(brier_score_loss(test_labels, probs["final_logit"]))
    return {
        "repeat_id": repeat_id, "fold_id": fold_id, "seed": seed,
        "best_epoch": best_epoch, "best_val_score": best_score, "refit_epochs": refit_epochs,
        "metrics": metrics["final_logit"], "brier_score": brier_score,
        "preprocessing_audit": {"inner": base.preprocessing_audit, "outer": outer_base.preprocessing_audit},
        "seq_metrics": metrics.get("seq_logit"), "graph_metrics": metrics.get("graph_logit"),
        "fusion_weights": list(weights) if weights is not None else None,
        "fusion_bias": fusion_bias,
        "test_probs": probs["final_logit"], "test_labels": test_labels, "test_pairs": test_pairs,
    }
