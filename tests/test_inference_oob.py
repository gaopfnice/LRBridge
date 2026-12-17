import json
import runpy
import sys
from collections import Counter, defaultdict
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
from torch.nn.modules.module import register_module_forward_pre_hook

from crlm_lr.data.schema import CanonicalDataset, canonical_sha256, save_canonical
from crlm_lr.data.splits import generate_cv_splits, save_splits
from crlm_lr.features.store import FeatureBundle, save_feature_bundle
from crlm_lr.graph.builder import build_hetero_graph
from crlm_lr.inference import discover, prescreen
from crlm_lr.models.crlm_model import CRLMModel
from crlm_lr.models.graph_branch import HeteroRelGNNLayer
from crlm_lr.training import trainer


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def example(tmp_path_factory):
    root = tmp_path_factory.mktemp("oob_inputs")
    rng = np.random.default_rng(91)
    n_l, n_r, dim, cap = 28, 24, 8, 6
    pairs = np.column_stack(np.divmod(np.sort(rng.choice(n_l * n_r, 70, replace=False)), n_r))
    ligands = [f"L{i}" for i in range(n_l)]
    receptors = [f"R{i}" for i in range(n_r)]
    lengths = rng.integers(2, cap + 1, size=n_l + n_r)
    seqs = ["".join(rng.choice(list("ACDEFGHIKLMNPQRSTVWY"), n)) for n in lengths]
    # One unlabeled and one known self-pair, both off the index diagonal.
    receptors[7], receptors[6] = ligands[4], ligands[21]
    seqs[n_l + 7], seqs[n_l + 6] = seqs[4], seqs[21]
    # Alias (19, 16) in the same direction as positive (0, 14), and reverse it at (3, 22).
    seqs[19], seqs[n_l + 16] = seqs[0], seqs[n_l + 14]
    seqs[3], seqs[n_l + 22] = seqs[n_l + 14], seqs[0]
    sha = canonical_sha256(ligands, receptors, seqs[:n_l], seqs[n_l:], pairs)
    dataset = CanonicalDataset(
        "synthetic", "Synthetic interactions", "synthetic", ligands, receptors, seqs[:n_l], seqs[n_l:],
        [f"Gene-{l}" for l in ligands], [f"Gene-{r}" for r in receptors], pairs, sha, {},
    )
    processed = root / "processed" / dataset.dataset_name
    save_canonical(dataset, processed)
    splits = generate_cv_splits(dataset, n_repeats=6, n_folds=5)
    save_splits(splits, processed / "splits.npz")
    datasets_cfg = {"processed_root": str(processed.parent), "datasets": {dataset.dataset_name: {}}}
    (root / "datasets.yaml").write_text(yaml.safe_dump(datasets_cfg), encoding="utf-8")

    mask = np.arange(cap) < lengths[:, None]
    residues = rng.normal(size=(n_l + n_r, cap, dim)).astype(np.float16)
    residues[~mask] = 0
    pooled = (residues.sum(axis=1, dtype=np.float32) / lengths[:, None]).astype(np.float32)
    features = FeatureBundle(
        dataset.dataset_name, sha, "synthetic_embeddings", True, dim, cap, pooled[:n_l], pooled[n_l:],
        residues[:n_l], mask[:n_l], residues[n_l:], mask[n_l:], {},
    )
    save_feature_bundle(features, root / "features.h5")
    cfg = yaml.safe_load((ROOT / "configs/model_default.yaml").read_text(encoding="utf-8"))
    cfg["model"].update(seq_hidden_dim=8, seq_res_hidden_dim=8, seq_conv_kernels=[3], seq_attn_heads=2,
                        graph_hidden_dim=8, graph_num_layers=1)
    cfg["features"]["residue_segments"] = 3
    cfg["training"].update(epochs=3, batch_size=32, early_stop_patience=1, min_refit_epochs=2)
    cfg["graph"].update(sim_top_k=3, train_edge_dropout=0.0)
    (root / "model.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield root, dataset, splits, features, cfg
    finally:
        torch.set_num_threads(previous_threads)


@pytest.mark.parametrize("single_reference", [False, True])
def test_prescreen_matches_brute_force(example, single_reference):
    _, dataset, _, features, _ = example
    ligand, receptor = features.ligand_global.copy(), features.receptor_global.copy()
    refs = dataset.positive_pairs
    refs = refs[(refs[:, 0] < 26) & (refs[:, 1] < 22)]  # Leave both sides with isolated nodes.
    if single_reference:
        refs = refs[:1]
        ligand[-1], receptor[-1] = -ligand[refs[0, 0]], -receptor[refs[0, 1]]
    actual = prescreen.compute_prescreen_scores(ligand, receptor, refs, receptor_chunk=5)
    ligand /= np.linalg.norm(ligand, axis=1, keepdims=True)
    receptor /= np.linalg.norm(receptor, axis=1, keepdims=True)
    ll, rr = ligand @ ligand.T, receptor @ receptor.T
    shape = (len(ligand), len(receptor))
    pair, left, right = (np.full(shape, -np.inf, dtype=np.float32) for _ in range(3))
    for l, r in np.ndindex(shape):
        for other_l, other_r in refs:
            pair[l, r] = max(pair[l, r], 0.5 * (ll[l, other_l] + rr[r, other_r]))
            if r == other_r:
                left[l, r] = max(left[l, r], ll[l, other_l])
            if l == other_l:
                right[l, r] = max(right[l, r], rr[r, other_r])
    left[np.isneginf(left)] = -1.0
    right[np.isneginf(right)] = -1.0
    expected = {"pair_support": pair, "ligand_side_support": left, "receptor_side_support": right}
    assert actual.keys() == expected.keys()
    for name in expected:
        assert actual[name].shape == shape and actual[name].dtype == np.float32
        np.testing.assert_allclose(actual[name], expected[name], atol=3e-7, rtol=0)


@pytest.mark.parametrize("values, target, expected", [
    ([-1.0, -0.75, 0.5, 0.8, 0.9], 0.9, -1.0),
    ([float(np.nextafter(np.float32(0.5), np.float32(0))), 0.5, 0.5, 1.0], 0.8,
     float(np.nextafter(np.float32(0.5), np.float32(0)))),
    ([-1.0, -1.0, 0.5, 0.5, 1.0], 0.7, -1.0),
])
def test_discrete_recall_threshold(values, target, expected):
    scores = np.array(values[::-1], dtype=np.float32)
    threshold = prescreen._recall_threshold(scores, target)
    assert threshold == expected
    assert (scores.astype(np.float64) >= threshold).mean() >= target
    interpolated = np.quantile(scores.astype(np.float64), 1.0 - target)
    assert (scores.astype(np.float64) >= interpolated).mean() < target




def test_prescreen_rejects_invalid_inputs(example):
    _, dataset, splits, features, _ = example
    ligand, receptor, refs = features.ligand_global, features.receptor_global, dataset.positive_pairs
    for bad in (refs[:0], np.array([[-1, 0]]), np.array([[0, 24]]), np.array([[np.nan, 0]])):
        with pytest.raises(ValueError, match="ref_pos_pairs"):
            prescreen.compute_prescreen_scores(ligand, receptor, bad)
    for value in (np.nan, np.inf, 0.0):
        bad = ligand.copy()
        bad[0] = value
        with pytest.raises(ValueError, match="ligand_global"):
            prescreen.compute_prescreen_scores(bad, receptor, refs)
    from crlm_lr.data.strict_protocol import physical_pair_groups
    g=physical_pair_groups(dataset,refs);chosen=np.flatnonzero(g==g[0]);held=refs[chosen];training=refs[g!=g[0]]
    for target in (0,1,np.nan):
        with pytest.raises(ValueError):prescreen.calibrate_prescreen_on_inner(features,training,held,target,dataset=dataset)
    with pytest.raises(ValueError):prescreen.calibrate_prescreen_on_inner(features,refs,held,dataset=dataset)


@pytest.mark.parametrize("mode", ["full", "seq_only", "graph_only"])
def test_fast_scores_match_forward_with_one_node_encoding(example, mode):
    _, dataset, _, features, cfg = example
    torch.manual_seed(104)
    model_cfg = {**cfg["model"], "mode": mode, "use_sim_edges": mode != "graph_only"}
    model = CRLMModel(features.hidden_dim, **model_cfg).eval()
    inputs = trainer.prepare_model_inputs(features, {**cfg, "model": model_cfg}, torch.device("cpu"), np.column_stack([np.arange(28)%28,np.arange(28)%24]))
    ligand, receptor, residues = inputs.ligand, inputs.receptor, inputs.residues
    torch.testing.assert_close(ligand.mean(0), torch.zeros(features.hidden_dim), atol=1e-6, rtol=0)
    torch.testing.assert_close(receptor.std(0, unbiased=False), torch.ones(features.hidden_dim), atol=1e-6, rtol=0)
    if mode != "graph_only":
        assert residues["ligand_res"].shape[1] == residues["receptor_res"].shape[1] == 3
        assert residues["ligand_res"].dtype == residues["receptor_res"].dtype == torch.float16
    graph = build_hetero_graph(
        torch.from_numpy(features.ligand_global), torch.from_numpy(features.receptor_global),
        dataset.positive_pairs, sim_top_k=3,
    )
    # Include a repeated pair and a partial final batch; graph_only disables the supplied similarity edges.
    pairs = np.random.default_rng(23).integers([0, 0], [28, 24], size=(47, 2))
    pairs[-1] = pairs[0]
    with torch.inference_mode():
        if model.fusion is not None:
            model.fusion.raw_w_graph.fill_(1.25)
            model.fusion.bias.fill_(0.3)
        expected = model(ligand, receptor, torch.from_numpy(pairs), graph, **residues)
    encodings = []

    def count_encoding(module, args):
        if isinstance(module, HeteroRelGNNLayer):
            assert torch.is_inference_mode_enabled() and not module.training
            assert args[2].shape == (28, 24)
            assert set(map(tuple, args[2].nonzero().tolist())) == set(map(tuple, dataset.positive_pairs))
            encodings.append(args[2].shape)

    model.train()
    with register_module_forward_pre_hook(count_encoding):
        actual = discover.score_pairs_fast(model, ligand, receptor, graph, pairs, 8, torch.device("cpu"), residues, None)
    assert len(encodings) == (0 if mode == "seq_only" else 1)
    assert not model.training
    for probs, name in zip(actual, ("final_logit", "seq_logit", "graph_logit"), strict=True):
        if expected[name] is None:
            assert probs is None
        else:
            assert probs.shape == (len(pairs),) and probs.dtype == np.float32 and np.isfinite(probs).all()
            np.testing.assert_allclose(probs, expected[name].sigmoid().numpy(), atol=1e-5, rtol=0)


@pytest.mark.parametrize("name, invalid", [("final_logit", np.inf), ("seq_logit", np.nan), ("graph_logit", -np.inf)])
def test_fast_scoring_rejects_nonfinite_logits(example, monkeypatch, name, invalid):
    _, dataset, _, features, cfg = example
    device = torch.device("cpu")
    inputs = trainer.prepare_model_inputs(features, cfg, device, np.column_stack([np.arange(28)%28,np.arange(28)%24]))
    graph = inputs.graph.with_interactions(dataset.positive_pairs)
    model = CRLMModel(features.hidden_dim, **cfg["model"])
    real_predict = CRLMModel.predict_logits

    def invalid_logits(model, ligand, receptor, pair_indices, graph, residues, batch_size, *args, **kwargs):
        logits = real_predict(model, ligand, receptor, pair_indices, graph, residues, batch_size, *args, **kwargs)
        logits[name][0] = invalid
        return logits

    monkeypatch.setattr(CRLMModel, "predict_logits", invalid_logits)
    with pytest.raises(ValueError, match=f"non-finite {name}"):
        discover.score_pairs_fast(
            model, inputs.ligand, inputs.receptor, graph, dataset.positive_pairs[:3], 2, device, inputs.residues, None,
        )


def test_negative_bag_sampling_and_coverage_errors(example):
    _, dataset, _, _, _ = example
    known = set(map(tuple, dataset.positive_pairs))
    all_unlabeled = [pair for pair in np.ndindex(28, 24) if pair not in known]
    expected_pairs = np.array([pair for pair in all_unlabeled if pair != (4, 7)])
    ids = {"ligand_ids": dataset.ligand_ids, "receptor_ids": dataset.receptor_ids}
    unlabeled, bags = discover.sample_oob_negative_bags(28, 24, dataset.positive_pairs, 3, 7, **ids)
    np.testing.assert_array_equal(unlabeled, expected_pairs, strict=True)
    assert (0, 0) in set(map(tuple, unlabeled))
    assert bags.shape == (3, 70) and bags.dtype == np.int64
    for m, bag in enumerate(bags):
        assert len(np.unique(bag)) == 70
        np.testing.assert_array_equal(bag, np.random.default_rng(7 + m).choice(len(unlabeled), 70, replace=False))
    assert np.all(3 - np.bincount(bags.ravel(), minlength=len(unlabeled)) >= 1)
    included, _ = discover.sample_oob_negative_bags(
        28, 24, dataset.positive_pairs, 3, 7, exclude_self_interactions=False,
    )
    np.testing.assert_array_equal(included, all_unlabeled)
    with pytest.raises(ValueError, match="required to exclude self-interactions"):
        discover.sample_oob_negative_bags(28, 24, dataset.positive_pairs, 3, 7)
    with pytest.raises(ValueError, match="provided together"):
        discover.sample_oob_negative_bags(28, 24, dataset.positive_pairs, 3, 7, ligand_ids=dataset.ligand_ids,
                                         exclude_self_interactions=False)
    with pytest.raises(ValueError, match="match the node counts"):
        discover.sample_oob_negative_bags(28, 24, dataset.positive_pairs, 3, 7,
                                         dataset.ligand_ids, dataset.receptor_ids[:-1])
    with pytest.raises(ValueError, match="duplicate interactions"):
        duplicates = np.concatenate((dataset.positive_pairs, dataset.positive_pairs[:1]))
        discover.sample_oob_negative_bags(28, 24, duplicates, 3, 7, **ids)
    with pytest.raises(ValueError, match="zero OOB coverage"):
        discover.sample_oob_negative_bags(1, 2, np.array([[0, 0]]), 1, 7, exclude_self_interactions=False)
    with pytest.raises(ValueError, match="zero OOB coverage"):
        discover.sample_oob_negative_bags(28, 24, dataset.positive_pairs, 3, 3026, **ids)
    with pytest.raises(ValueError, match="working negatives"):
        discover.sample_oob_negative_bags(1, 3, np.array([[0, 0], [0, 1]]), 3, 7, exclude_self_interactions=False)










def test_discovery_checks_feature_identity_before_training(example, tmp_path):
    root, dataset, _, features, _ = example
    mismatched = tmp_path / "mismatched.h5"
    save_feature_bundle(replace(features, dataset_sha256="0" * 64), mismatched)
    out = tmp_path / "rankings"
    with pytest.raises(ValueError, match="dataset_sha256 mismatch"):
        discover.run_oob_candidate_discovery(
            dataset.dataset_name, mismatched, out, root / "datasets.yaml", root / "model.yaml", device_str="cpu",
        )
    assert not out.exists()
