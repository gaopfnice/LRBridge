from dataclasses import replace
from itertools import combinations
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from crlm_lr.data.schema import CanonicalDataset, canonical_sha256, load_canonical, save_canonical
from crlm_lr.data.splits import (
    cluster_sequences_by_identity,
    generate_cold_node_cv_splits,
    generate_cv_splits,
    generate_seq_cluster_cv_splits,
    generate_seq_grouped_cv_splits,
    get_fold_data,
    load_splits,
    save_splits,
)
from crlm_lr.features.store import FeatureBundle, save_feature_bundle
from crlm_lr.graph.builder import build_hetero_graph
from crlm_lr.training.cv_runner import run_cv_experiment


ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data/processed"


def _make_dataset(
    ligand_seqs: list[str],
    receptor_seqs: list[str],
    positives: list[tuple[int, int]],
    name: str = "synthetic",
) -> CanonicalDataset:
    ligand_ids = [f"L{i}" for i in range(len(ligand_seqs))]
    receptor_ids = [f"R{i}" for i in range(len(receptor_seqs))]
    pairs = np.array(sorted(set(positives)), dtype=np.int64)
    sha = canonical_sha256(ligand_ids, receptor_ids, ligand_seqs, receptor_seqs, pairs)
    return CanonicalDataset(
        name, "Synthetic dataset", "synthetic", ligand_ids, receptor_ids,
        ligand_seqs, receptor_seqs, ligand_ids, receptor_ids, pairs, sha, {},
    )


def _random_seq(rng: np.random.RandomState, length: int) -> str:
    alphabet = np.array(list("ACDEFGHIKLMNPQRSTVWY"))
    return "".join(alphabet[rng.randint(0, len(alphabet), size=length)].tolist())


def _mutate_seq(seq: str, positions: list[int]) -> str:
    alphabet = "ACDEFGHIKLMNPQRSTVWY"
    chars = list(seq)
    for pos in positions:
        chars[pos] = alphabet[(alphabet.index(chars[pos]) + 7) % len(alphabet)]
    return "".join(chars)


@pytest.fixture(scope="module")
def synthetic_families() -> CanonicalDataset:
    """Dataset with 25 ligand families (2 paralogs each + 2 exact aliases + 1 deg-0) and 25 receptor families."""
    rng = np.random.RandomState(12345)
    l_bases = [_random_seq(rng, 40) for _ in range(25)]
    r_bases = [_random_seq(rng, 40) for _ in range(25)]
    # Each family has 2 sequences at 75% identity (10 substitutions out of 40)
    l_seqs: list[str] = []
    for base in l_bases:
        l_seqs.append(base)
        l_seqs.append(_mutate_seq(base, list(range(0, 40, 4))))
    # Add exact-sequence duplicate of family 0 and a degree-0 ligand
    l_seqs.append(l_bases[0])
    l_seqs.append(_random_seq(rng, 40))

    r_seqs: list[str] = []
    for base in r_bases:
        r_seqs.append(base)
        r_seqs.append(_mutate_seq(base, list(range(1, 40, 4))))
    r_seqs.append(_random_seq(rng, 40))

    positives: list[tuple[int, int]] = []
    # Dense enough bipartite edges so all 5x5 cold_both diagonal blocks are well populated
    for i in range(50):
        for offset in (0, 3, 7, 13, 21, 31):
            positives.append((i, (i + offset) % 50))
    # Also add positive on the exact-sequence alias ligand (index 50)
    positives.append((50, 0))
    return _make_dataset(l_seqs, r_seqs, positives, name="synthetic_families")


@pytest.fixture(scope="module")
def d1_dataset() -> CanonicalDataset:
    return load_canonical(PROCESSED / "d1_human")


def _assert_same_splits(actual, expected) -> None:
    for field, value in vars(expected).items():
        if isinstance(value, np.ndarray):
            np.testing.assert_array_equal(getattr(actual, field), value, strict=True, err_msg=field)
        else:
            assert getattr(actual, field) == value, field


def test_cluster_sequences_by_identity_exact_and_edge_cases():
    assert cluster_sequences_by_identity([]).shape == (0,)
    assert cluster_sequences_by_identity([]).dtype == np.int64
    np.testing.assert_array_equal(cluster_sequences_by_identity(["ACDEFGHIKL"]), np.array([0], dtype=np.int64))

    # Alternating 50% identity pair shares ZERO 2-mers/3-mers/4-mers yet must cluster at 0.40.
    seq_a = "ACDEFGHIKLMNPQRSTVWY"
    seq_b = "AWDRFTHVKYMMPCQESGVN"  # 10/20 exact positional matches = 50% identity, 0 shared 2-mers
    clusters_alt = cluster_sequences_by_identity([seq_a, seq_b], identity_threshold=0.40)
    np.testing.assert_array_equal(clusters_alt, np.array([0, 0], dtype=np.int64))

    # Transitive single-linkage Union-Find: A~B (70%) and B~C (70%) merge even if A~C is 40% or lower.
    base = "ACDEFGHIKLMNPQRSTVWYACDEFGHIKL"  # len 30
    mid = _mutate_seq(base, list(range(0, 10)))   # 20/30 = 66.7% to base
    far = _mutate_seq(mid, list(range(10, 20)))   # 20/30 = 66.7% to mid, 10/30 = 33.3% to base
    short_unrelated = "AAAAAAAAAA"                # len 10 -> length ratio 10/30 = 0.333 < 0.60
    c_trans = cluster_sequences_by_identity(
        [short_unrelated, base, far, mid, base], identity_threshold=0.60,
    )
    assert c_trans.dtype == np.int64
    # Canonical first-appearance numbering: index 0 -> 0; indices 1,2,3,4 -> 1
    np.testing.assert_array_equal(c_trans, np.array([0, 1, 1, 1, 1], dtype=np.int64))

    # threshold=1.0 merges only exact duplicates
    c_exact = cluster_sequences_by_identity([base, mid, base], identity_threshold=1.0)
    np.testing.assert_array_equal(c_exact, np.array([0, 1, 0], dtype=np.int64))

    for bad_thresh in (0.0, -0.2, 1.05, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="identity_threshold"):
            cluster_sequences_by_identity([seq_a], identity_threshold=bad_thresh)
    with pytest.raises(ValueError, match="non-empty string"):
        cluster_sequences_by_identity([seq_a, ""])


def test_cluster_sequences_by_identity_on_real_d1_human(d1_dataset):
    clusters = cluster_sequences_by_identity(d1_dataset.ligand_seqs, identity_threshold=0.40)
    clusters_repeat = cluster_sequences_by_identity(d1_dataset.ligand_seqs, identity_threshold=0.40)
    np.testing.assert_array_equal(clusters, clusters_repeat, strict=True)
    assert clusters.shape == (len(d1_dataset.ligand_seqs),) and clusters.dtype == np.int64
    assert int(clusters.min()) == 0 and int(clusters.max()) + 1 == len(np.unique(clusters))
    assert 400 < len(np.unique(clusters)) < len(d1_dataset.ligand_seqs)

    genes = d1_dataset.ligand_genes
    for g1, g2 in (("CCL2", "CCL7"), ("CCL2", "CCL8"), ("CXCL1", "CXCL2"), ("WNT3", "WNT3A"), ("BMP2", "BMP4"), ("SEMA3A", "SEMA3F")):
        assert clusters[genes.index(g1)] == clusters[genes.index(g2)], (g1, g2)
    # Divergent pair (~29% identity) stays separated
    assert clusters[genes.index("IL1A")] != clusters[genes.index("IL1B")]


@pytest.mark.parametrize("cold_mode", ["ligand", "receptor"])
def test_cold_single_role_invariants_synthetic_and_d1(synthetic_families, d1_dataset, cold_mode, tmp_path):
    role_col = 0 if cold_mode == "ligand" else 1
    for dataset in (synthetic_families, d1_dataset):
        splits = generate_cold_node_cv_splits(dataset, cold_mode=cold_mode, n_repeats=2, n_folds=5)
        assert splits.outer_train_mask is None
        _assert_same_splits(
            generate_cold_node_cv_splits(dataset, cold_mode=cold_mode, n_repeats=2, n_folds=5), splits,
        )
        diff = generate_cold_node_cv_splits(dataset, cold_mode=cold_mode, n_repeats=2, n_folds=5, base_seed=2099)
        assert diff.splits_sha256 != splits.splits_sha256

        path = tmp_path / f"{dataset.dataset_name}_{cold_mode}.npz"
        save_splits(splits, path)
        _assert_same_splits(load_splits(path, expected_dataset_sha256=dataset.dataset_sha256), splits)

        seqs = dataset.ligand_seqs if cold_mode == "ligand" else dataset.receptor_seqs
        n_pos = len(dataset.positive_pairs)
        pos_set = set(map(tuple, dataset.positive_pairs.tolist()))
        for r in range(splits.n_repeats):
            neg_set = set(map(tuple, splits.neg_pairs[r].tolist()))
            assert len(neg_set) == n_pos and neg_set.isdisjoint(pos_set)
            for f in range(splits.n_folds):
                fold = get_fold_data(dataset, splits, r, f)
                test_p, test_y = fold["test_outer_pairs"], fold["test_outer_labels"]
                outer_p, outer_y = fold["train_outer_pairs"], fold["train_outer_labels"]
                inner_p, inner_y = fold["train_inner_pairs"], fold["train_inner_labels"]
                val_p, val_y = fold["val_inner_pairs"], fold["val_inner_labels"]

                # Exact 1:1 balance in every test fold and both classes everywhere
                assert np.count_nonzero(test_y == 1) == np.count_nonzero(test_y == 0) > 0
                assert set(outer_y.tolist()) == set(inner_y.tolist()) == set(val_y.tolist()) == {0, 1}

                # Strict ZERO node AND exact-sequence overlap at BOTH outer and inner levels
                assert set(test_p[:, role_col].tolist()).isdisjoint(set(outer_p[:, role_col].tolist()))
                assert set(val_p[:, role_col].tolist()).isdisjoint(set(inner_p[:, role_col].tolist()))
                assert {seqs[i] for i in test_p[:, role_col]}.isdisjoint({seqs[i] for i in outer_p[:, role_col]})
                assert {seqs[i] for i in val_p[:, role_col]}.isdisjoint({seqs[i] for i in inner_p[:, role_col]})


def test_cold_both_invariants_and_outer_train_mask_round_trip(synthetic_families, d1_dataset, tmp_path):
    for dataset in (synthetic_families, d1_dataset):
        splits = generate_cold_node_cv_splits(dataset, cold_mode="both", n_repeats=2, n_folds=5)
        n_pos = len(dataset.positive_pairs)
        assert splits.outer_train_mask is not None
        assert splits.outer_train_mask.shape == (2, 5, 2 * n_pos)
        assert splits.outer_train_mask.dtype == np.bool_
        assert (splits.fold_ids == -1).any()

        # Determinism & round-trip
        _assert_same_splits(generate_cold_node_cv_splits(dataset, cold_mode="both", n_repeats=2, n_folds=5), splits)
        path = tmp_path / f"{dataset.dataset_name}_cold_both.npz"
        save_splits(splits, path)
        loaded = load_splits(path, expected_dataset_sha256=dataset.dataset_sha256)
        _assert_same_splits(loaded, splits)

        pos_set = set(map(tuple, dataset.positive_pairs.tolist()))
        for r in range(splits.n_repeats):
            neg_set = set(map(tuple, splits.neg_pairs[r].tolist()))
            assert len(neg_set) == n_pos and neg_set.isdisjoint(pos_set)
            for f in range(splits.n_folds):
                fold = get_fold_data(dataset, loaded, r, f)
                test_p, test_y = fold["test_outer_pairs"], fold["test_outer_labels"]
                outer_p, outer_y = fold["train_outer_pairs"], fold["train_outer_labels"]
                inner_p, inner_y = fold["train_inner_pairs"], fold["train_inner_labels"]
                val_p, val_y = fold["val_inner_pairs"], fold["val_inner_labels"]

                # Exact 1:1 balance in both test_outer and train_outer
                assert np.count_nonzero(test_y == 1) == np.count_nonzero(test_y == 0) > 0
                assert np.count_nonzero(outer_y == 1) == np.count_nonzero(outer_y == 0) > 0
                assert set(inner_y.tolist()) == set(val_y.tolist()) == {0, 1}
                # Cross-block pairs excluded -> train_outer + test_outer < 2*N_pos
                assert len(test_p) + len(outer_p) < 2 * n_pos
                assert len(inner_p) + len(val_p) == len(outer_p)

                # STRICT COLD-BOTH: ZERO ligand overlap AND ZERO receptor overlap!
                assert set(test_p[:, 0].tolist()).isdisjoint(set(outer_p[:, 0].tolist()))
                assert set(test_p[:, 1].tolist()).isdisjoint(set(outer_p[:, 1].tolist()))
                assert {dataset.ligand_seqs[i] for i in test_p[:, 0]}.isdisjoint(
                    {dataset.ligand_seqs[i] for i in outer_p[:, 0]}
                )
                assert {dataset.receptor_seqs[i] for i in test_p[:, 1]}.isdisjoint(
                    {dataset.receptor_seqs[i] for i in outer_p[:, 1]}
                )
                # Inner val is cold-ligand relative to train_inner
                assert set(val_p[:, 0].tolist()).isdisjoint(set(inner_p[:, 0].tolist()))

    # Tampering with outer_train_mask must fail SHA-256 verification
    tampered_path = tmp_path / "tampered_cold_both.npz"
    splits = generate_cold_node_cv_splits(synthetic_families, cold_mode="both", n_repeats=1, n_folds=5)
    save_splits(splits, tampered_path)
    with np.load(tampered_path, allow_pickle=False) as archive:
        fields = dict(archive)
    fields["outer_train_mask"][0, 0, 0] = ~fields["outer_train_mask"][0, 0, 0]
    np.savez(tampered_path, **fields)
    with pytest.raises(ValueError, match="splits_sha256 mismatch"):
        load_splits(tampered_path)

    # get_fold_data fails fast if outer_train_mask overlaps test_outer or drops val_inner
    bad_overlap = splits.outer_train_mask.copy()
    test_idx = int(np.flatnonzero(splits.fold_ids[0] == 0)[0])
    bad_overlap[0, 0, test_idx] = True
    with pytest.raises(ValueError, match="train_outer overlaps test_outer"):
        get_fold_data(synthetic_families, replace(splits, outer_train_mask=bad_overlap), 0, 0)

    bad_val = splits.outer_train_mask.copy()
    val_idx = int(np.flatnonzero(splits.inner_val_mask[0, 0])[0])
    bad_val[0, 0, val_idx] = False
    with pytest.raises(ValueError, match="val_inner is not a subset of train_outer"):
        get_fold_data(synthetic_families, replace(splits, outer_train_mask=bad_val), 0, 0)


@pytest.mark.parametrize("cluster_mode", ["pair", "ligand", "receptor"])
def test_seq_cluster_cv_splits_synthetic_all_modes(synthetic_families, cluster_mode, tmp_path):
    l_clust = cluster_sequences_by_identity(synthetic_families.ligand_seqs, 0.40)
    r_clust = cluster_sequences_by_identity(synthetic_families.receptor_seqs, 0.40)
    # 25 families + 1 degree-0 ligand = 26 ligand clusters; 25 families + 1 degree-0 receptor = 26 receptor clusters
    assert len(np.unique(l_clust)) == 26 and len(np.unique(r_clust)) == 26

    splits = generate_seq_cluster_cv_splits(
        synthetic_families, identity_threshold=0.40, cluster_mode=cluster_mode, n_repeats=2, n_folds=5,
    )
    _assert_same_splits(
        generate_seq_cluster_cv_splits(
            synthetic_families, identity_threshold=0.40, cluster_mode=cluster_mode, n_repeats=2, n_folds=5,
        ),
        splits,
    )
    path = tmp_path / f"cluster_{cluster_mode}.npz"
    save_splits(splits, path)
    _assert_same_splits(load_splits(path, expected_dataset_sha256=synthetic_families.dataset_sha256), splits)

    pos_cluster_pairs = {(int(l_clust[l]), int(r_clust[r])) for l, r in synthetic_families.positive_pairs}
    for r in range(splits.n_repeats):
        if cluster_mode == "pair":
            neg_cluster_pairs = {(int(l_clust[l]), int(r_clust[r])) for l, r in splits.neg_pairs[r]}
            assert neg_cluster_pairs.isdisjoint(pos_cluster_pairs)
        for f in range(splits.n_folds):
            fold = get_fold_data(synthetic_families, splits, r, f)
            partitions = ("train_inner", "val_inner", "test_outer")
            for name in partitions:
                assert set(fold[f"{name}_labels"].tolist()) == {0, 1}
            if cluster_mode == "pair":
                groups = [
                    {(int(l_clust[l]), int(r_clust[r])) for l, r in fold[f"{name}_pairs"]}
                    for name in partitions
                ]
                assert all(a.isdisjoint(b) for a, b in combinations(groups, 2))
            elif cluster_mode == "ligand":
                groups = [set(l_clust[fold[f"{name}_pairs"][:, 0]].tolist()) for name in partitions]
                assert all(a.isdisjoint(b) for a, b in combinations(groups, 2))
            else:
                groups = [set(r_clust[fold[f"{name}_pairs"][:, 1]].tolist()) for name in partitions]
                assert all(a.isdisjoint(b) for a, b in combinations(groups, 2))


def test_seq_cluster40_on_real_d1_human(d1_dataset):
    l_clust = cluster_sequences_by_identity(d1_dataset.ligand_seqs, 0.40)
    r_clust = cluster_sequences_by_identity(d1_dataset.receptor_seqs, 0.40)
    splits_lig = generate_seq_cluster_cv_splits(
        d1_dataset, identity_threshold=0.40, cluster_mode="ligand", n_repeats=1, n_folds=5,
    )
    splits_pair = generate_seq_cluster_cv_splits(
        d1_dataset, identity_threshold=0.40, cluster_mode="pair", n_repeats=1, n_folds=5,
    )
    for f in range(5):
        fold_l = get_fold_data(d1_dataset, splits_lig, 0, f)
        assert set(l_clust[fold_l["test_outer_pairs"][:, 0]].tolist()).isdisjoint(
            set(l_clust[fold_l["train_outer_pairs"][:, 0]].tolist())
        )
        assert set(l_clust[fold_l["val_inner_pairs"][:, 0]].tolist()).isdisjoint(
            set(l_clust[fold_l["train_inner_pairs"][:, 0]].tolist())
        )

        fold_p = get_fold_data(d1_dataset, splits_pair, 0, f)
        test_cp = {(int(l_clust[l]), int(r_clust[r])) for l, r in fold_p["test_outer_pairs"]}
        train_cp = {(int(l_clust[l]), int(r_clust[r])) for l, r in fold_p["train_outer_pairs"]}
        assert test_cp.isdisjoint(train_cp)


def test_current_frozen_splits_match_verified_manifest():
    import json
    proof=json.loads((ROOT/'outputs/current/retained_main_validation.json').read_text())['proof']
    for key,item in proof.items():
        ds=load_canonical(PROCESSED/key);sp=load_splits(PROCESSED/key/'splits.npz',ds.dataset_sha256)
        assert sp.splits_sha256==item['splits_sha256'] and sp.n_repeats==20 and sp.n_folds==5


def test_graph_and_cv_runner_compatibility_with_cold_both(synthetic_families, tmp_path):
    splits = generate_cold_node_cv_splits(synthetic_families, cold_mode="both", n_repeats=1, n_folds=5)
    n_l, n_r = len(synthetic_families.ligand_ids), len(synthetic_families.receptor_ids)
    l_emb = torch.randn(n_l, 8, generator=torch.Generator().manual_seed(7))
    r_emb = torch.randn(n_r, 8, generator=torch.Generator().manual_seed(8))
    base_graph = build_hetero_graph(l_emb, r_emb, np.empty((0, 2), dtype=np.int64), sim_top_k=3)

    for f in range(splits.n_folds):
        fold = get_fold_data(synthetic_families, splits, 0, f)
        outer_graph = base_graph.with_interactions(fold["train_outer_pos_pairs"])
        inner_graph = base_graph.with_interactions(fold["train_inner_pos_pairs"])
        test_l = set(fold["test_outer_pairs"][:, 0].tolist())
        test_r = set(fold["test_outer_pairs"][:, 1].tolist())
        # Cold-both test nodes must have ZERO incident interaction edges in outer_graph and inner_graph
        for graph in (outer_graph, inner_graph):
            assert test_l.isdisjoint(set(graph.lr_edge_index[0].tolist()))
            assert test_r.isdisjoint(set(graph.lr_edge_index[1].tolist()))
            assert test_l.isdisjoint(set(graph.rl_edge_index[1].tolist()))
            assert test_r.isdisjoint(set(graph.rl_edge_index[0].tolist()))

    # End-to-end smoke check with run_cv_experiment on cold_both archive (fold_ids contains -1)
    processed = tmp_path / "processed"
    save_canonical(synthetic_families, processed / synthetic_families.dataset_name)
    splits_path = tmp_path / "cold_both.npz"
    save_splits(splits, splits_path)
    config = tmp_path / "datasets.yaml"
    config.write_text(yaml.safe_dump({"processed_root": str(processed), "datasets": {synthetic_families.dataset_name: {}}}))

    def composition(sequences):
        return np.array([[seq.count(aa) / len(seq) for aa in "ACDEFGHIKLMNPQRSTVWY"] for seq in sequences], dtype=np.float32)

    features = FeatureBundle(
        synthetic_families.dataset_name, synthetic_families.dataset_sha256, "composition", False, 20, 0,
        composition(synthetic_families.ligand_seqs), composition(synthetic_families.receptor_seqs),
        None, None, None, None, {},
    )
    h5_path = tmp_path / "features.h5"
    save_feature_bundle(features, h5_path)
    out = tmp_path / "run"
    summary = run_cv_experiment(
        synthetic_families.dataset_name, h5_path, out, config, ROOT / "configs/model_default.yaml",
        device_str="cpu", splits_path=splits_path,
        overrides={
            "model": {"mode": "seq_only", "use_residue_branch": False, "seq_hidden_dim": 8},
            "training": {"epochs": 1, "batch_size": 64, "refit_outer": False},
        },
    )
    assert summary["splits_sha256"] == splits.splits_sha256
    assert summary["completed_folds"] == [f"r00_f{f}" for f in range(splits.n_folds)]
    for f, stem in enumerate(summary["completed_folds"]):
        expected = get_fold_data(synthetic_families, splits, 0, f)
        with np.load(out / "folds" / f"{stem}_preds.npz", allow_pickle=False) as preds:
            np.testing.assert_array_equal(preds["test_pairs"], expected["test_outer_pairs"], strict=True)
            np.testing.assert_array_equal(preds["test_labels"], expected["test_outer_labels"], strict=True)


def test_invalid_arguments_fail_fast(synthetic_families):
    with pytest.raises(ValueError, match="cold_mode"):
        generate_cold_node_cv_splits(synthetic_families, cold_mode="invalid")
    with pytest.raises(ValueError, match="cluster_mode"):
        generate_seq_cluster_cv_splits(synthetic_families, cluster_mode="both")
    with pytest.raises(ValueError, match="n_repeats"):
        generate_cold_node_cv_splits(synthetic_families, cold_mode="ligand", n_repeats=0)
    with pytest.raises(ValueError, match="n_folds"):
        generate_cold_node_cv_splits(synthetic_families, cold_mode="ligand", n_folds=1)
    with pytest.raises(ValueError, match="inner_val_ratio"):
        generate_cold_node_cv_splits(synthetic_families, cold_mode="both", inner_val_ratio=0.0)
