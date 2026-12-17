from itertools import combinations, product
from pathlib import Path

import numpy as np
import pytest
import yaml

from crlm_lr.data.schema import CanonicalDataset, canonical_sha256, load_canonical, save_canonical
from crlm_lr.data.splits import (
    generate_cv_splits,
    generate_seq_grouped_cv_splits,
    get_fold_data,
    load_splits,
    save_splits,
)
from crlm_lr.features.store import FeatureBundle, save_feature_bundle
from crlm_lr.training.cv_runner import run_cv_experiment


ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data/processed"


def _dataset(ligand_seqs, receptor_seqs, positives):
    ligand_ids = [f"L{i}" for i in range(len(ligand_seqs))]
    receptor_ids = [f"R{i}" for i in range(len(receptor_seqs))]
    pairs = np.array(positives, dtype=np.int64)
    sha = canonical_sha256(ligand_ids, receptor_ids, ligand_seqs, receptor_seqs, pairs)
    return CanonicalDataset(
        "synthetic", "Synthetic interactions", "synthetic", ligand_ids, receptor_ids,
        ligand_seqs, receptor_seqs, ligand_ids, receptor_ids, pairs, sha, {},
    )


@pytest.fixture(scope="module")
def aliases():
    sequences = ["".join(chars) for chars in list(product("ACDE", repeat=3))[:30]]
    role_seqs = [seq for seq in sequences for _ in range(2)]
    positives = [(2 * i, 2 * ((i + 1) % len(sequences))) for i in range(len(sequences))]
    positives += [(l + 1, r) for l, r in positives[:20]]
    return _dataset(role_seqs, role_seqs, positives)


def _sequence_pairs(dataset, pairs):
    return {(dataset.ligand_seqs[l], dataset.receptor_seqs[r]) for l, r in pairs}


def _assert_fold_invariants(dataset, splits):
    positive_groups = _sequence_pairs(dataset, dataset.positive_pairs)
    for r, negatives in enumerate(splits.neg_pairs):
        assert len(set(map(tuple, negatives))) == len(negatives) == len(dataset.positive_pairs)
        negative_groups = _sequence_pairs(dataset, negatives)
        assert negative_groups.isdisjoint(positive_groups)
        np.testing.assert_array_equal(np.unique(splits.fold_ids[r]), np.arange(splits.n_folds))
        for f in range(splits.n_folds):
            fold = get_fold_data(dataset, splits, r, f)
            partitions = ("train_inner", "val_inner", "test_outer")
            groups = [_sequence_pairs(dataset, fold[f"{name}_pairs"]) for name in partitions]
            assert all(a.isdisjoint(b) for a, b in combinations(groups, 2)), (r, f)
            assert set.union(*groups) == positive_groups | negative_groups
            assert sum(len(fold[f"{name}_pairs"]) for name in partitions) == 2 * len(negatives)
            for name in partitions:
                assert set(fold[f"{name}_labels"]) == {0, 1}, (r, f, name)


def _assert_same_splits(actual, expected):
    for field, value in vars(expected).items():
        if isinstance(value, np.ndarray):
            np.testing.assert_array_equal(getattr(actual, field), value, strict=True, err_msg=field)
        else:
            assert getattr(actual, field) == value, field


def test_grouped_splits_keep_id_aliases_together_and_exclude_positive_aliases(aliases):
    positive_groups = _sequence_pairs(aliases, aliases.positive_pairs)
    assert len(positive_groups) == 30 < len(aliases.positive_pairs)
    assert (0, 3) not in set(map(tuple, aliases.positive_pairs))
    assert _sequence_pairs(aliases, [(0, 3)]) <= positive_groups
    assert _sequence_pairs(aliases, [(2, 0)]).isdisjoint(positive_groups)

    splits = generate_seq_grouped_cv_splits(aliases, n_repeats=3, n_folds=5)
    _assert_fold_invariants(aliases, splits)
    candidates = [(l, r) for l, r in product(range(len(aliases.ligand_ids)), range(len(aliases.receptor_ids)))
                  if (aliases.ligand_seqs[l], aliases.receptor_seqs[r]) not in positive_groups]
    np.testing.assert_array_equal(splits.repeat_seeds, [2026, 2027, 2028])
    for seed, negatives in zip(splits.repeat_seeds, splits.neg_pairs, strict=True):
        indices = np.random.RandomState(seed).choice(len(candidates), size=len(negatives), replace=False)
        np.testing.assert_array_equal(negatives, np.array(candidates)[indices])
    _assert_same_splits(generate_seq_grouped_cv_splits(aliases, n_repeats=3, n_folds=5), splits)


@pytest.mark.parametrize(("options", "message"), [
    ({"n_repeats": 0}, "n_repeats"), ({"n_folds": 1}, "n_folds"),
    ({"n_folds": 31}, "positive sequence group"),
    ({"inner_val_ratio": 0.0}, "inner_val_ratio"), ({"inner_val_ratio": 1.0}, "inner_val_ratio"),
    ({"inner_val_ratio": 0.01}, "inner split requires at least 100 sequence groups per class"),
])
def test_grouped_splits_reject_invalid_fold_requirements(aliases, options, message):
    with pytest.raises(ValueError, match=message):
        generate_seq_grouped_cv_splits(aliases, **{"n_repeats": 1, **options})


def test_grouped_splits_fail_when_positive_aliases_leave_too_few_negatives():
    dataset = _dataset(
        ["A", "A", "A", "C"], ["A", "A", "A", "C"],
        [(0, 0), (0, 1), (1, 0), (1, 1), (2, 0), (2, 1), (3, 3)],
    )
    with pytest.raises(ValueError, match="need 7 working negatives, have 6"):
        generate_seq_grouped_cv_splits(dataset, n_repeats=1, n_folds=2)


def test_human_sequence_groups_are_disjoint_and_round_trip(tmp_path):
    dataset = load_canonical(PROCESSED / "d1_human")
    splits = generate_seq_grouped_cv_splits(dataset, n_repeats=2, n_folds=5)
    _assert_fold_invariants(dataset, splits)
    _assert_same_splits(generate_seq_grouped_cv_splits(dataset, n_repeats=2, n_folds=5), splits)
    path = tmp_path / "grouped.npz"
    save_splits(splits, path)
    _assert_same_splits(load_splits(path, dataset.dataset_sha256), splits)


def test_current_heart_split_digest_is_locked():
    import json
    ds=load_canonical(PROCESSED/'d3_mouse_heart');sp=load_splits(PROCESSED/'d3_mouse_heart/splits.npz',ds.dataset_sha256)
    proof=json.loads((ROOT/'outputs/current/retained_main_validation.json').read_text())['proof']['d3_mouse_heart']
    assert sp.splits_sha256==proof['splits_sha256']


def test_cv_runner_loads_grouped_archive_and_scores_its_held_out_pairs(aliases, tmp_path):
    processed = tmp_path / "processed"
    save_canonical(aliases, processed / aliases.dataset_name)
    legacy = generate_cv_splits(aliases, n_repeats=1, n_folds=2)
    save_splits(legacy, processed / aliases.dataset_name / "splits.npz")
    from crlm_lr.data.strict_protocol import generate_strict_cv_splits
    grouped = generate_strict_cv_splits(aliases, n_repeats=1, n_folds=5)
    grouped_path = tmp_path / "grouped.npz"
    save_splits(grouped, grouped_path)
    config = tmp_path / "datasets.yaml"
    config.write_text(yaml.safe_dump({"processed_root": str(processed), "datasets": {aliases.dataset_name: {}}}))

    def composition(sequences):
        return np.array([[seq.count(aa) / len(seq) for aa in "ACDE"] for seq in sequences], dtype=np.float32)

    features = FeatureBundle(
        aliases.dataset_name, aliases.dataset_sha256, "composition", False, 4, 0,
        composition(aliases.ligand_seqs), composition(aliases.receptor_seqs), None, None, None, None, {},
    )
    h5_path = tmp_path / "features.h5"
    save_feature_bundle(features, h5_path)
    out = tmp_path / "run"
    summary = run_cv_experiment(
        aliases.dataset_name, h5_path, out, config, ROOT / "configs/model_default.yaml",
        device_str="cpu", splits_path=grouped_path,
        overrides={"model": {"mode": "seq_only", "use_residue_branch": False, "seq_hidden_dim": 8},
                   "training": {"epochs": 1, "batch_size": 64, "refit_outer": False}},
    )
    assert summary["splits_sha256"] == grouped.splits_sha256 != legacy.splits_sha256
    assert summary["completed_folds"] == [f"r00_f{f}" for f in range(grouped.n_folds)]
    for f, stem in enumerate(summary["completed_folds"]):
        expected = get_fold_data(aliases, grouped, 0, f)
        with np.load(out / "folds" / f"{stem}_preds.npz", allow_pickle=False) as predictions:
            np.testing.assert_array_equal(predictions["test_pairs"], expected["test_outer_pairs"], strict=True)
            np.testing.assert_array_equal(predictions["test_labels"], expected["test_outer_labels"], strict=True)
