from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from crlm_lr.data.schema import load_canonical
from crlm_lr.data.splits import get_fold_data, load_splits
from crlm_lr.graph.builder import (
    _scales_from_cosine,
    build_hetero_graph,
    build_multiscale_sim_matrices,
    build_similarity_edges,
)
from crlm_lr.graph.edge_masking import mask_supervision_edges
from crlm_lr.models.crlm_model import CRLMModel
from crlm_lr.models import graph_branch
from crlm_lr.models.graph_branch import HeteroGraphBranch, compute_hetero_relational_features


HEART = Path(__file__).resolve().parents[1] / "data/processed/d3_mouse_heart"


@pytest.fixture(scope="module")
def heart():
    dataset = load_canonical(HEART)
    splits = load_splits(HEART / "splits.npz", dataset.dataset_sha256)

    def composition(sequences):
        return torch.tensor([
            [seq.count(aa) / len(seq) for aa in "ACDEFGHIKLMNPQRSTVWY"] for seq in sequences
        ], dtype=torch.float32)

    return dataset, splits, composition(dataset.ligand_seqs), composition(dataset.receptor_seqs)


def test_all_heart_fold_graphs_exclude_held_out_positives(heart):
    dataset, splits, ligand, receptor = heart
    sequence_graph = build_hetero_graph(ligand, receptor, np.empty((0, 2), dtype=np.int64), sim_top_k=3)
    for repeat in range(splits.n_repeats):
        for fold_id in range(splits.n_folds):
            fold = get_fold_data(dataset, splits, repeat, fold_id)
            test = set(map(tuple, fold["test_outer_pairs"][fold["test_outer_labels"] == 1]))
            val = set(map(tuple, fold["val_inner_pairs"][fold["val_inner_labels"] == 1]))
            assert val and test
            for stage, held_out in (("outer", test), ("inner", test | val)):
                train = fold[f"train_{stage}_pos_pairs"]
                graph = sequence_graph.with_interactions(train)
                expected = set(map(tuple, train))
                for edges in (graph.lr_edge_index, graph.rl_edge_index.flip(0)):
                    actual = set(map(tuple, edges.T.tolist()))
                    assert actual.isdisjoint(held_out), (repeat, fold_id, stage)
                    assert actual == expected and edges.size(1) == len(expected), (repeat, fold_id, stage)


def test_batch_mask_removes_only_supervision_in_both_directions(heart):
    dataset, splits, ligand, receptor = heart
    train = get_fold_data(dataset, splits, 0, 0)["train_inner_pos_pairs"]
    graph = build_hetero_graph(ligand, receptor, train, use_sim_edges=False)
    batch = torch.from_numpy(train[::5])
    keep = torch.arange(len(train)) % 5 != 0
    expected = graph.lr_edge_index[:, keep]
    batch_set = set(map(tuple, batch.tolist()))

    for dropout, training in ((0.0, True), (1.0, False)):
        lr, rl = mask_supervision_edges(graph.lr_edge_index, batch, graph.num_receptors, dropout, training)
        assert torch.equal(lr, expected)
        assert torch.equal(rl, lr.flip(0))
        assert batch_set.isdisjoint(map(tuple, lr.T.tolist()))
        assert batch_set.isdisjoint(map(tuple, rl.flip(0).T.tolist()))

    torch.manual_seed(4)
    lr, rl = mask_supervision_edges(graph.lr_edge_index, batch, graph.num_receptors, edge_dropout=0.5)
    assert 0 < lr.size(1) < expected.size(1)
    assert set(map(tuple, lr.T.tolist())).issubset(map(tuple, expected.T.tolist()))
    assert torch.equal(rl, lr.flip(0))
    empty_lr, empty_rl = mask_supervision_edges(graph.lr_edge_index, batch, graph.num_receptors, 1.0)
    assert empty_lr.shape == empty_rl.shape == (2, 0)


def test_masked_degree_one_nodes_receive_similarity_gradients(heart):
    dataset, splits, ligand, receptor = heart
    train = get_fold_data(dataset, splits, 0, 0)["train_inner_pos_pairs"]
    graph = build_hetero_graph(ligand, receptor, train, sim_top_k=3)
    l, r = graph.lr_edge_index
    singleton = (l.bincount()[l] == 1) & (r.bincount()[r] == 1)
    cold_pair = graph.lr_edge_index[:, singleton].T[:1]
    assert cold_pair.shape == (1, 2)
    cold_l, cold_r = cold_pair[0]
    lr, rl = mask_supervision_edges(graph.lr_edge_index, cold_pair, graph.num_receptors)
    assert not (lr[0] == cold_l).any() and not (lr[1] == cold_r).any()
    assert torch.equal(rl, lr.flip(0))

    torch.manual_seed(11)
    branch = HeteroGraphBranch(ligand.size(1), hidden_dim=8, num_layers=1, dropout=0)
    l_features = ligand.clone().requires_grad_()
    r_features = receptor.clone().requires_grad_()
    z_l, z_r, relational = branch.encode_nodes_and_rel(l_features, r_features, lr, graph)
    assert torch.isfinite(z_l).all() and torch.isfinite(z_r).all()
    branch.score_pairs(z_l, z_r, relational, cold_pair).sum().backward()
    for cold, similarities, features in (
        (cold_l, graph.sim_ll_15_rn, l_features), (cold_r, graph.sim_rr_15_rn, r_features),
    ):
        neighbors = torch.where(similarities[cold] > 0)[0]
        assert neighbors.numel() and (neighbors != cold).all()
        gradients = features.grad[neighbors]
        assert torch.isfinite(gradients).all() and (gradients.abs().sum(dim=1) > 0).all()


def test_top_k_similarity_union_threshold_and_incoming_weights():
    # With k=1, nodes 0 and 2 both choose node 1. Node 3 has no eligible neighbor.
    emb = torch.tensor([[1., 0.], [0.8, 0.6], [0., 1.], [-1., -1.]])
    edges, weight = build_similarity_edges(emb, top_k=1, min_cosine=0.5, zscore_center=False)
    actual = {tuple(pair): w for pair, w in zip(edges.T.tolist(), weight.tolist())}
    assert edges.dtype == torch.int64 and weight.dtype == torch.float32
    assert edges.shape == (2, 4) and weight.shape == (4,)
    assert actual == pytest.approx({(0, 1): 0.75, (2, 1): 0.25, (1, 0): 1., (1, 2): 1.})

    # A cosine exactly at the threshold gets the positive floor in both directions.
    edges, weight = build_similarity_edges(torch.eye(2), top_k=10, min_cosine=0, zscore_center=False)
    assert set(map(tuple, edges.T.tolist())) == {(0, 1), (1, 0)}
    torch.testing.assert_close(weight, torch.ones(2))
    edges, weight = build_similarity_edges(torch.eye(2), top_k=10, min_cosine=0.1, zscore_center=False)
    assert edges.shape == (2, 0) and weight.shape == (0,)


@pytest.mark.parametrize("pairs", [
    torch.tensor([0, 1]), torch.tensor([[0, 0, 0]]), torch.tensor([[-1, 0]]),
    torch.tensor([[2, 0]]), torch.tensor([[0, 3]]), torch.tensor([[0.1, 0.0]]),
    np.array([[0, 1], [0, 1]]),
])
def test_invalid_training_pairs_raise(pairs):
    with pytest.raises(ValueError, match="train_pos_pairs"):
        build_hetero_graph(torch.ones(2, 4), torch.ones(3, 4), pairs)


@pytest.mark.parametrize(("emb", "top_k"), [
    (torch.ones(1, 4), 1), (torch.ones(2, 4), 0),
    (torch.tensor([[1.], [torch.nan]]), 1), (torch.tensor([[torch.inf], [1.]]), 1),
])
def test_invalid_similarity_inputs_raise(emb, top_k):
    with pytest.raises(ValueError):
        build_similarity_edges(emb, top_k)


def test_zscore_similarity_removes_role_shift_and_scale():
    torch.manual_seed(97)
    embeddings = torch.randn(35, 8)
    transformed = embeddings * torch.arange(1, 9) + torch.arange(8) * 7
    edges, weights = build_similarity_edges(embeddings, 6)
    shifted_edges, shifted_weights = build_similarity_edges(transformed, 6)
    assert torch.equal(edges, shifted_edges)
    torch.testing.assert_close(weights, shifted_weights, atol=1e-6, rtol=1e-5)
    matrices = build_multiscale_sim_matrices(embeddings, True, top_k=6)
    shifted = build_multiscale_sim_matrices(transformed, True, top_k=6)
    for matrix, changed in zip(matrices, shifted):
        assert matrix.dtype == torch.float32 and matrix.shape == (35, 35)
        assert torch.isfinite(matrix).all() and (matrix.diag() == 0).all()
        torch.testing.assert_close(matrix, changed, atol=1e-6, rtol=1e-5)
    for row_normalized in matrices[:3]:
        sums = row_normalized.sum(1)
        torch.testing.assert_close(sums[sums > 0], torch.ones_like(sums[sums > 0]))
    torch.testing.assert_close(matrices[3], matrices[3].T)
    assert not torch.equal(matrices[0], matrices[1])
    assert not torch.equal(matrices[1], matrices[2])
    changed_middle = build_multiscale_sim_matrices(embeddings, True, top_k=2)
    assert not torch.equal(matrices[1], changed_middle[1])
    torch.testing.assert_close(matrices[2], changed_middle[2])


@pytest.mark.parametrize("embeddings", [torch.ones(2, 4), torch.eye(2)])
def test_two_node_and_constant_similarity_is_finite(embeddings):
    edges, weights = build_similarity_edges(embeddings, 15)
    assert edges.shape[0] == 2 and torch.isfinite(weights).all()
    for matrix in build_multiscale_sim_matrices(embeddings, True):
        assert torch.isfinite(matrix).all()


def test_dense_similarity_respects_threshold_and_float32_under_autocast():
    emb = torch.tensor([[1., 0.], [0.8, 0.6], [0., 1.], [-1., -1.]])
    with torch.autocast("cpu", dtype=torch.bfloat16):
        graph = build_hetero_graph(emb, emb, torch.tensor([[0, 1]]), sim_min_cosine=0.7, zscore_similarity=False)
        features = compute_hetero_relational_features(graph.lr_edge_index, graph)
    expected = {(0, 1), (1, 0)}
    assert set(map(tuple, graph.ll_edge_index.T.tolist())) == expected
    for name, matrix in vars(graph).items():
        if name.startswith("sim_"):
            assert matrix.dtype == torch.float32 and set(map(tuple, matrix.nonzero().tolist())) == expected
    assert features.dtype == torch.float32
    torch.testing.assert_close(features, compute_hetero_relational_features(graph.lr_edge_index, graph), rtol=0, atol=0)


@pytest.mark.parametrize("use_sim_edges", [False, True])
def test_graph_moves_all_tensors_and_reuses_similarities_with_new_interactions(use_sim_edges):
    torch.manual_seed(87)
    ligand, receptor = torch.randn(5, 4), torch.randn(7, 4)
    pairs = torch.tensor([[0, 0], [0, 2], [1, 1], [3, 5]])
    graph = build_hetero_graph(ligand, receptor, pairs[:2], use_sim_edges=use_sim_edges)
    moved = graph.to(torch.device("meta"))
    updated = graph.to(torch.device("cpu")).with_interactions(pairs[2:])
    rebuilt = build_hetero_graph(ligand, receptor, pairs[2:], use_sim_edges=use_sim_edges)
    assert (updated.num_ligands, updated.num_receptors) == (moved.num_ligands, moved.num_receptors) == (5, 7)
    assert torch.equal(graph.lr_edge_index, pairs[:2].T)
    assert torch.equal(updated.lr_edge_index, pairs[2:].T)
    assert torch.equal(updated.rl_edge_index, pairs[2:].T.flip(0))
    for name, value in vars(graph).items():
        if isinstance(value, torch.Tensor):
            moved_value = getattr(moved, name)
            assert moved_value.is_meta and moved_value.shape == value.shape and moved_value.dtype == value.dtype
            torch.testing.assert_close(getattr(updated, name), getattr(rebuilt, name), rtol=0, atol=0)
            if name.startswith(("sim_", "ll_", "rr_")):
                assert getattr(updated, name) is value
    model = CRLMModel(4, mode="graph_only", graph_hidden_dim=8, use_sim_edges=use_sim_edges).eval()
    with torch.inference_mode():
        scores = model(ligand, receptor, pairs, updated)["graph_logit"]
        reference = model(ligand, receptor, pairs, rebuilt)["graph_logit"]
    torch.testing.assert_close(scores, reference, rtol=0, atol=0)


@pytest.mark.parametrize("field", ["sim_ll_15_rn", "sim_rr_p16"])
def test_similarity_scoring_requires_dense_similarity_matrices(field):
    ligand, receptor = torch.eye(4), torch.eye(4)
    pairs = torch.tensor([[0, 1], [1, 0]])
    graph = replace(build_hetero_graph(ligand, receptor, pairs), **{field: None})
    model = CRLMModel(4, mode="graph_only", graph_hidden_dim=8, use_sim_edges=True).eval()
    with torch.inference_mode(), pytest.raises(ValueError, match="similarity features require a graph"):
        model(ligand, receptor, pairs, graph)


@pytest.mark.parametrize(("top_k", "duplicate"), [(5, 0), (30, 2)])
def test_scales_from_cosine_deduplicate_equal_neighbor_counts(top_k, duplicate):
    emb = torch.nn.functional.normalize(torch.rand(35, 8, generator=torch.Generator().manual_seed(91)))
    scales = _scales_from_cosine(emb @ emb.T, top_k, 0.0)
    assert scales[1] is scales[duplicate]
    assert not torch.equal(scales[0], scales[2])
    for matrix in scales[:3]:
        torch.testing.assert_close(matrix.sum(1), torch.ones(len(emb)))
        assert torch.count_nonzero(matrix.diag()) == 0


@pytest.mark.parametrize("edge_dropout", [0.0, 0.25, 0.75])
def test_masked_relational_channels_ignore_original_supervision_edges(monkeypatch, edge_dropout):
    torch.manual_seed(101)
    ligand, receptor = torch.randn(6, 5), torch.randn(7, 5)
    supervision = torch.tensor([[0, 0], [1, 2], [4, 5]])
    negatives = torch.tensor([[0, 2], [1, 4], [4, 6]])
    context = torch.tensor([[0, 1], [1, 1], [2, 2], [3, 4], [4, 4], [5, 6]])
    graph = build_hetero_graph(ligand, receptor, torch.cat((context, supervision)), sim_top_k=3)
    orig_e = graph.lr_edge_index.size(1)
    expected_scale = 1.0 / max((1.0 - 0.5 * len(supervision) / max(orig_e, 1)) * (1.0 - edge_dropout), 0.5)
    observed = []

    def observe_relational(lr_edge_index, graph, use_sim_edges=True, inv_scale=1.0, pair_indices=None):
        result = compute_hetero_relational_features(lr_edge_index, graph, use_sim_edges, inv_scale, pair_indices)
        observed.append((lr_edge_index, inv_scale, result))
        return result

    monkeypatch.setattr(graph_branch, "compute_hetero_relational_features", observe_relational)
    model = CRLMModel(5, mode="graph_only", graph_hidden_dim=8, graph_dropout=0).train()
    invalid_cached = torch.full((6, 7, 21), torch.nan)
    for batch, unmasked in ((supervision, context), (negatives, torch.cat((context, supervision)))):
        torch.manual_seed(5)
        with torch.no_grad():
            scores = model(ligand, receptor, batch, graph, edge_dropout=edge_dropout, precomputed_rel=invalid_cached)
        passed_edges, _, actual = observed[-1]
        torch.manual_seed(5)
        keep = torch.rand(len(unmasked)) >= edge_dropout if edge_dropout else torch.ones(len(unmasked), dtype=torch.bool)
        expected_edges = unmasked[keep]
        assert torch.equal(passed_edges, expected_edges.T)
        clean_graph = graph.with_interactions(expected_edges)
        dense = compute_hetero_relational_features(clean_graph.lr_edge_index, clean_graph, inv_scale=expected_scale)
        assert actual.shape == (len(batch), 21) and actual.dtype == torch.float32
        assert torch.isfinite(actual).all() and torch.isfinite(scores["graph_logit"]).all()
        torch.testing.assert_close(actual, dense[batch[:, 0], batch[:, 1]], rtol=1e-5, atol=1e-5)
        for channel, count in ((18, 6), (19, 7)):
            role = channel - 18
            degree = expected_edges[:, role].bincount(minlength=count)
            torch.testing.assert_close(actual[:, channel], torch.log1p(degree[batch[:, role]] * expected_scale))
    assert [scale for _, scale, _ in observed] == [expected_scale, expected_scale]


def test_relational_diffusion_and_resource_allocation_match_dense_reference():
    torch.manual_seed(103)
    ligand, receptor = torch.randn(4, 5), torch.randn(5, 5)
    pairs = torch.tensor([[0, 0], [0, 1], [1, 1], [1, 2], [2, 2], [2, 3], [3, 1], [3, 4]])
    graph = build_hetero_graph(ligand, receptor, pairs, sim_top_k=2)
    actual = compute_hetero_relational_features(graph.lr_edge_index, graph, inv_scale=1.25)
    adjacency = torch.zeros(4, 5)
    adjacency[pairs[:, 0], pairs[:, 1]] = 1
    maps, sums = [], []
    for alpha in (0.15, 0.50):
        block = torch.cat((
            torch.cat((alpha * graph.sim_ll_15_sn, adjacency), dim=1),
            torch.cat((adjacency.T, alpha * graph.sim_rr_15_sn), dim=1),
        ), dim=0)
        inverse = block.sum(1).clamp(min=1e-12).rsqrt()
        transition = inverse[:, None] * block * inverse[None, :]
        powers = [torch.linalg.matrix_power(transition, hop)[:4, 4:] for hop in range(2, 7)]
        if alpha == 0.15:
            maps.extend(torch.log1p(power * 50) for power in powers)
        discounted = sum(0.2 * 0.8 ** (hop - 1) * power for hop, power in zip(range(2, 7), powers))
        sums.append(torch.log1p(discounted * 50))
    torch.testing.assert_close(actual[:, :, :7], torch.stack(maps + sums, dim=-1))

    # Enumerate every L-R-L-R path and weight its two intermediate degrees.
    d_l, d_r = adjacency.sum(1), adjacency.sum(0)
    resource_allocation = torch.zeros_like(adjacency)
    for l in range(4):
        for r in range(5):
            resource_allocation[l, r] = sum(
                adjacency[l, r_mid] * adjacency[l_mid, r_mid] * adjacency[l_mid, r]
                / (d_r[r_mid] * d_l[l_mid])
                for r_mid in range(5) for l_mid in range(4)
            )
    torch.testing.assert_close(actual[:, :, 16], torch.log1p(resource_allocation * 20))
    torch.testing.assert_close(actual[:, :, 7], graph.sim_ll_5_rn @ (adjacency * 1.25))
    torch.testing.assert_close(actual[:, :, 10], (adjacency * 1.25) @ graph.sim_rr_5_rn.T)


def test_no_similarity_disables_all_similarity_features_and_messages():
    torch.manual_seed(109)
    ligand, receptor = torch.randn(6, 5), torch.randn(7, 5)
    pairs = torch.tensor([[0, 1], [1, 1], [2, 2], [3, 4], [4, 4], [5, 6]])
    graph = build_hetero_graph(ligand, receptor, pairs, sim_top_k=3)
    without_similarity = build_hetero_graph(ligand, receptor, pairs, use_sim_edges=False)
    for name, value in vars(without_similarity).items():
        if name.startswith("sim_"):
            assert value.dtype == torch.float32 and torch.count_nonzero(value) == 0
    features = compute_hetero_relational_features(graph.lr_edge_index, graph, use_sim_edges=False)
    assert torch.count_nonzero(features[:, :, list(range(7, 15)) + [17]]) == 0
    # With no same-role edges every even-hop cross-role walk vanishes.
    assert torch.count_nonzero(features[:, :, [0, 2, 4]]) == 0
    torch.testing.assert_close(features, compute_hetero_relational_features(
        without_similarity.lr_edge_index, without_similarity,
    ), rtol=0, atol=0)
    branch = HeteroGraphBranch(5, hidden_dim=8, dropout=0).eval()
    assert branch.jk_l.in_features == branch.jk_r.in_features == 4 * 8
    with torch.no_grad():
        actual = branch.encode_nodes_and_rel(ligand, receptor, graph.lr_edge_index, graph, use_sim_edges=False)
        expected = branch.encode_nodes_and_rel(ligand, receptor, without_similarity.lr_edge_index, without_similarity)
    for output, reference in zip(actual, expected):
        torch.testing.assert_close(output, reference, rtol=0, atol=0)
    all_empty = compute_hetero_relational_features(graph.lr_edge_index[:, :0], graph, use_sim_edges=False)
    assert torch.count_nonzero(all_empty) == 0


@pytest.mark.parametrize("use_sim_edges", [True, False])
def test_pair_restricted_relational_features_match_full_matrix(use_sim_edges):
    torch.manual_seed(113)
    ligand, receptor = torch.randn(9, 6), torch.randn(11, 6)
    edges = torch.tensor([[0, 1], [1, 2], [2, 3], [3, 4], [4, 0], [5, 7], [6, 8], [7, 9], [8, 10]])
    graph = build_hetero_graph(ligand, receptor, edges, sim_top_k=3, use_sim_edges=use_sim_edges)
    query = torch.tensor([[0, 1], [8, 10], [0, 1], [4, 9], [2, 2], [5, 0]], dtype=torch.int64)
    full = compute_hetero_relational_features(graph.lr_edge_index, graph, use_sim_edges=use_sim_edges, inv_scale=1.15)
    subset = compute_hetero_relational_features(
        graph.lr_edge_index, graph, use_sim_edges=use_sim_edges, inv_scale=1.15, pair_indices=query,
    )
    assert subset.shape == (len(query), 21) and subset.dtype == torch.float32
    torch.testing.assert_close(subset, full[query[:, 0], query[:, 1]], rtol=1e-5, atol=1e-5)
