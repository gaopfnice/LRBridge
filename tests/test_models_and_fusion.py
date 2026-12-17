import numpy as np
import pytest
import torch
from torch.nn import functional as F

from crlm_lr.graph.builder import build_hetero_graph
from crlm_lr.models.crlm_model import CRLMModel
from crlm_lr.models.fusion import ScoreLevelFusion
from crlm_lr.models.graph_branch import segment_softmax
from crlm_lr.models.sequence_branch import (
    SequenceBranch,
    compress_and_standardize_residues,
    standardize_global_features,
)


def _inputs(similarity):
    ligand, receptor = torch.randn(7, 6), torch.randn(8, 6)
    grid = torch.cartesian_prod(torch.arange(len(ligand)), torch.arange(len(receptor)))
    train = grid[grid.sum(1) % 4 != 3]
    graph = build_hetero_graph(ligand, receptor, train, sim_top_k=2, sim_min_cosine=-1, use_sim_edges=similarity)
    pairs = torch.tensor([[4, 1], [0, 2], [3, 0], [2, 4], [4, 3], [6, 0], [1, 5], [2, 1]])
    return ligand, receptor, graph, pairs


def _residues():
    return {
        "ligand_res": torch.randn(7, 5, 6).half(),
        "receptor_res": torch.randn(8, 4, 6).half(),
        "ligand_mask": torch.arange(5)[None, :] <= torch.arange(7)[:, None] % 5,
        "receptor_mask": torch.arange(4)[None, :] <= torch.arange(8)[:, None] % 4,
    }


def _model(**options):
    return CRLMModel(
        in_dim=6, seq_hidden_dim=12, seq_res_hidden_dim=12, seq_attn_heads=3, seq_dropout=0,
        graph_hidden_dim=8, graph_dropout=0, **options,
    )


@pytest.mark.parametrize(("mode", "residue", "similarity", "fusion"), [
    ("full", True, True, "learned"),
    ("seq_only", True, True, "learned"),
    ("graph_only", True, True, "learned"),
    ("full", False, True, "learned"),
    ("full", True, False, "learned"),
    ("full", True, True, "fixed_equal"),
], ids=["full", "seq_only", "graph_only", "global_only", "no_similarity", "fixed_equal"])
def test_branch_logits_and_gradients(mode, residue, similarity, fusion):
    torch.manual_seed(2026)
    ligand, receptor, graph, pairs = _inputs(similarity)
    model = _model(mode=mode, use_residue_branch=residue, use_sim_edges=similarity, fusion_type=fusion)
    features = _residues() if residue and mode != "graph_only" else {}
    out = model(ligand, receptor, pairs, graph if mode != "seq_only" else None, **features)
    assert out.keys() == {"final_logit", "seq_logit", "graph_logit", "fusion_weights"}
    logits = out["final_logit"]
    assert logits.shape == (len(pairs),) and torch.isfinite(logits).all()
    for name, enabled in (("seq_logit", mode != "graph_only"), ("graph_logit", mode != "seq_only")):
        if enabled:
            assert out[name].shape == logits.shape and torch.isfinite(out[name]).all()
        else:
            assert out[name] is None
    assert out["fusion_weights"] is None
    if mode == "full":
        assert model.fusion.get_weights() == pytest.approx((0.5, 0.5))
        torch.testing.assert_close(logits, (out["seq_logit"] + out["graph_logit"]) * 0.5)
        if fusion == "fixed_equal":
            assert list(model.fusion.parameters()) == []
    else:
        assert logits is out["seq_logit" if mode == "seq_only" else "graph_logit"]

    labels = (pairs.sum(1) % 4 != 3).float()
    F.binary_cross_entropy_with_logits(logits, labels).backward()
    unused = set()
    if not similarity:
        assert graph.ll_edge_index.shape == graph.rr_edge_index.shape == (2, 0)
        unused = {p for layer in model.graph_branch.layers for p in (layer.ll_w.weight, layer.rr_w.weight)}
    for name, parameter in model.named_parameters():
        grad = parameter.grad
        if parameter in unused:
            assert grad is None or torch.count_nonzero(grad) == 0, name
        else:
            assert grad is not None and torch.isfinite(grad).all() and torch.count_nonzero(grad) > 0, name


def test_model_message_passing_uses_only_unsupervised_edges_in_training():
    torch.manual_seed(31)
    ligand, receptor, graph, pairs = _inputs(similarity=False)
    model = _model(mode="graph_only", use_sim_edges=False)
    supervised = set(map(tuple, pairs.tolist()))
    keep = torch.tensor([tuple(edge) not in supervised for edge in graph.lr_edge_index.T.tolist()])
    kept = graph.lr_edge_index[:, keep]
    assert 0 < kept.size(1) < graph.lr_edge_index.size(1)

    def reference(lr, inv_scale=1.0):
        z_l, z_r, rel = model.graph_branch.encode_nodes_and_rel(
            ligand, receptor, lr, graph, use_sim_edges=False, inv_scale=inv_scale,
        )
        return model.graph_branch.score_pairs(z_l, z_r, rel, pairs)

    train_scale = 1.0 / max(1.0 - 0.5 * len(pairs) / graph.lr_edge_index.size(1), 0.5)
    with torch.no_grad():
        torch.testing.assert_close(model(ligand, receptor, pairs, graph)["graph_logit"], reference(kept, train_scale))
        all_dropped = model(ligand, receptor, pairs, graph, edge_dropout=1.0)["graph_logit"]
        torch.testing.assert_close(all_dropped, reference(kept[:, :0], 2.0))
        model.eval()
        actual = model(ligand, receptor, pairs, graph)["graph_logit"]
        torch.testing.assert_close(actual, reference(graph.lr_edge_index))
        assert not torch.allclose(actual, reference(kept))
        inv_scale = 0.6
        predicted = model.predict_logits(ligand, receptor, pairs, graph, {}, batch_size=3, inv_scale=inv_scale)
        assert predicted.keys() == {"final_logit", "graph_logit"}
        scaled = reference(graph.lr_edge_index, inv_scale)
        assert not torch.allclose(actual, scaled)
        for logits in predicted.values():
            torch.testing.assert_close(logits, scaled)


def test_sequence_padding_invariance():
    torch.manual_seed(41)
    branch = SequenceBranch(in_dim=6, hidden_dim=12, res_hidden_dim=12, attn_heads=3).eval()
    assert branch.pair_mlp[0].in_features == 4 * 12 + 16
    assert branch.res_gate.item() == -2.0
    ligand, receptor = torch.randn(3, 6), torch.randn(3, 6)
    features = {name: table[:3] for name, table in _residues().items()}
    with torch.no_grad():
        expected = branch(ligand, receptor, **features)
        for role in ("ligand", "receptor"):
            padded = features[f"{role}_res"].masked_fill(~features[f"{role}_mask"].unsqueeze(-1), 1e4)
            changed = {**features, f"{role}_res": padded}
            torch.testing.assert_close(branch(ligand, receptor, **changed), expected, rtol=0, atol=1e-5)
        changed = {
            **features,
            **{
                f"{role}_res": features[f"{role}_res"].masked_fill(
                    ~features[f"{role}_mask"].unsqueeze(-1), 1e4,
                )
                for role in ("ligand", "receptor")
            },
        }
        torch.testing.assert_close(branch(ligand, receptor, **changed), expected, rtol=0, atol=1e-5)


def test_residue_inputs_must_be_present_and_nonempty():
    branch = SequenceBranch(in_dim=6, hidden_dim=8, res_hidden_dim=8, attn_heads=2)
    ligand, receptor = torch.ones(2, 6), torch.ones(2, 6)
    features = {name: table[:2] for name, table in _residues().items()}
    for missing in features:
        with pytest.raises(ValueError, match="residue"):
            branch(ligand, receptor, **{**features, missing: None})
    features["receptor_mask"][0] = False
    _, mean, std = standardize_global_features(receptor)
    with pytest.raises(ValueError, match="empty"):
        compress_and_standardize_residues(features["receptor_res"], features["receptor_mask"], mean, std)


@pytest.mark.parametrize("as_numpy", [False, True])
def test_global_standardization_uses_population_statistics(as_numpy):
    values = torch.tensor([[1., 4., 7.], [3., 4., 11.]], dtype=torch.float64)
    standardized, mean, std = standardize_global_features(values.numpy() if as_numpy else values)
    assert standardized.dtype == mean.dtype == std.dtype == torch.float32
    torch.testing.assert_close(mean, torch.tensor([[2., 4., 9.]]))
    torch.testing.assert_close(std, torch.tensor([[1., 1e-6, 2.]]))
    torch.testing.assert_close(standardized, torch.tensor([[-1., 0., -1.], [1., 0., 1.]]))
    assert torch.isfinite(standardize_global_features(torch.ones(1, 3))[0]).all()


@pytest.mark.parametrize("as_numpy", [False, True])
def test_residue_compression_averages_valid_tokens_and_zeros_empty_segments(as_numpy):
    values = torch.arange(16, dtype=torch.float32).reshape(2, 8, 1)
    mask = torch.tensor([
        [True, True, False, True, False, False, False, False],
        [True, True, True, True, True, True, True, True],
    ])
    mean, std = torch.tensor([[1.]]), torch.tensor([[2.]])
    res = values.numpy() if as_numpy else values
    valid = mask.numpy() if as_numpy else mask
    compressed, seg_mask = compress_and_standardize_residues(res, valid, mean, std, target_segments=3)
    assert compressed.dtype == torch.float16 and seg_mask.dtype == torch.bool
    expected = torch.tensor([[[-0.25], [1.], [0.]], [[4.], [5.5], [6.75]]], dtype=torch.float16)
    torch.testing.assert_close(compressed, expected)
    torch.testing.assert_close(seg_mask, torch.tensor([[True, True, False], [True, True, True]]))
    changed = values.masked_fill(~mask.unsqueeze(-1), 1e4)
    torch.testing.assert_close(
        compress_and_standardize_residues(changed, mask, mean, std, target_segments=3)[0], compressed,
        rtol=0, atol=0,
    )


def test_short_residue_standardization_preserves_tokens_and_bfloat16():
    values = torch.tensor([[[2., 4.], [6., 8.], [100., 100.]]], dtype=torch.bfloat16)
    mask = torch.tensor([[True, True, False]])
    mean, std = torch.tensor([[2., 4.]]), torch.tensor([[2., 4.]])
    standardized, seg_mask = compress_and_standardize_residues(values, mask, mean, std)
    assert standardized.shape == values.shape and standardized.dtype == torch.bfloat16
    torch.testing.assert_close(standardized, torch.tensor([[[0., 0.], [2., 1.], [0., 0.]]], dtype=torch.bfloat16))
    torch.testing.assert_close(seg_mask, mask)


def test_residue_standardization_preserves_variation_in_constant_global_channel():
    values = torch.tensor([[[-1.], [1.]], [[-2.], [2.]]], dtype=torch.float16)
    _, mean, std = standardize_global_features(values.mean(1))
    compact, mask = compress_and_standardize_residues(values, torch.ones((2, 2), dtype=torch.bool), mean, std)
    assert compact.dtype == torch.bfloat16 and mask.all()
    torch.testing.assert_close(compact, (values.float() / 1e-6).bfloat16())


def test_standardization_rejects_nonfinite_features_and_empty_sequences():
    with pytest.raises(ValueError, match="finite"):
        standardize_global_features(np.array([[np.nan, 1.]]))
    values = torch.ones(2, 4, 3)
    mean, std = torch.zeros(1, 3), torch.ones(1, 3)
    with pytest.raises(ValueError, match="empty"):
        compress_and_standardize_residues(values, torch.zeros(2, 4, dtype=torch.bool), mean, std)
    values[0, 0, 0] = torch.inf
    with pytest.raises(ValueError, match="finite"):
        compress_and_standardize_residues(values, torch.ones(2, 4, dtype=torch.bool), mean, std)


def test_hotspot_statistics_ignore_padded_affinities_with_fewer_than_four_pairs():
    branch = SequenceBranch(in_dim=2, hidden_dim=4, res_hidden_dim=4, attn_heads=2).eval()
    h_l = torch.tensor([[[1., 0.], [1e4, 1e4]]])
    h_r = torch.tensor([[[1., 0.], [0., 1.], [1e4, 1e4]]])
    l_mask = torch.tensor([[True, False]])
    r_mask = torch.tensor([[True, True, False]])
    expected = branch.hotspot_mlp(torch.tensor([[1., 0.5, 0.5]]))
    actual = branch._hotspot_features(h_l, h_r, l_mask, r_mask)
    torch.testing.assert_close(actual, expected)


def test_hotspot_statistics_keep_fp32_accuracy_under_bfloat16_autocast():
    branch = SequenceBranch(in_dim=4, hidden_dim=8, res_hidden_dim=4, attn_heads=2).eval()
    rng = torch.Generator().manual_seed(123)
    ligand = torch.randn(2, 3, 4, generator=rng).bfloat16()  # [B, L, D]
    receptor = torch.randn(2, 4, 4, generator=rng).bfloat16()  # [B, R, D]
    l_mask = torch.tensor([[True, False, True], [False, True, False]])
    r_mask = torch.tensor([[True, True, False, True], [True, False, True, False]])
    expected = []
    for l, r, lm, rm in zip(ligand, receptor, l_mask, r_mask, strict=True):
        values = F.cosine_similarity(l[lm, None].float(), r[None, rm].float(), dim=-1).flatten()
        expected.append(torch.stack((values.max(), values.sort(descending=True).values[:4].mean(), values.mean())))
    expected = torch.stack(expected)  # [B, 3]
    mlp_inputs = []

    def record_statistics(_module, args):
        mlp_inputs.append(args[0])

    with branch.hotspot_mlp.register_forward_pre_hook(record_statistics), torch.autocast("cpu", dtype=torch.bfloat16):
        actual = branch._hotspot_features(ligand, receptor, l_mask, r_mask)
    statistics, = mlp_inputs
    torch.testing.assert_close(statistics, expected, rtol=1e-6, atol=1e-7)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        torch.testing.assert_close(actual, branch.hotspot_mlp(expected))


def test_large_bfloat16_residues_use_fp32_linear_and_layernorm_under_float16_autocast():
    torch.manual_seed(125)
    branch = SequenceBranch(in_dim=4, hidden_dim=8, res_hidden_dim=4, attn_heads=2, dropout=0).eval()
    values = torch.tensor([[[2., -1., 3., 4.], [-2., 4., 3., 1.], [4., 3., 2., 1.]]])  # [B, L, D]
    mask = torch.tensor([[True, True, False]])
    glob = torch.zeros(1, 4)
    residues, mask = compress_and_standardize_residues(values, mask, glob, torch.full_like(glob, 1e-6))
    assert residues.dtype == torch.bfloat16 and (residues[mask].abs() > 1e5).all()
    linear, norm = branch.residue_l.projection[:2]
    with torch.no_grad():
        linear.weight.copy_(torch.eye(4))
        linear.bias.zero_()
        expected = norm(linear(residues.float()))  # [B, L, D]
    observed = []

    def record_norm(_module, args, output):
        observed.append((args[0], output))

    with norm.register_forward_hook(record_norm), torch.autocast("cpu", dtype=torch.float16):
        logits = branch(glob, glob, residues, mask, residues, mask)
    (linear_out, norm_out), = observed
    torch.testing.assert_close(linear_out, residues.float(), rtol=0, atol=0)
    torch.testing.assert_close(norm_out, expected, rtol=0, atol=0)
    assert logits.shape == (1,) and torch.isfinite(logits).all()


def test_learned_fusion_is_strictly_increasing_in_each_score():
    fusion = ScoreLevelFusion("learned")
    seq = torch.tensor([-2., 0., 3.])
    graph = torch.tensor([1., -4., 0.5])
    with torch.no_grad():
        fusion.raw_w_seq.fill_(-3)
        fusion.raw_w_graph.fill_(1)
        fusion.bias.fill_(0.75)
        train_logits, train_weights = fusion(seq, graph)
        assert train_weights is None
        w_seq, w_graph = fusion.get_weights()
        base, weights = fusion.eval()(seq, graph)
        assert weights == (w_seq, w_graph)
        torch.testing.assert_close(base, train_logits, rtol=0, atol=0)
        assert 0 < w_seq < w_graph and isinstance(w_seq, float) and isinstance(w_graph, float)
        torch.testing.assert_close(base, w_seq * seq + w_graph * graph + 0.75)
        assert (fusion(seq + 1, graph)[0] > base).all()
        assert (fusion(seq, graph + 1)[0] > base).all()


def test_fixed_equal_fusion_reports_weights_only_in_eval():
    fusion = ScoreLevelFusion("fixed_equal")
    seq, graph = torch.tensor([1., -3.]), torch.tensor([3., 1.])
    train, weights = fusion(seq, graph)
    assert weights is None
    assert fusion.get_weights() == (0.5, 0.5)
    evaluated, weights = fusion.eval()(seq, graph)
    assert weights == fusion.get_weights()
    torch.testing.assert_close(train, torch.tensor([2., -1.]))
    torch.testing.assert_close(evaluated, train)


def test_unknown_model_and_fusion_modes_raise():
    with pytest.raises(ValueError, match="mode"):
        _model(mode="unknown")
    with pytest.raises(ValueError, match="fusion_type"):
        ScoreLevelFusion("unknown")


def test_segment_softmax_matches_per_destination_softmax():
    dst = torch.tensor([2, 0, 2, 2, 0])
    scores = torch.tensor([[1000., -997.], [-998., 1002.], [999., -998.], [1002., -999.], [-999., 998.]])
    for values in (scores, scores[:, 0]):
        expected = torch.empty_like(values)
        for node in (0, 2):
            incoming = dst == node
            expected[incoming] = values[incoming].softmax(dim=0)
        torch.testing.assert_close(segment_softmax(values, dst, 4), expected)
        assert segment_softmax(values[:0], dst[:0], 4).shape == values[:0].shape
