"""Repeated stratified, cold-node, and sequence-clustered CV splits."""

from collections.abc import Sequence
from dataclasses import dataclass
import math
from pathlib import Path

import numpy as np
from scipy import sparse
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, train_test_split

from crlm_lr.data.schema import CanonicalDataset, content_sha256

_AA_TO_INT = {aa: idx for idx, aa in enumerate("ACDEFGHIKLMNPQRSTVWY")}
_KMER_ALPHABET = 21


@dataclass(frozen=True)
class CVSplits:
    dataset_name: str
    dataset_sha256: str
    splits_sha256: str
    n_repeats: int
    n_folds: int
    base_seed: int
    inner_val_ratio: float
    repeat_seeds: np.ndarray  # [R], int64
    neg_pairs: np.ndarray  # [R, N_pos, 2], int64
    fold_ids: np.ndarray  # [R, 2*N_pos], int8
    inner_val_mask: np.ndarray  # [R, F, 2*N_pos], bool
    outer_train_mask: np.ndarray | None = None  # [R, F, 2*N_pos], bool
    inner_train_mask: np.ndarray | None = None  # [R,F,2*N_pos], bool


def generate_cv_splits(
    dataset: CanonicalDataset,
    n_repeats: int = 20,
    n_folds: int = 5,
    base_seed: int = 2026,
    inner_val_ratio: float = 0.10,
) -> CVSplits:
    """Repeat r uses base_seed + r for negative sampling and both stratified splits."""
    n_pos = len(dataset.positive_pairs)
    if n_repeats < 1:
        raise ValueError(f"n_repeats must be positive, got {n_repeats}")
    if not 2 <= n_folds <= min(n_pos, 128):
        raise ValueError(f"n_folds={n_folds} requires 2..128 folds and at least one positive per fold")
    if not 0 < inner_val_ratio < 1:
        raise ValueError(f"inner_val_ratio must be between 0 and 1, got {inner_val_ratio}")

    n_ligands, n_receptors = len(dataset.ligand_ids), len(dataset.receptor_ids)
    unlabeled_mask = np.ones((n_ligands, n_receptors), dtype=bool)
    unlabeled_mask[tuple(dataset.positive_pairs.T)] = False
    unlabeled = np.flatnonzero(unlabeled_mask)
    if len(unlabeled) < n_pos:
        raise ValueError(
            f"{dataset.dataset_name}: need {n_pos} working negatives, have {len(unlabeled)} unlabeled pairs"
        )

    labels = np.repeat(np.array([1, 0], dtype=np.int64), n_pos)  # [2*N_pos]
    repeat_seeds = np.arange(base_seed, base_seed + n_repeats, dtype=np.int64)
    neg_pairs = np.empty((n_repeats, n_pos, 2), dtype=np.int64)
    fold_ids = np.empty((n_repeats, 2 * n_pos), dtype=np.int8)
    inner_val_mask = np.zeros((n_repeats, n_folds, 2 * n_pos), dtype=bool)

    for repeat_id, seed in enumerate(repeat_seeds):
        rng = np.random.RandomState(seed)
        sampled = rng.choice(unlabeled, size=n_pos, replace=False)
        neg_pairs[repeat_id] = np.column_stack(np.divmod(sampled, n_receptors))
        outer = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=rng)
        for fold_id, (train, test) in enumerate(outer.split(labels, labels)):
            fold_ids[repeat_id, test] = fold_id
            _, val = train_test_split(
                train, test_size=inner_val_ratio, stratify=labels[train], random_state=rng,
            )
            inner_val_mask[repeat_id, fold_id, val] = True

    metadata = {
        "dataset_name": dataset.dataset_name,
        "dataset_sha256": dataset.dataset_sha256,
        "n_repeats": n_repeats,
        "n_folds": n_folds,
        "base_seed": base_seed,
        "inner_val_ratio": inner_val_ratio,
    }
    arrays = {
        "repeat_seeds": repeat_seeds,
        "neg_pairs": neg_pairs,
        "fold_ids": fold_ids,
        "inner_val_mask": inner_val_mask,
    }
    return CVSplits(**metadata, **arrays, splits_sha256=content_sha256(metadata, arrays))


def generate_seq_grouped_cv_splits(
    dataset: CanonicalDataset,
    n_repeats: int = 20,
    n_folds: int = 5,
    base_seed: int = 2026,
    inner_val_ratio: float = 0.10,
) -> CVSplits:
    """Sample working negatives and keep identical ordered sequence pairs in one partition."""
    if n_repeats < 1:
        raise ValueError(f"n_repeats must be positive, got {n_repeats}")
    if not 0 < inner_val_ratio < 1:
        raise ValueError(f"inner_val_ratio must be between 0 and 1, got {inner_val_ratio}")

    unique_l, l_inv = np.unique(dataset.ligand_seqs, return_inverse=True)
    unique_r, r_inv = np.unique(dataset.receptor_seqs, return_inverse=True)
    n_unique_r = len(unique_r)
    pos_l, pos_r = dataset.positive_pairs.T
    pos_groups = l_inv[pos_l] * n_unique_r + r_inv[pos_r]
    n_pos_groups = np.unique(pos_groups).size
    if not 2 <= n_folds <= min(n_pos_groups, 128):
        raise ValueError(f"n_folds={n_folds} requires 2..128 folds and at least one positive sequence group per fold; "
                         f"{dataset.dataset_name} has {n_pos_groups} positive sequence groups")

    pos_seq_grid = np.zeros((len(unique_l), n_unique_r), dtype=bool)
    pos_seq_grid[l_inv[pos_l], r_inv[pos_r]] = True
    candidates = np.flatnonzero(~pos_seq_grid[l_inv[:, None], r_inv[None, :]])
    n_pos = len(pos_groups)
    if len(candidates) < n_pos:
        raise ValueError(
            f"{dataset.dataset_name}: need {n_pos} working negatives, have {len(candidates)} "
            "pairs outside the positive sequence groups"
        )

    labels = np.repeat(np.array([1, 0], dtype=np.int64), n_pos)  # [2*N_pos]
    repeat_seeds = np.arange(base_seed, base_seed + n_repeats, dtype=np.int64)
    neg_pairs = np.empty((n_repeats, n_pos, 2), dtype=np.int64)
    fold_ids = np.empty((n_repeats, 2 * n_pos), dtype=np.int8)
    inner_val_mask = np.zeros((n_repeats, n_folds, 2 * n_pos), dtype=bool)
    n_inner = max(2, round(1.0 / inner_val_ratio))

    for repeat_id, seed in enumerate(repeat_seeds):
        rng = np.random.RandomState(seed)
        sampled = rng.choice(candidates, size=n_pos, replace=False)
        neg_l, neg_r = np.divmod(sampled, len(r_inv))
        neg_pairs[repeat_id] = np.column_stack((neg_l, neg_r))
        groups = np.concatenate((pos_groups, l_inv[neg_l] * n_unique_r + r_inv[neg_r]))
        outer = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=rng)
        for fold_id, (train, test) in enumerate(outer.split(labels, labels, groups)):
            context = f"{dataset.dataset_name}: repeat {repeat_id}, fold {fold_id}"
            train_labels, train_groups = labels[train], groups[train]
            n_train_pos = np.unique(train_groups[train_labels == 1]).size
            n_train_neg = np.unique(train_groups[train_labels == 0]).size
            if min(n_train_pos, n_train_neg) < n_inner:
                raise ValueError(
                    f"{context}: inner split requires at least {n_inner} sequence groups per class, "
                    f"got {n_train_pos} positive and {n_train_neg} negative"
                )
            if np.unique(labels[test]).size != 2:
                raise ValueError(f"{context}: test_outer must contain both classes")
            inner = StratifiedGroupKFold(n_splits=n_inner, shuffle=True, random_state=rng)
            inner_train, val = next(inner.split(train_labels, train_labels, train_groups))
            if np.unique(train_labels[val]).size != 2 or np.unique(train_labels[inner_train]).size != 2:
                raise ValueError(f"{context}: train_inner and val_inner must contain both classes")
            fold_ids[repeat_id, test] = fold_id
            inner_val_mask[repeat_id, fold_id, train[val]] = True

    metadata = {
        "dataset_name": dataset.dataset_name,
        "dataset_sha256": dataset.dataset_sha256,
        "n_repeats": n_repeats,
        "n_folds": n_folds,
        "base_seed": base_seed,
        "inner_val_ratio": inner_val_ratio,
    }
    arrays = {
        "repeat_seeds": repeat_seeds,
        "neg_pairs": neg_pairs,
        "fold_ids": fold_ids,
        "inner_val_mask": inner_val_mask,
    }
    return CVSplits(**metadata, **arrays, splits_sha256=content_sha256(metadata, arrays))


def _kmer_presence_matrix(sequences: Sequence[str], k: int) -> sparse.csr_matrix:
    rows: list[np.ndarray] = []
    cols: list[np.ndarray] = []
    for seq_idx, seq in enumerate(sequences):
        arr = np.fromiter((_AA_TO_INT.get(ch, 20) for ch in seq), dtype=np.int32, count=len(seq))
        if len(arr) < k:
            continue
        code = arr[: len(arr) - k + 1].copy()
        for offset in range(1, k):
            code = code * _KMER_ALPHABET + arr[offset : len(arr) - k + 1 + offset]
        uniq = np.unique(code)
        rows.append(np.full(len(uniq), seq_idx, dtype=np.int32))
        cols.append(uniq)
    n_cols = _KMER_ALPHABET**k
    if not rows:
        return sparse.csr_matrix((len(sequences), n_cols), dtype=np.float32)
    row_idx = np.concatenate(rows)
    col_idx = np.concatenate(cols)
    vals = np.ones(len(row_idx), dtype=np.float32)
    return sparse.csr_matrix((vals, (row_idx, col_idx)), shape=(len(sequences), n_cols))


def _precompute_bitmasks(sequences: Sequence[str]) -> list[dict[str, int]]:
    masks: list[dict[str, int]] = []
    for seq in sequences:
        char_masks: dict[str, int] = {}
        for pos, ch in enumerate(seq):
            char_masks[ch] = char_masks.get(ch, 0) | (1 << pos)
        masks.append(char_masks)
    return masks


def _bit_lcs_length(query: str, target_masks: dict[str, int]) -> int:
    """Exact LCS length via Allison-Dix/Crochemore bit-parallel recurrence."""
    state = 0
    get = target_masks.get
    for ch in query:
        u = state | get(ch, 0)
        state = u & ~(u - ((state << 1) | 1))
    return state.bit_count()


def _nw_batch_identities(
    pairs_ab: Sequence[tuple[str, str]],
    match: int = 2,
    mismatch: int = -1,
    gap: int = -3,
    band_frac: float = 0.35,
    min_band: int = 64,
) -> np.ndarray:
    """Vectorized anti-diagonal banded Needleman-Wunsch global identity matches/max_len."""
    n_pairs = len(pairs_ab)
    if n_pairs == 0:
        return np.empty(0, dtype=np.float64)

    order = sorted(range(n_pairs), key=lambda k: (len(pairs_ab[k][1]), len(pairs_ab[k][0])))
    results = np.empty(n_pairs, dtype=np.float64)

    pos = 0
    while pos < n_pairs:
        n_first = len(pairs_ab[order[pos]][1])
        chunk_limit = 1 if n_first > 2000 else 64
        end = pos + 1
        while end < n_pairs and (end - pos) < chunk_limit and len(pairs_ab[order[end]][1]) <= int(1.25 * n_first) + 8:
            end += 1
        idxs = order[pos:end]
        pos = end

        bsz = len(idxs)
        ms = np.array([len(pairs_ab[k][0]) for k in idxs], dtype=np.int32)
        ns = np.array([len(pairs_ab[k][1]) for k in idxs], dtype=np.int32)
        m_max = int(ms.max())
        n_max = int(ns.max())
        if m_max < 8192 and n_max < 8192:
            dp_dtype = np.int32
            shift = 1 << 13
            neg_inf = -(100_000) * shift
        else:
            dp_dtype = np.int64
            shift = 1 << max(16, (m_max + 1).bit_length())
            neg_inf = -(10**9) * shift
        mask_low = shift - 1
        m_val = dp_dtype(match * shift + 1)
        s_val = dp_dtype(mismatch * shift)
        g_val = dp_dtype(gap * shift)

        aa = np.zeros((bsz, m_max), dtype=np.uint8)
        bb = np.zeros((bsz, n_max), dtype=np.uint8)
        for bi, k in enumerate(idxs):
            a, b = pairs_ab[k]
            aa[bi, : len(a)] = np.frombuffer(a.encode("ascii"), dtype=np.uint8)
            bb[bi, : len(b)] = np.frombuffer(b.encode("ascii"), dtype=np.uint8)
        bb_rev = bb[:, ::-1]

        band = n_max if n_max <= 128 else max(min_band, int(band_frac * n_max))
        diff_max = n_max - int(ms.min())
        dp_prev2 = np.full((bsz, m_max + 1), neg_inf, dtype=dp_dtype)
        dp_prev1 = np.full((bsz, m_max + 1), neg_inf, dtype=dp_dtype)
        cur = np.full((bsz, m_max + 1), neg_inf, dtype=dp_dtype)
        dp_prev2[:, 0] = 0
        dp_prev1[:, 0] = g_val
        dp_prev1[:, 1] = g_val

        target_d = ms + ns
        done_vals = np.zeros(bsz, dtype=dp_dtype)
        by_d: dict[int, list[int]] = {}
        for bi in range(bsz):
            by_d.setdefault(int(target_d[bi]), []).append(bi)

        for d in range(2, int(target_d.max()) + 1):
            i_lo = max(1, d - n_max)
            i_hi = min(m_max, d - 1)
            bi_lo = max(i_lo, (d - diff_max - band + 1) // 2)
            bi_hi = min(i_hi, (d + band) // 2)
            cur[:, max(0, bi_lo - 1) : min(m_max, bi_hi + 1) + 1] = neg_inf
            if d <= n_max and d <= diff_max + band:
                cur[:, 0] = dp_dtype(d) * g_val
            if d <= m_max and d <= band:
                cur[:, d] = dp_dtype(d) * g_val
            if bi_lo <= bi_hi:
                a_sl = aa[:, bi_lo - 1 : bi_hi]
                b_sl = bb_rev[:, n_max - d + bi_lo : n_max - d + bi_hi + 1]
                sub = np.where(a_sl == b_sl, m_val, s_val)
                diag = dp_prev2[:, bi_lo - 1 : bi_hi] + sub
                up = dp_prev1[:, bi_lo - 1 : bi_hi] + g_val
                left = dp_prev1[:, bi_lo : bi_hi + 1] + g_val
                np.maximum(diag, up, out=diag)
                np.maximum(diag, left, out=cur[:, bi_lo : bi_hi + 1])
            if d in by_d:
                for bi in by_d[d]:
                    done_vals[bi] = cur[bi, ms[bi]]
            dp_prev2, dp_prev1, cur = dp_prev1, cur, dp_prev2

        for bi, k in enumerate(idxs):
            results[k] = (int(done_vals[bi]) & mask_low) / ns[bi]
    return results


def cluster_sequences_by_identity(
    sequences: Sequence[str], identity_threshold: float = 0.40,
) -> np.ndarray:
    """Cluster protein sequences via exact global Needleman-Wunsch identity + single-linkage UF."""
    if not math.isfinite(identity_threshold) or not 0.0 < identity_threshold <= 1.0:
        raise ValueError(f"identity_threshold must be in (0, 1], got {identity_threshold}")
    n = len(sequences)
    if n == 0:
        return np.empty(0, dtype=np.int64)

    uniq_seqs: list[str] = []
    seen: dict[str, int] = {}
    inv = np.empty(n, dtype=np.int64)
    for idx, seq in enumerate(sequences):
        if not isinstance(seq, str) or not seq:
            raise ValueError(f"sequence at index {idx} must be a non-empty string")
        if not seq.isascii():
            raise ValueError(f"sequence at index {idx} contains non-ASCII characters")
        uid = seen.get(seq)
        if uid is None:
            uid = len(uniq_seqs)
            seen[seq] = uid
            uniq_seqs.append(seq)
        inv[idx] = uid

    n_uniq = len(uniq_seqs)
    if n_uniq <= 1 or identity_threshold == 1.0:
        return inv

    lens = np.array([len(s) for s in uniq_seqs], dtype=np.float64)
    max_len = np.maximum(lens[:, None], lens[None, :])
    min_len = np.minimum(lens[:, None], lens[None, :])
    len_ok = np.triu((min_len / max_len) >= identity_threshold, k=1)

    use_kmer_filter = n_uniq > 64 and int(lens.max()) > 60 and identity_threshold >= 0.25
    parent = list(range(n_uniq))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    masks = _precompute_bitmasks(uniq_seqs)

    def _align_and_merge(pair_indices: Sequence[tuple[int, int]]) -> None:
        filtered_ij: list[tuple[int, int]] = []
        filtered_ab: list[tuple[str, str]] = []
        for i, j in pair_indices:
            if find(i) == find(j):
                continue
            a, b = uniq_seqs[i], uniq_seqs[j]
            la, lb = len(a), len(b)
            mx = la if la >= lb else lb
            lcs = _bit_lcs_length(a, masks[j]) if la <= lb else _bit_lcs_length(b, masks[i])
            if lcs / mx < identity_threshold:
                continue
            filtered_ij.append((i, j))
            filtered_ab.append((a, b) if la <= lb else (b, a))
        if not filtered_ab:
            return
        idents = _nw_batch_identities(filtered_ab)
        for (i, j), ident in zip(filtered_ij, idents, strict=True):
            if ident >= identity_threshold:
                union(i, j)

    if not use_kmer_filter:
        ci, cj = np.nonzero(len_ok)
        _align_and_merge(list(zip(ci.tolist(), cj.tolist(), strict=True)))
    else:
        m4 = _kmer_presence_matrix(uniq_seqs, 4)
        s4 = (m4 @ m4.T).toarray()
        r4 = s4 / np.maximum(max_len - 3.0, 1.0)
        scale = min(1.0, identity_threshold / 0.40)
        r4_min = 0.015 * (scale**4)
        r5_min = 0.004 * (scale**5)
        m5 = _kmer_presence_matrix(uniq_seqs, 5)
        s5 = (m5 @ m5.T).toarray()
        r5 = s5 / np.maximum(max_len - 4.0, 1.0)
        cand_mask = len_ok & (r4 >= r4_min) & ((max_len < 400.0) | (r5 >= r5_min))

        # Collapse obvious paralog families first so redundant intra-cluster alignments are skipped.
        high_mask = cand_mask & (r4 >= max(0.08, r4_min))
        hi_i, hi_j = np.nonzero(high_mask)
        if len(hi_i):
            hi_order = np.argsort(-r4[hi_i, hi_j], kind="mergesort")
            _align_and_merge(list(zip(hi_i[hi_order].tolist(), hi_j[hi_order].tolist(), strict=True)))

        rem_mask = cand_mask & ~high_mask
        ri, rj = np.nonzero(rem_mask)
        if len(ri):
            rem_order = np.argsort(-r4[ri, rj], kind="mergesort")
            _align_and_merge(list(zip(ri[rem_order].tolist(), rj[rem_order].tolist(), strict=True)))

    root_to_cluster: dict[int, int] = {}
    uniq_clusters = np.empty(n_uniq, dtype=np.int64)
    for uid in range(n_uniq):
        root = find(uid)
        cid = root_to_cluster.get(root)
        if cid is None:
            cid = len(root_to_cluster)
            root_to_cluster[root] = cid
        uniq_clusters[uid] = cid
    return uniq_clusters[inv]


def _canonical_seq_groups(sequences: Sequence[str]) -> np.ndarray:
    seen: dict[str, int] = {}
    groups = np.empty(len(sequences), dtype=np.int64)
    for idx, seq in enumerate(sequences):
        gid = seen.get(seq)
        if gid is None:
            gid = len(seen)
            seen[seq] = gid
        groups[idx] = gid
    return groups


def _partition_groups_balanced(
    group_weights: np.ndarray, n_folds: int, rng: np.random.RandomState,
) -> np.ndarray:
    """Deterministically partition groups into n_folds balancing positive weight and group count."""
    n_groups = len(group_weights)
    if n_groups < n_folds:
        raise ValueError(f"cannot partition {n_groups} groups into {n_folds} folds")
    perm = rng.permutation(n_groups)
    order = perm[np.argsort(-group_weights[perm], kind="mergesort")]
    group_folds = np.empty(n_groups, dtype=np.int8)
    totals = np.zeros(n_folds, dtype=np.int64)
    counts = np.zeros(n_folds, dtype=np.int64)
    for gid in order:
        score = totals * (n_groups + 1) + counts
        tied = np.flatnonzero(score == score.min())
        fold_id = int(tied[rng.randint(len(tied))])
        group_folds[gid] = fold_id
        totals[fold_id] += int(group_weights[gid])
        counts[fold_id] += 1
    return group_folds


def _validate_split_args(n_repeats: int, n_folds: int, inner_val_ratio: float) -> None:
    if n_repeats < 1:
        raise ValueError(f"n_repeats must be positive, got {n_repeats}")
    if not 2 <= n_folds <= 128:
        raise ValueError(f"n_folds={n_folds} requires 2..128 folds")
    if not 0.0 < inner_val_ratio < 1.0:
        raise ValueError(f"inner_val_ratio must be between 0 and 1, got {inner_val_ratio}")


def _build_cold_single_role_splits(
    dataset: CanonicalDataset,
    role: str,
    node_groups: np.ndarray,
    n_repeats: int,
    n_folds: int,
    base_seed: int,
    inner_val_ratio: float,
) -> CVSplits:
    """Shared strict group-cold CV generator for single-role node or homologous-cluster splits."""
    _validate_split_args(n_repeats, n_folds, inner_val_ratio)
    n_ligands, n_receptors = len(dataset.ligand_ids), len(dataset.receptor_ids)
    n_pos = len(dataset.positive_pairs)
    pos_l, pos_r = dataset.positive_pairs.T
    role_col = 0 if role == "ligand" else 1
    n_groups = int(node_groups.max()) + 1
    pos_role_groups = node_groups[pos_l if role == "ligand" else pos_r]
    group_pos_counts = np.bincount(pos_role_groups, minlength=n_groups)
    n_pos_groups = int(np.count_nonzero(group_pos_counts))
    if n_pos_groups < n_folds:
        raise ValueError(
            f"{dataset.dataset_name}: cold_{role} requires at least {n_folds} positive {role} groups, "
            f"got {n_pos_groups}"
        )

    unlabeled_mask = np.ones((n_ligands, n_receptors), dtype=bool)
    unlabeled_mask[pos_l, pos_r] = False

    labels = np.repeat(np.array([1, 0], dtype=np.int64), n_pos)  # [2*N_pos]
    repeat_seeds = np.arange(base_seed, base_seed + n_repeats, dtype=np.int64)
    neg_pairs = np.empty((n_repeats, n_pos, 2), dtype=np.int64)
    fold_ids = np.empty((n_repeats, 2 * n_pos), dtype=np.int8)
    inner_val_mask = np.zeros((n_repeats, n_folds, 2 * n_pos), dtype=bool)
    n_inner = max(2, round(1.0 / inner_val_ratio))

    for repeat_id, seed in enumerate(repeat_seeds):
        rng = np.random.RandomState(seed)
        group_folds = _partition_groups_balanced(group_pos_counts, n_folds, rng)
        node_folds = group_folds[node_groups]
        pos_folds = node_folds[pos_l if role == "ligand" else pos_r]

        sampled_neg_parts: list[np.ndarray] = []
        sampled_neg_folds: list[np.ndarray] = []
        for fold_id in range(n_folds):
            n_fold_pos = int(np.count_nonzero(pos_folds == fold_id))
            if n_fold_pos < 1:
                raise ValueError(
                    f"{dataset.dataset_name}: repeat {repeat_id}, fold {fold_id}: cold_{role} fold has 0 positives"
                )
            fold_nodes = np.flatnonzero(node_folds == fold_id)
            if role == "ligand":
                sub_mask = unlabeled_mask[fold_nodes, :]
                rel_l, neg_r = np.nonzero(sub_mask)
                neg_l = fold_nodes[rel_l]
            else:
                sub_mask = unlabeled_mask[:, fold_nodes]
                neg_l, rel_r = np.nonzero(sub_mask)
                neg_r = fold_nodes[rel_r]
            n_cand = len(neg_l)
            if n_cand < n_fold_pos:
                raise ValueError(
                    f"{dataset.dataset_name}: repeat {repeat_id}, fold {fold_id}: cold_{role} needs "
                    f"{n_fold_pos} unlabeled negatives, have {n_cand}"
                )
            chosen = rng.choice(n_cand, size=n_fold_pos, replace=False)
            sampled_neg_parts.append(np.column_stack((neg_l[chosen], neg_r[chosen])))
            sampled_neg_folds.append(np.full(n_fold_pos, fold_id, dtype=np.int8))

        neg_pairs[repeat_id] = np.vstack(sampled_neg_parts)
        fold_ids[repeat_id, :n_pos] = pos_folds
        fold_ids[repeat_id, n_pos:] = np.concatenate(sampled_neg_folds)

        all_pairs = np.concatenate((dataset.positive_pairs, neg_pairs[repeat_id]))  # [2*N_pos, 2]
        pair_groups = node_groups[all_pairs[:, role_col]]

        for fold_id in range(n_folds):
            context = f"{dataset.dataset_name}: cold_{role} repeat {repeat_id}, fold {fold_id}"
            test_mask = fold_ids[repeat_id] == fold_id
            train_mask = ~test_mask
            train_idx = np.flatnonzero(train_mask)
            train_labels = labels[train_idx]
            train_groups = pair_groups[train_idx]

            test_groups = set(pair_groups[test_mask].tolist())
            outer_groups = set(train_groups.tolist())
            if not test_groups.isdisjoint(outer_groups):
                raise RuntimeError(f"{context}: outer {role} group leakage detected")

            n_train_pos_g = np.unique(train_groups[train_labels == 1]).size
            n_train_neg_g = np.unique(train_groups[train_labels == 0]).size
            if min(n_train_pos_g, n_train_neg_g) < n_inner:
                raise ValueError(
                    f"{context}: inner split requires at least {n_inner} {role} groups per class, "
                    f"got {n_train_pos_g} positive and {n_train_neg_g} negative"
                )
            inner = StratifiedGroupKFold(n_splits=n_inner, shuffle=True, random_state=rng)
            inner_train, val = next(inner.split(train_labels, train_labels, train_groups))
            if np.unique(train_labels[val]).size != 2 or np.unique(train_labels[inner_train]).size != 2:
                raise ValueError(f"{context}: train_inner and val_inner must contain both classes")
            if not set(train_groups[val].tolist()).isdisjoint(set(train_groups[inner_train].tolist())):
                raise RuntimeError(f"{context}: inner {role} group leakage detected")
            inner_val_mask[repeat_id, fold_id, train_idx[val]] = True

    metadata = {
        "dataset_name": dataset.dataset_name,
        "dataset_sha256": dataset.dataset_sha256,
        "n_repeats": n_repeats,
        "n_folds": n_folds,
        "base_seed": base_seed,
        "inner_val_ratio": inner_val_ratio,
    }
    arrays = {
        "repeat_seeds": repeat_seeds,
        "neg_pairs": neg_pairs,
        "fold_ids": fold_ids,
        "inner_val_mask": inner_val_mask,
    }
    return CVSplits(**metadata, **arrays, splits_sha256=content_sha256(metadata, arrays))


def generate_cold_node_cv_splits(
    dataset: CanonicalDataset,
    cold_mode: str,
    n_repeats: int = 5,
    n_folds: int = 5,
    base_seed: int = 2026,
    inner_val_ratio: float = 0.10,
) -> CVSplits:
    """Generate strict cold-ligand, cold-receptor, or cold-both repeated CV splits."""
    if cold_mode not in ("ligand", "receptor", "both"):
        raise ValueError(f"cold_mode must be 'ligand', 'receptor', or 'both', got {cold_mode!r}")

    l_seq_groups = _canonical_seq_groups(dataset.ligand_seqs)
    r_seq_groups = _canonical_seq_groups(dataset.receptor_seqs)
    if cold_mode == "ligand":
        return _build_cold_single_role_splits(
            dataset, "ligand", l_seq_groups, n_repeats, n_folds, base_seed, inner_val_ratio,
        )
    if cold_mode == "receptor":
        return _build_cold_single_role_splits(
            dataset, "receptor", r_seq_groups, n_repeats, n_folds, base_seed, inner_val_ratio,
        )

    _validate_split_args(n_repeats, n_folds, inner_val_ratio)
    n_ligands, n_receptors = len(dataset.ligand_ids), len(dataset.receptor_ids)
    n_pos = len(dataset.positive_pairs)
    pos_l, pos_r = dataset.positive_pairs.T
    l_group_weights = np.bincount(l_seq_groups[pos_l], minlength=int(l_seq_groups.max()) + 1)
    r_group_weights = np.bincount(r_seq_groups[pos_r], minlength=int(r_seq_groups.max()) + 1)
    if int(np.count_nonzero(l_group_weights)) < n_folds or int(np.count_nonzero(r_group_weights)) < n_folds:
        raise ValueError(
            f"{dataset.dataset_name}: cold_both requires at least {n_folds} positive ligand and receptor groups"
        )

    unlabeled_mask = np.ones((n_ligands, n_receptors), dtype=bool)
    unlabeled_mask[pos_l, pos_r] = False

    labels = np.repeat(np.array([1, 0], dtype=np.int64), n_pos)  # [2*N_pos]
    repeat_seeds = np.arange(base_seed, base_seed + n_repeats, dtype=np.int64)
    neg_pairs = np.empty((n_repeats, n_pos, 2), dtype=np.int64)
    fold_ids = np.full((n_repeats, 2 * n_pos), -1, dtype=np.int8)
    inner_val_mask = np.zeros((n_repeats, n_folds, 2 * n_pos), dtype=bool)
    outer_train_mask = np.zeros((n_repeats, n_folds, 2 * n_pos), dtype=bool)
    n_inner = max(2, round(1.0 / inner_val_ratio))

    for repeat_id, seed in enumerate(repeat_seeds):
        rng = np.random.RandomState(seed)
        lf = _partition_groups_balanced(l_group_weights, n_folds, rng)[l_seq_groups]  # [N_L]
        rf = _partition_groups_balanced(r_group_weights, n_folds, rng)[r_seq_groups]  # [N_R]

        pos_a = lf[pos_l]
        pos_b = rf[pos_r]
        block_counts = np.zeros((n_folds, n_folds), dtype=np.int64)
        np.add.at(block_counts, (pos_a, pos_b), 1)
        for fold_id in range(n_folds):
            if block_counts[fold_id, fold_id] < 1:
                raise ValueError(
                    f"{dataset.dataset_name}: cold_both repeat {repeat_id}, fold {fold_id}: "
                    "diagonal test block has 0 positives"
                )

        l_by_fold = [np.flatnonzero(lf == a) for a in range(n_folds)]
        r_by_fold = [np.flatnonzero(rf == b) for b in range(n_folds)]
        sampled_neg_parts: list[np.ndarray] = []
        for a in range(n_folds):
            la = l_by_fold[a]
            for b in range(n_folds):
                c_ab = int(block_counts[a, b])
                if c_ab == 0:
                    continue
                rb = r_by_fold[b]
                rel_l, rel_r = np.nonzero(unlabeled_mask[np.ix_(la, rb)])
                n_cand = len(rel_l)
                if n_cand < c_ab:
                    raise ValueError(
                        f"{dataset.dataset_name}: cold_both repeat {repeat_id}, block ({a},{b}): "
                        f"need {c_ab} unlabeled negatives, have {n_cand}"
                    )
                chosen = rng.choice(n_cand, size=c_ab, replace=False)
                sampled_neg_parts.append(np.column_stack((la[rel_l[chosen]], rb[rel_r[chosen]])))

        neg_pairs[repeat_id] = np.vstack(sampled_neg_parts)
        all_pairs = np.concatenate((dataset.positive_pairs, neg_pairs[repeat_id]))  # [2*N_pos, 2]
        pair_a = lf[all_pairs[:, 0]]
        pair_b = rf[all_pairs[:, 1]]
        diag_mask = pair_a == pair_b
        fold_ids[repeat_id, diag_mask] = pair_a[diag_mask]

        for fold_id in range(n_folds):
            context = f"{dataset.dataset_name}: cold_both repeat {repeat_id}, fold {fold_id}"
            ot_mask = (pair_a != fold_id) & (pair_b != fold_id)
            outer_train_mask[repeat_id, fold_id] = ot_mask
            test_mask = fold_ids[repeat_id] == fold_id

            if np.unique(labels[test_mask]).size != 2 or np.unique(labels[ot_mask]).size != 2:
                raise ValueError(f"{context}: test_outer and train_outer must contain both classes")

            test_l = set(all_pairs[test_mask, 0].tolist())
            test_r = set(all_pairs[test_mask, 1].tolist())
            train_l = set(all_pairs[ot_mask, 0].tolist())
            train_r = set(all_pairs[ot_mask, 1].tolist())
            if not test_l.isdisjoint(train_l) or not test_r.isdisjoint(train_r):
                raise RuntimeError(f"{context}: strict cold-both node leakage detected")

            train_idx = np.flatnonzero(ot_mask)
            train_labels = labels[train_idx]
            train_l_groups = l_seq_groups[all_pairs[train_idx, 0]]
            n_train_pos_g = np.unique(train_l_groups[train_labels == 1]).size
            n_train_neg_g = np.unique(train_l_groups[train_labels == 0]).size
            if min(n_train_pos_g, n_train_neg_g) < n_inner:
                raise ValueError(
                    f"{context}: inner split requires at least {n_inner} ligand groups per class, "
                    f"got {n_train_pos_g} positive and {n_train_neg_g} negative"
                )
            inner = StratifiedGroupKFold(n_splits=n_inner, shuffle=True, random_state=rng)
            inner_train, val = next(inner.split(train_labels, train_labels, train_l_groups))
            if np.unique(train_labels[val]).size != 2 or np.unique(train_labels[inner_train]).size != 2:
                raise ValueError(f"{context}: train_inner and val_inner must contain both classes")
            if not set(train_l_groups[val].tolist()).isdisjoint(set(train_l_groups[inner_train].tolist())):
                raise RuntimeError(f"{context}: inner cold-ligand group leakage detected")
            inner_val_mask[repeat_id, fold_id, train_idx[val]] = True

    metadata = {
        "dataset_name": dataset.dataset_name,
        "dataset_sha256": dataset.dataset_sha256,
        "n_repeats": n_repeats,
        "n_folds": n_folds,
        "base_seed": base_seed,
        "inner_val_ratio": inner_val_ratio,
    }
    arrays = {
        "repeat_seeds": repeat_seeds,
        "neg_pairs": neg_pairs,
        "fold_ids": fold_ids,
        "inner_val_mask": inner_val_mask,
        "outer_train_mask": outer_train_mask,
    }
    return CVSplits(**metadata, **arrays, splits_sha256=content_sha256(metadata, arrays))


def generate_seq_cluster_cv_splits(
    dataset: CanonicalDataset,
    identity_threshold: float = 0.40,
    cluster_mode: str = "pair",
    n_repeats: int = 5,
    n_folds: int = 5,
    base_seed: int = 2026,
    inner_val_ratio: float = 0.10,
) -> CVSplits:
    """Generate CV splits grouped by sequence-identity homologous clusters."""
    if cluster_mode not in ("pair", "ligand", "receptor"):
        raise ValueError(f"cluster_mode must be 'pair', 'ligand', or 'receptor', got {cluster_mode!r}")

    if cluster_mode == "ligand":
        l_cluster = cluster_sequences_by_identity(dataset.ligand_seqs, identity_threshold)
        return _build_cold_single_role_splits(
            dataset, "ligand", l_cluster, n_repeats, n_folds, base_seed, inner_val_ratio,
        )
    if cluster_mode == "receptor":
        r_cluster = cluster_sequences_by_identity(dataset.receptor_seqs, identity_threshold)
        return _build_cold_single_role_splits(
            dataset, "receptor", r_cluster, n_repeats, n_folds, base_seed, inner_val_ratio,
        )

    _validate_split_args(n_repeats, n_folds, inner_val_ratio)
    l_cluster = cluster_sequences_by_identity(dataset.ligand_seqs, identity_threshold)
    r_cluster = cluster_sequences_by_identity(dataset.receptor_seqs, identity_threshold)
    n_l_clusters = int(l_cluster.max()) + 1
    n_r_clusters = int(r_cluster.max()) + 1
    pos_l, pos_r = dataset.positive_pairs.T
    pos_groups = l_cluster[pos_l] * n_r_clusters + r_cluster[pos_r]
    n_pos_groups = np.unique(pos_groups).size
    if n_pos_groups < n_folds:
        raise ValueError(
            f"n_folds={n_folds} requires at least one positive cluster-pair group per fold; "
            f"{dataset.dataset_name} has {n_pos_groups} positive cluster-pair groups"
        )

    pos_cluster_grid = np.zeros((n_l_clusters, n_r_clusters), dtype=bool)
    pos_cluster_grid[l_cluster[pos_l], r_cluster[pos_r]] = True
    candidates = np.flatnonzero(~pos_cluster_grid[l_cluster[:, None], r_cluster[None, :]])
    n_pos = len(pos_groups)
    if len(candidates) < n_pos:
        raise ValueError(
            f"{dataset.dataset_name}: need {n_pos} working negatives, have {len(candidates)} "
            "pairs outside the positive homologous cluster pairs"
        )

    labels = np.repeat(np.array([1, 0], dtype=np.int64), n_pos)  # [2*N_pos]
    repeat_seeds = np.arange(base_seed, base_seed + n_repeats, dtype=np.int64)
    neg_pairs = np.empty((n_repeats, n_pos, 2), dtype=np.int64)
    fold_ids = np.empty((n_repeats, 2 * n_pos), dtype=np.int8)
    inner_val_mask = np.zeros((n_repeats, n_folds, 2 * n_pos), dtype=bool)
    n_inner = max(2, round(1.0 / inner_val_ratio))

    for repeat_id, seed in enumerate(repeat_seeds):
        rng = np.random.RandomState(seed)
        sampled = rng.choice(candidates, size=n_pos, replace=False)
        neg_l, neg_r = np.divmod(sampled, len(r_cluster))
        neg_pairs[repeat_id] = np.column_stack((neg_l, neg_r))
        groups = np.concatenate((pos_groups, l_cluster[neg_l] * n_r_clusters + r_cluster[neg_r]))
        outer = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=rng)
        for fold_id, (train, test) in enumerate(outer.split(labels, labels, groups)):
            context = f"{dataset.dataset_name}: seq_cluster_pair repeat {repeat_id}, fold {fold_id}"
            train_labels, train_groups = labels[train], groups[train]
            if not set(groups[test].tolist()).isdisjoint(set(train_groups.tolist())):
                raise RuntimeError(f"{context}: outer cluster-pair leakage detected")
            n_train_pos = np.unique(train_groups[train_labels == 1]).size
            n_train_neg = np.unique(train_groups[train_labels == 0]).size
            if min(n_train_pos, n_train_neg) < n_inner:
                raise ValueError(
                    f"{context}: inner split requires at least {n_inner} cluster-pair groups per class, "
                    f"got {n_train_pos} positive and {n_train_neg} negative"
                )
            if np.unique(labels[test]).size != 2:
                raise ValueError(f"{context}: test_outer must contain both classes")
            inner = StratifiedGroupKFold(n_splits=n_inner, shuffle=True, random_state=rng)
            inner_train, val = next(inner.split(train_labels, train_labels, train_groups))
            if np.unique(train_labels[val]).size != 2 or np.unique(train_labels[inner_train]).size != 2:
                raise ValueError(f"{context}: train_inner and val_inner must contain both classes")
            if not set(train_groups[val].tolist()).isdisjoint(set(train_groups[inner_train].tolist())):
                raise RuntimeError(f"{context}: inner cluster-pair leakage detected")
            fold_ids[repeat_id, test] = fold_id
            inner_val_mask[repeat_id, fold_id, train[val]] = True

    metadata = {
        "dataset_name": dataset.dataset_name,
        "dataset_sha256": dataset.dataset_sha256,
        "n_repeats": n_repeats,
        "n_folds": n_folds,
        "base_seed": base_seed,
        "inner_val_ratio": inner_val_ratio,
    }
    arrays = {
        "repeat_seeds": repeat_seeds,
        "neg_pairs": neg_pairs,
        "fold_ids": fold_ids,
        "inner_val_mask": inner_val_mask,
    }
    return CVSplits(**metadata, **arrays, splits_sha256=content_sha256(metadata, arrays))


def save_splits(splits: CVSplits, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fields = {key: value for key, value in vars(splits).items() if value is not None}
    with out_path.open("wb") as stream:
        np.savez_compressed(stream, **fields)


def load_splits(in_path: Path, expected_dataset_sha256: str | None = None) -> CVSplits:
    with np.load(in_path, allow_pickle=False) as archive:
        fields = dict(archive)
    arrays = {key: fields.pop(key) for key in ("repeat_seeds", "neg_pairs", "fold_ids", "inner_val_mask")}
    for name in ['outer_train_mask','inner_train_mask']:
        if name in fields:
            mask=fields.pop(name)
            if mask.dtype!=np.bool_ or mask.shape!=arrays['inner_val_mask'].shape:
                raise ValueError(f'{in_path}: invalid {name} shape/dtype')
            arrays[name]=mask
    stored = fields.pop("splits_sha256").item()
    metadata = {key: value.item() for key, value in fields.items()}
    actual = content_sha256(metadata, arrays)
    if actual != stored:
        raise ValueError(f"{in_path}: splits_sha256 mismatch, stored {stored}, computed {actual}")
    if expected_dataset_sha256 is not None and metadata["dataset_sha256"] != expected_dataset_sha256:
        raise ValueError(
            f"{in_path}: dataset_sha256 mismatch, expected {expected_dataset_sha256}, "
            f"got {metadata['dataset_sha256']}"
        )
    return CVSplits(**metadata, **arrays, splits_sha256=stored)


def get_fold_data(
    dataset: CanonicalDataset, splits: CVSplits, repeat_id: int, fold_id: int,
) -> dict[str, np.ndarray]:
    if dataset.dataset_sha256 != splits.dataset_sha256:
        raise ValueError(
            f"{dataset.dataset_name}: dataset_sha256 mismatch with {splits.dataset_name} splits"
        )
    if not 0 <= repeat_id < splits.n_repeats or not 0 <= fold_id < splits.n_folds:
        raise ValueError(
            f"repeat_id={repeat_id}, fold_id={fold_id} outside {splits.n_repeats}x{splits.n_folds} splits"
        )

    n_pos = len(dataset.positive_pairs)
    pairs = np.concatenate((dataset.positive_pairs, splits.neg_pairs[repeat_id]))  # [2*N_pos, 2]
    labels = np.repeat(np.array([1, 0], dtype=np.int64), n_pos)  # [2*N_pos]
    test = splits.fold_ids[repeat_id] == fold_id
    if splits.outer_train_mask is None:
        outer_train = ~test
    else:
        if splits.outer_train_mask.dtype != np.bool_ or splits.outer_train_mask.shape != splits.inner_val_mask.shape:
            raise ValueError(
                f"outer_train_mask must be bool with shape {splits.inner_val_mask.shape}, "
                f"got {splits.outer_train_mask.dtype} {splits.outer_train_mask.shape}"
            )
        outer_train = splits.outer_train_mask[repeat_id, fold_id]
    val = splits.inner_val_mask[repeat_id, fold_id]
    if (outer_train & test).any():
        raise ValueError(
            f"{dataset.dataset_name}: repeat {repeat_id}, fold {fold_id}: train_outer overlaps test_outer"
        )
    if (val & ~outer_train).any():
        raise ValueError(
            f"{dataset.dataset_name}: repeat {repeat_id}, fold {fold_id}: val_inner is not a subset of train_outer"
        )
    inner_train = outer_train & ~val
    if splits.inner_train_mask is not None:
        inner_train=splits.inner_train_mask[repeat_id,fold_id]
        if (inner_train & ~outer_train).any() or (inner_train & val).any():
            raise ValueError('invalid strict nested inner mask')

    data = {}
    for name, mask in (
        ("train_inner", inner_train), ("val_inner", val),
        ("train_outer", outer_train), ("test_outer", test),
    ):
        data[f"{name}_pairs"] = pairs[mask]
        data[f"{name}_labels"] = labels[mask]
    data["train_inner_pos_pairs"] = dataset.positive_pairs[inner_train[:n_pos]]
    data["train_outer_pos_pairs"] = dataset.positive_pairs[outer_train[:n_pos]]
    return data
