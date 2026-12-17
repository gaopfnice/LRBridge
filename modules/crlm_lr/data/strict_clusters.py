"""Exhaustive 40% full-global-identity clustering without heuristic rejection."""
from collections import Counter
from pathlib import Path
import json
import time

import numpy as np
import parasail

from crlm_lr.data.splits import _bit_lcs_length, _precompute_bitmasks


def exact_identity(a: str, b: str, matrices: dict | None = None) -> tuple[int, int]:
    """Full NW score (2,-1,-3), with exact matches as a strict tie breaker."""
    if not a or not b or not a.isascii() or not b.isascii():
        raise ValueError('alignment requires nonempty ASCII sequences')
    scale = 1 << max(len(a), len(b)).bit_length()
    cache = {} if matrices is None else matrices
    alphabet = ''.join(sorted(set(a+b)))
    key = (scale, alphabet)
    if key not in cache:
        cache[key] = parasail.matrix_create(alphabet, 2*scale+1, -scale)
    result = parasail.nw_scan_64(a, b, 3*scale, 3*scale, cache[key])
    if result.saturated:
        raise RuntimeError(f'64-bit alignment saturated: {len(a)}, {len(b)}')
    matches = int(result.score) % scale
    if not 0 <= matches <= min(len(a), len(b)):
        raise RuntimeError('invalid packed alignment match count')
    return matches, max(len(a), len(b))


def strict_clusters(sequences: list[str], destination: Path) -> tuple[np.ndarray, np.ndarray]:
    """Return cluster IDs and a certified upper bound for every pair's identity.

    Only mathematically safe length, amino-acid count and exact-LCS upper bounds
    skip DP. Every pair capable of reaching 40% is aligned with full unbanded NW.
    All >=40% links are retained, including links within connected components.
    """
    if not sequences or any(not s or not s.isascii() for s in sequences):
        raise ValueError('all clustering sequences must be nonempty ASCII strings')
    destination.mkdir(parents=True, exist_ok=True)
    unique = list(dict.fromkeys(sequences))
    lookup = {s:i for i,s in enumerate(unique)}
    inverse = np.array([lookup[s] for s in sequences], dtype=np.int64)
    n = len(unique)
    if (destination/'clusters.npz').exists() and (destination/'audit.json').exists():
        with np.load(destination/'clusters.npz',allow_pickle=False) as z:
            if z['unique_sequences'].tolist()!=unique or not np.array_equal(z['inverse'],inverse):raise ValueError('cluster cache sequence identity mismatch')
            return z['cluster_ids'].copy(),z['identity_upper_bounds'][np.ix_(inverse,inverse)].copy()
    upper = np.eye(n, dtype=np.float64)
    aligned = np.eye(n, dtype=bool)
    masks = _precompute_bitmasks(unique)
    counts = [Counter(s) for s in unique]
    parent = list(range(n))
    edges = []
    edge_identity = []
    cache = {}
    stats = {'length_rejected':0, 'composition_rejected':0, 'lcs_rejected':0, 'nw_aligned':0}
    start = time.time();begin=0
    checkpoint=destination/'checkpoint.npz'
    if checkpoint.exists():
        with np.load(checkpoint,allow_pickle=False) as z:
            if z['unique_sequences'].tolist()!=unique:raise ValueError('checkpoint sequence mismatch')
            upper=z['upper'].copy();aligned=z['aligned'].copy();parent=z['parent'].tolist();edges=z['edges'].tolist();edge_identity=z['edge_identity'].tolist();stats=json.loads(str(z['stats']));begin=int(z['next_row'])

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i in range(begin,n):
        a=unique[i]
        for j in range(i+1,n):
            b = unique[j]
            maximum = max(len(a),len(b))
            possible = min(len(a),len(b))
            if possible * 5 < maximum * 2:
                stats['length_rejected'] += 1
            else:
                possible = sum(min(v, counts[j].get(aa,0)) for aa,v in counts[i].items())
                if possible * 5 < maximum * 2:
                    stats['composition_rejected'] += 1
                else:
                    possible = _bit_lcs_length(a,masks[j]) if len(a)<=len(b) else _bit_lcs_length(b,masks[i])
                    if possible * 5 < maximum * 2:
                        stats['lcs_rejected'] += 1
                    else:
                        possible,maximum = exact_identity(a,b,cache)
                        aligned[i,j] = aligned[j,i] = True
                        stats['nw_aligned'] += 1
            upper[i,j] = upper[j,i] = possible/maximum
            if possible * 5 >= maximum * 2:
                if not aligned[i,j]:
                    raise RuntimeError('threshold edge requires exact global alignment')
                edges.append((i,j))
                edge_identity.append(possible/maximum)
                x,y = find(i),find(j)
                parent[max(x,y)] = min(x,y)
        if i % 50 == 0:
            tmp=destination/'checkpoint.tmp'
            with tmp.open('wb') as stream:np.savez_compressed(stream,unique_sequences=np.array(unique),upper=upper,aligned=aligned,parent=np.array(parent),edges=np.array(edges,dtype=np.int64).reshape(-1,2),edge_identity=np.array(edge_identity),stats=np.array(json.dumps(stats)),next_row=np.array(i+1))
            tmp.replace(checkpoint)
            print(json.dumps({'clustering':str(destination), 'row':i, 'n_unique':n,
                              'elapsed_seconds':round(time.time()-start,1), **stats}), flush=True)
    roots = [find(i) for i in range(n)]
    root_ids = {r:i for i,r in enumerate(sorted(set(roots)))}
    unique_clusters = np.array([root_ids[r] for r in roots],dtype=np.int64)
    cross = unique_clusters[:,None] != unique_clusters[None,:]
    if np.any(upper[cross] >= .4):
        raise RuntimeError('cross-cluster global identity bound reaches threshold')
    expanded = upper[np.ix_(inverse,inverse)]
    ids = unique_clusters[inverse]
    np.savez_compressed(destination/'clusters.npz', cluster_ids=ids, inverse=inverse,
                        unique_sequences=np.array(unique), unique_cluster_ids=unique_clusters,
                        identity_upper_bounds=upper, exact_aligned=aligned,
                        threshold_edges=np.array(edges,dtype=np.int64).reshape(-1,2),
                        threshold_edge_identities=np.array(edge_identity))
    report = {'n_sequences':len(sequences), 'n_unique':n, 'n_clusters':len(root_ids),
              'n_threshold_edges':len(edges), 'identity_threshold':.4,
              'algorithm':'full unbanded NW; score 2/-1/-3, ties maximize matches; matches/max(length)',
              'safe_prefilters':['length ratio', 'amino-acid count bound', 'exact bit-LCS upper bound'],
              'heuristic_prefilters':False, 'all_unique_pairs_accounted_for':sum(stats.values())==n*(n-1)//2,
              'max_cross_cluster_identity_upper_bound':float(upper[cross].max()) if np.any(cross) else None,
              'seconds':time.time()-start, **stats}
    if not report['all_unique_pairs_accounted_for']:
        raise RuntimeError('incomplete all-pair clustering audit')
    (destination/'audit.json').write_text(json.dumps(report,indent=2)+'\n')
    checkpoint.unlink(missing_ok=True)
    return ids,expanded
