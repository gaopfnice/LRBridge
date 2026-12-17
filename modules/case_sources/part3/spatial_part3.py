from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from scipy.ndimage import label
from scipy.ndimage import distance_transform_edt

BIN_UM = 8.0

DIST_EDGES = np.arange(
    -400, 401, 50
)


def clear_tissue_segments(cm, starts, ends):
    """Conservative supercover check: a straight segment may not cross tissue gaps."""
    valid=np.ones(len(starts),bool)
    delta=ends-starts
    steps=np.max(np.abs(delta),axis=1)*2
    for k in range(1,int(steps.max(initial=0))+1):
        ids=np.flatnonzero(valid & (steps>=k))
        if not len(ids):continue
        t=k/steps[ids]
        points=starts[ids]+t[:,None]*delta[ids]
        lo=np.floor(points+1e-9).astype(int);hi=np.ceil(points-1e-9).astype(int)
        valid[ids] &= cm[lo[:,0],lo[:,1]] & cm[hi[:,0],hi[:,1]] & cm[lo[:,0],hi[:,1]] & cm[hi[:,0],lo[:,1]]
    return valid


def signed_distance(tissue, tumor):
    """Original internal-interface Euclidean proxy, cropped equivalently by component.

    Conservative path validation marks a location NA if its nearest-interface
    segment crosses a non-tissue hole or crack. This is not a geodesic distance.
    """
    from scipy.ndimage import find_objects
    tissue=np.asarray(tissue,dtype=bool);tumor=np.asarray(tumor,dtype=bool)
    assert tissue.shape==tumor.shape and not (tumor & ~tissue).any()
    components,n_components=label(tissue)
    output=np.full(tissue.shape,np.nan)
    for ident,box in enumerate(find_objects(components),1):
        if box is None:continue
        cm=components[box]==ident;inside=cm & tumor[box];outside=cm & ~tumor[box]
        if not inside.any() or not outside.any():continue
        ii=np.zeros_like(cm);oi=np.zeros_like(cm)
        for axis in [0,1]:
            a=[slice(None)]*2;b=[slice(None)]*2;a[axis]=slice(0,-1);b[axis]=slice(1,None);a,b=tuple(a),tuple(b)
            ab=inside[a] & outside[b];ba=outside[a] & inside[b]
            ii[a]|=ab;oi[b]|=ab;oi[a]|=ba;ii[b]|=ba
        if not ii.any() or not oi.any():continue
        dest=output[box]
        for mask,interface,sign in [(inside,ii,-1),(outside,oi,1)]:
            dist,nearest=distance_transform_edt(~interface,sampling=BIN_UM,return_indices=True)
            starts=np.argwhere(mask)
            for st in range(0,len(starts),8192):
                q=starts[st:st+8192];ends=nearest[:,q[:,0],q[:,1]].T
                valid=clear_tissue_segments(cm,q,ends);q=q[valid]
                dest[q[:,0],q[:,1]]=sign*(dist[q[:,0],q[:,1]]+BIN_UM/2)
    return output


def grid_from_table(g):
    assert not g.duplicated(
        ["row", "col"]
    ).any()

    coords = g[
        ["row", "col"]
    ].to_numpy(dtype=int)

    offset = coords.min(axis=0)

    coords = coords - offset

    shape = tuple(
        coords.max(axis=0) + 1
    )

    if shape[0] * shape[1] > 50_000_000:
        raise MemoryError(
            "Unexpected grid extent; "
            "audit coordinate units"
        )

    tissue = np.zeros(shape, bool)

    tissue[
        coords[:, 0],
        coords[:, 1]
    ] = True

    return tissue, coords


def distance_profiles(
    frame, features
):
    frame = frame.copy()

    frame["distance_band"] = pd.cut(
        frame.distance_um,
        bins=DIST_EDGES,
        right=False,
        include_lowest=True
    )

    rows = []

    for interval, q in frame.groupby(
        "distance_band",
        observed=True
    ):
        for feature in features:
            x = q[feature].dropna()

            rows.append({
                "feature": feature,
                "left_um": interval.left,
                "right_um": interval.right,
                "mid_um": interval.mid,
                "n_bins_total": len(q),
                "n_evaluable": len(x),

                "mean": (
                    x.mean()
                    if len(x) >= 20
                    else np.nan
                ),

                "median": (
                    x.median()
                    if len(x) >= 20
                    else np.nan
                ),

                "positive_fraction": (
                    (x > 0).mean()
                    if len(x) >= 20
                    else np.nan
                )
            })

    return pd.DataFrame(rows)


def run(table, out, patient):
    out = Path(out)
    out.mkdir(
        parents=True, exist_ok=True
    )

    g = pd.read_csv(
        table, sep="\t"
    )

    required = [
        "row",
        "col",
        "tumor_region",
        "boundary_source",
        "cell_type"
    ]

    if not set(required).issubset(
        g.columns
    ):
        raise ValueError(
            "Audited region inputs missing"
        )

    assert g.tumor_region.isin(
        [0, 1]
    ).all()

    assert (
        g.boundary_source.nunique()
        == 1
    )

    tissue, coords = grid_from_table(g)

    tumor = np.zeros_like(tissue)

    tumor[
        coords[:, 0],
        coords[:, 1]
    ] = g.tumor_region.eq(
        1
    ).to_numpy()

    dist = signed_distance(
        tissue, tumor
    )

    g["distance_um"] = dist[
        coords[:, 0],
        coords[:, 1]
    ]

    g["patient"] = patient

    features = [
        f for f in [
            "collagen_expression",
            "core_matrisome_expression",
            "spp1_tumor_near_score",
            "spp1_cd8_near_score"
        ]
        if f in g
    ]

    # Cell-type fractions are measured
    # separately from gene expression.
    # Missing labels remain NA.

    valid_type = g.cell_type.notna()

    for name in [
        "CAF", "TAM", "Tumor",
        "CD8_T", "CD4_T",
        "Endothelial"
    ]:
        field = "fraction_" + name

        g[field] = (
            g.cell_type.eq(name)
            .astype(float)
            .where(valid_type)
        )

        features.append(field)

    prof = distance_profiles(
        g, features
    )

    prof["patient"] = patient

    prof["boundary_source"] = (
        g.boundary_source.iloc[0]
    )

    g.to_csv(
        out / (
            f"{patient}_boundary_bins.tsv.gz"
        ),
        sep="\t",
        index=False,
        na_rep="NA"
    )

    prof.to_csv(
        out / (
            f"{patient}_distance_profiles.tsv"
        ),
        sep="\t",
        index=False,
        na_rep="NA"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()

    p.add_argument("--table", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--patient", required=True)

    a = p.parse_args()

    run(a.table, a.out, a.patient)

