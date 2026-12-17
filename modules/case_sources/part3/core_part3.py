from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd
from scipy import sparse

PATIENTS = ["P2", "P3", "P5"]
MIN_CELLS = 20
MIN_DET = 0.10

LR = ["ligand", "receptor"]
KEY = ["sender", "receiver"] + LR


def read_tsv(path):
    return pd.read_csv(path, sep="\t")


def write_tsv(df, path):
    path = Path(path)
    path.parent.mkdir(
        parents=True, exist_ok=True
    )
    df.to_csv(
        path,
        sep="\t",
        index=False,
        na_rep="NA"
    )


def bounded_effect(t, n):
    t = np.asarray(t, dtype=float)
    n = np.asarray(n, dtype=float)

    den = t + n

    return np.divide(
        t - n,
        den,
        out=np.full_like(den, np.nan),
        where=(
            np.isfinite(t)
            & np.isfinite(n)
            & (den > 0)
        )
    )


def validate_counts(X):
    if not sparse.issparse(X):
        raise TypeError(
            "Counts must be a sparse matrix"
        )

    if (
        not np.isfinite(X.data).all()
        or (X.data < 0).any()
        or not np.equal(
            X.data, np.floor(X.data)
        ).all()
    ):
        raise ValueError(
            "Input is not raw integer counts"
        )


def log_cp10k(X):
    validate_counts(X)

    X = X.astype(
        np.float64
    ).tocsr(copy=True)

    X.sum_duplicates()
    X.eliminate_zeros()

    lib = np.asarray(
        X.sum(axis=1)
    ).ravel()

    scale = np.divide(
        10000.0,
        lib,
        out=np.zeros(len(lib)),
        where=lib > 0
    )

    X = X.multiply(
        scale[:, None]
    ).tocsr()

    X.data = np.log1p(X.data)

    return X, lib


def validate_resources(resources):
    required = LR + ["source"]

    if not set(required).issubset(
        resources.columns
    ):
        raise ValueError(
            "Missing resource fields"
        )

    if resources[required].isna().any().any():
        raise ValueError(
            "Missing resource identity"
        )

    if resources.duplicated(LR).any():
        raise ValueError(
            "Duplicate directed L-R pairs"
        )

    counts = resources.source.value_counts()

    assert counts.get("Known", 0) == 3390
    assert counts.get("Predicted", 0) == 887
    assert len(resources) == 4277

    return resources.copy()


def expression_stats(
    X, genes, obs, required_genes
):
    """
    X: raw counts, cells x genes.

    obs:
    cell_id, lineage, include

    Input row order must already be
    verified against the original data.
    """

    genes = pd.Index(genes)

    if genes.has_duplicates:
        raise ValueError(
            "Duplicated gene symbols: "
            "resolve using audited original mapping"
        )

    assert X.shape == (
        len(obs), len(genes)
    )

    Z, lib = log_cp10k(X)

    obs = obs.reset_index(drop=True)

    measured = [
        g for g in required_genes
        if g in genes
    ]

    idx = genes.get_indexer(measured)

    keep = (
        obs["include"].eq(1).to_numpy()
        & (lib > 0)
    )

    rows = []

    for lineage in sorted(
        obs.loc[
            obs.include.eq(1),
            "lineage"
        ].dropna().unique()
    ):
        mask = (
            keep
            & obs.lineage.eq(
                lineage
            ).to_numpy()
        )

        n = int(mask.sum())

        if n == 0:
            continue

        z = Z[mask][:, idx].tocsr()

        means = np.asarray(
            z.mean(axis=0)
        ).ravel()

        det = np.asarray(
            (z > 0).sum(axis=0)
        ).ravel() / n

        frame = pd.DataFrame({
            "lineage": lineage,
            "gene": measured,
            "n_cells": n,
            "mean": means,
            "det": det
        })

        rows.append(frame)

    if not rows:
        raise ValueError(
            "No eligible cell statistics"
        )

    stats = pd.concat(
        rows, ignore_index=True
    )

    assert not stats.duplicated(
        ["lineage", "gene"]
    ).any()

    composition = (
        obs.loc[keep]
        .groupby("lineage")
        .size()
        .rename("n_cells")
        .reset_index()
    )

    composition["fraction"] = (
        composition.n_cells
        / composition.n_cells.sum()
    )

    return stats, composition


def make_communication(
    stats, resources, lineages
):
    """
    Generate scores for all directed
    lineage pairs and all frozen L-R.

    Do not omit expression-ineligible
    records before paired comparison.
    """

    records = []

    for sender in lineages:
        l = stats[
            stats.lineage.eq(sender)
        ][
            ["gene", "mean",
             "det", "n_cells"]
        ].rename(columns={
            "gene": "ligand",
            "mean": "mean_l",
            "det": "det_l",
            "n_cells": "n_sender"
        })

        for receiver in lineages:
            r = stats[
                stats.lineage.eq(receiver)
            ][
                ["gene", "mean",
                 "det", "n_cells"]
            ].rename(columns={
                "gene": "receptor",
                "mean": "mean_r",
                "det": "det_r",
                "n_cells": "n_receiver"
            })

            q = resources.merge(
                l,
                on="ligand",
                how="left",
                validate="many_to_one"
            ).merge(
                r,
                on="receptor",
                how="left",
                validate="many_to_one"
            )

            q["sender"] = sender
            q["receiver"] = receiver

            required = [
                "mean_l", "mean_r",
                "det_l", "det_r",
                "n_sender", "n_receiver"
            ]

            q["measured"] = (
                q[required].notna().all(
                    axis=1
                )
            )

            q["eligible"] = (
                q.measured
                & q.n_sender.ge(MIN_CELLS)
                & q.n_receiver.ge(MIN_CELLS)
                & q.det_l.ge(MIN_DET)
                & q.det_r.ge(MIN_DET)
            )

            q["score_raw"] = (
                q.mean_l * q.mean_r
            )

            q["score"] = (
                q.score_raw.where(
                    q.eligible
                )
            )

            q["reason"] = np.select(
                [
                    ~q.measured,
                    q.n_sender.lt(MIN_CELLS)
                    | q.n_receiver.lt(MIN_CELLS),
                    q.det_l.lt(MIN_DET)
                    | q.det_r.lt(MIN_DET)
                ],
                [
                    "MISSING_GENE_OR_LINEAGE",
                    "INSUFFICIENT_CELLS",
                    "EXPRESSION_INELIGIBLE"
                ],
                default="ELIGIBLE"
            )

            records.append(q)

    result = pd.concat(
        records, ignore_index=True
    )

    assert not result.duplicated(
        KEY
    ).any()

    return result


def pair_conditions(t, n):
    """
    Compare the same frozen L-R and
    the same mapped lineage directions.
    """

    keep = KEY + [
        "source",
        "measured",
        "eligible",
        "reason",
        "score",
        "score_raw",
        "det_l", "det_r",
        "mean_l", "mean_r",
        "n_sender", "n_receiver"
    ]

    out = t[keep].merge(
        n[keep],
        on=KEY + ["source"],
        how="outer",
        suffixes=("_CRC", "_NAT"),
        validate="one_to_one",
        indicator=True
    )

    if not out["_merge"].eq(
        "both"
    ).all():
        raise ValueError(
            "Paired scoring universes differ"
        )

    both_measured = (
        out.measured_CRC
        & out.measured_NAT
    )

    te = out.eligible_CRC
    ne = out.eligible_NAT

    out["status"] = np.select(
        [
            ~both_measured,
            te & ne,
            te & ~ne,
            ~te & ne
        ],
        [
            "NOT_EVALUABLE",
            "COMMON",
            "CRC_ONLY_ELIGIBLE",
            "NAT_ONLY_ELIGIBLE"
        ],
        default="NEITHER_ELIGIBLE"
    )

    common = out.status.eq("COMMON")

    out["paired_effect"] = (
        bounded_effect(
            out.score_CRC.where(common),
            out.score_NAT.where(common)
        )
    )

    out["absolute_change"] = (
        out.score_CRC
        - out.score_NAT
    ).where(common)

    return out.drop(columns="_merge")


def summarize_network(pairs):
    rows = []

    for (s, r), q in pairs.groupby(
        ["sender", "receiver"],
        sort=True
    ):
        t = q[q.eligible_CRC]
        n = q[q.eligible_NAT]

        common = q[
            q.status.eq("COMMON")
        ]

        t_mean = t.score_CRC.mean()
        n_mean = n.score_NAT.mean()

        ct = common.score_CRC.mean()
        cn = common.score_NAT.mean()

        t_sum = (
            t.score_CRC.sum()
            if len(t) else np.nan
        )

        n_sum = (
            n.score_NAT.sum()
            if len(n) else np.nan
        )

        common_sum_t = (
            common.score_CRC.sum()
            if len(common) else np.nan
        )

        common_sum_n = (
            common.score_NAT.sum()
            if len(common) else np.nan
        )

        rows.append({
            "sender": s,
            "receiver": r,

            "n_crc": len(t),
            "n_nat": len(n),
            "n_common": len(common),

            "n_crc_only": int(
                q.status.eq(
                    "CRC_ONLY_ELIGIBLE"
                ).sum()
            ),

            "n_nat_only": int(
                q.status.eq(
                    "NAT_ONLY_ELIGIBLE"
                ).sum()
            ),

            "n_not_evaluable": int(
                q.status.eq(
                    "NOT_EVALUABLE"
                ).sum()
            ),

            "crc_mean_all": t_mean,
            "nat_mean_all": n_mean,

            "crc_sum_all": t_sum,
            "nat_sum_all": n_sum,

            "crc_mean_common": ct,
            "nat_mean_common": cn,

            "crc_sum_common": common_sum_t,
            "nat_sum_common": common_sum_n,

            "effect_common": float(
                bounded_effect(
                    [ct], [cn]
                )[0]
            ),

            "effect_all_mean": float(
                bounded_effect(
                    [t_mean], [n_mean]
                )[0]
            ),

            "effect_all_sum": float(
                bounded_effect(
                    [t_sum], [n_sum]
                )[0]
            )
        })

    return pd.DataFrame(rows)


def consensus(table, keys, value):
    """Mathematically identical grouped reductions, without per-LR Python frames."""
    if table.duplicated(keys + ["patient"]).any():
        raise ValueError("Duplicate patient effect")
    x = table[keys + ["patient", value]].copy()
    x["positive"] = x[value].gt(0).astype(int)
    x["negative"] = x[value].lt(0).astype(int)
    x["zero"] = x[value].eq(0).astype(int)
    z = x.groupby(keys, dropna=False, sort=True).agg(
        n_evaluable=(value,"count"), n_positive=("positive","sum"),
        n_negative=("negative","sum"), n_zero=("zero","sum"),
        median_effect=(value,"median"))
    z["all_three_positive"] = z.n_evaluable.eq(3) & z.n_positive.eq(3)
    z["all_three_negative"] = z.n_evaluable.eq(3) & z.n_negative.eq(3)
    held = x[x.patient.isin(["P2","P5"])].groupby(keys,dropna=False,sort=True)[value].agg(["count","median"])
    held.columns = ["n_p2p5_evaluable","p2p5_median_effect"]
    z = z.join(held,how="left")
    z["n_p2p5_evaluable"] = z.n_p2p5_evaluable.fillna(0).astype(int)
    return z.reset_index()


def ligand_category(ligand, collagen, core):
    if ligand in collagen:
        return "Collagen"

    if ligand in core:
        return "Other core matrisome"

    return "Other ligands"


def summarize_categories(
    pairs, collagen, core
):
    q = pairs.copy()

    q["family"] = q.ligand.map(
        lambda g: ligand_category(
            g, collagen, core
        )
    )

    rows = []

    for (s, r), z in q.groupby(
        ["sender", "receiver"]
    ):
        for condition in ["CRC", "NAT"]:

            for support in [
                "native", "common"
            ]:
                if support == "native":
                    u = z[
                        z[
                            f"eligible_{condition}"
                        ]
                    ].copy()
                else:
                    u = z[
                        z.status.eq("COMMON")
                    ].copy()

                score = f"score_{condition}"

                total = u[score].sum()

                for family, g in u.groupby(
                    "family"
                ):
                    v = g[score].sum()

                    rows.append({
                        "sender": s,
                        "receiver": r,
                        "condition": condition,
                        "support": support,
                        "family": family,
                        "n_lr": len(g),
                        "score_sum": v,
                        "score_mean": (
                            g[score].mean()
                        ),
                        "score_share": (
                            v / total
                            if total > 0
                            else np.nan
                        )
                    })

    return pd.DataFrame(rows)


def summarize_pathways(
    pairs, annotations
):
    """
    Exact L-R pathway membership.
    Multi-family contribution is
    split to prevent double counting.
    """

    ann = annotations[
        LR + ["family"]
    ].dropna().drop_duplicates()

    if ann.family.eq(
        "Unannotated"
    ).any():
        raise ValueError(
            "Unannotated reserved for fallback"
        )

    rows = []

    for condition in ["CRC", "NAT"]:
        for support in ["native", "common"]:

            if support == "native":
                u = pairs[
                    pairs[
                        f"eligible_{condition}"
                    ]
                ].copy()
            else:
                u = pairs[
                    pairs.status.eq("COMMON")
                ].copy()

            score = f"score_{condition}"

            if u.empty:
                continue

            before = u[score].sum()

            u = u.merge(
                ann,
                on=LR,
                how="left"
            )

            u["family"] = (
                u.family.fillna(
                    "Unannotated"
                )
            )

            multiplicity = u.groupby(
                KEY
            ).family.transform("size")

            u["allocated"] = (
                u[score] / multiplicity
            )

            u["pair_weight"] = (
                1.0 / multiplicity
            )

            assert np.isclose(
                before,
                u.allocated.sum(),
                rtol=1e-10,
                atol=1e-10
            )

            z = u.groupby(
                [
                    "sender", "receiver",
                    "family"
                ],
                as_index=False
            ).agg(
                score_sum=(
                    "allocated", "sum"
                ),
                pair_weight=(
                    "pair_weight", "sum"
                ),
                n_records=(
                    "allocated", "size"
                )
            )

            z["score_mean"] = (
                z.score_sum
                / z.pair_weight
            )

            z["score_share"] = (
                z.score_sum
                / z.groupby(
                    ["sender", "receiver"]
                ).score_sum.transform("sum")
            )

            z["condition"] = condition
            z["support"] = support

            rows.append(z)

    return (
        pd.concat(rows, ignore_index=True)
        if rows else pd.DataFrame()
    )


def load_sample(row):
    X = sparse.load_npz(
        row.counts_path
    ).tocsr()

    genes = read_tsv(row.genes_path)

    obs = read_tsv(row.obs_path)

    assert "gene" in genes
    assert "cell_id" in obs
    assert "lineage" in obs
    assert "include" in obs

    assert not obs.cell_id.duplicated().any()

    assert X.shape == (
        len(obs), len(genes)
    )

    return (
        X,
        genes.gene.astype(str).tolist(),
        obs
    )


def run(inputs, out):
    inputs = Path(inputs)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)

    samples = read_tsv(
        inputs / "samples.tsv"
    )

    resources = validate_resources(
        read_tsv(
            inputs / "resources.tsv"
        )
    )

    assert set(samples.patient) == set(
        PATIENTS
    )

    assert len(samples) == 6

    assert not samples.duplicated(
        ["patient", "condition"]
    ).any()

    collagen = set(
        read_tsv(
            inputs / "collagen_genes.tsv"
        ).gene
    )

    core = set(
        read_tsv(
            inputs / "core_matrisome_genes.tsv"
        ).gene
    )

    assert collagen.issubset(core)

    required_genes = sorted(
        set(resources.ligand)
        | set(resources.receptor)
        | collagen
        | core
    )

    all_networks = []
    all_pairs = []
    all_comp = []
    all_categories = []
    all_pathways = []

    ann_path = (
        inputs / "pathway_annotations.tsv"
    )

    annotations = (
        read_tsv(ann_path)
        if ann_path.exists()
        else None
    )

    for patient in PATIENTS:
        block = samples[
            samples.patient.eq(patient)
        ]

        stats = {}
        comp = {}

        for row in block.itertuples():
            X, genes, obs = load_sample(row)

            s, c = expression_stats(
                X, genes, obs,
                required_genes
            )

            stats[row.condition] = s
            comp[row.condition] = c

            c["patient"] = patient
            c["condition"] = row.condition

            all_comp.append(c)

            write_tsv(
                s,
                out / "expression"
                / f"{row.sample}.tsv.gz"
            )

            del X
            print("Expression complete", row.sample, flush=True)

        lineages = sorted(
            set(stats["CRC"].lineage)
            | set(stats["NAT"].lineage)
        )

        for resource_name in [
            "Known", "Predicted", "Expanded"
        ]:

            if resource_name == "Expanded":
                rr = resources
            else:
                rr = resources[
                    resources.source.eq(
                        resource_name
                    )
                ]

            t = make_communication(
                stats["CRC"],
                rr, lineages
            )

            n = make_communication(
                stats["NAT"],
                rr, lineages
            )

            pairs = pair_conditions(t, n)

            pairs["patient"] = patient
            pairs["resource"] = resource_name

            write_tsv(
                pairs,
                out / "paired_lr"
                / (
                    f"{patient}_"
                    f"{resource_name}.tsv.gz"
                )
            )

            network = summarize_network(
                pairs
            )

            network["patient"] = patient

            network["resource"] = (
                resource_name
            )

            all_networks.append(network)

            if resource_name == "Expanded":

                all_pairs.append(
                    pairs[
                        KEY + [
                            "patient",
                            "source",
                            "status",
                            "paired_effect"
                        ]
                    ].copy()
                )

                cat = summarize_categories(
                    pairs, collagen, core
                )

                cat["patient"] = patient

                all_categories.append(cat)

                if annotations is not None:
                    pw = summarize_pathways(
                        pairs, annotations
                    )

                    pw["patient"] = patient

                    all_pathways.append(pw)

            del t, n, pairs
            print("Paired resource complete", patient, resource_name, flush=True)

    network = pd.concat(
        all_networks,
        ignore_index=True
    )

    lr = pd.concat(
        all_pairs,
        ignore_index=True
    )

    write_tsv(
        network,
        out / "network_by_patient.tsv"
    )

    write_tsv(
        consensus(
            network,
            [
                "resource",
                "sender", "receiver"
            ],
            "effect_common"
        ),
        out / "network_consensus.tsv"
    )

    write_tsv(
        consensus(
            lr,
            KEY + ["source"],
            "paired_effect"
        ),
        out / "lr_consensus.tsv.gz"
    )

    write_tsv(
        pd.concat(all_comp),
        out / "cell_composition.tsv"
    )

    write_tsv(
        pd.concat(all_categories),
        out / "ligand_categories.tsv"
    )

    if all_pathways:
        write_tsv(
            pd.concat(all_pathways),
            out / "pathway_contribution.tsv"
        )
    else:
        (
            out / "PATHWAY_STATUS.json"
        ).write_text(json.dumps({
            "status": "BLOCKED",
            "reason": (
                "No verified pair-level "
                "pathway annotations"
            )
        }, indent=2))

    (
        out / "CORE_STATUS.json"
    ).write_text(json.dumps({
        "status": "OK",
        "patients": PATIENTS,
        "samples": 6,
        "resources": 4277,
        "min_cells": MIN_CELLS,
        "min_detection": MIN_DET,
        "main_score": "expression_product",
        "primary_support": "common",
        "model_training": 0
    }, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--inputs", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    run(a.inputs, a.out)

