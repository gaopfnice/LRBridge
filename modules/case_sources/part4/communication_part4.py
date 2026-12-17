from pathlib import Path
import argparse

import numpy as np
import pandas as pd

from scipy.stats import binomtest

from prepare_part4 import read, save

MIN_CELLS = 20
MIN_DET = 0.10


def effect(t, n):
    if (
        not np.isfinite(t)
        or not np.isfinite(n)
        or t + n <= 0
    ):
        return np.nan

    return (t - n) / (t + n)


def bh(p):
    p = np.asarray(p, dtype=float)

    out = np.full(
        p.shape, np.nan
    )

    idx = np.where(
        np.isfinite(p)
    )[0]

    if not len(idx):
        return out

    order = idx[
        np.argsort(p[idx])
    ]

    v = (
        p[order] * len(order)
        / np.arange(1, len(order) + 1)
    )

    out[order] = np.minimum(
        1.0,
        np.minimum.accumulate(
            v[::-1]
        )[::-1]
    )

    return out


def score_one(stats, row):
    lk = (
        row.lineage_sender,
        row.ligand
    )

    rk = (
        row.lineage_receiver,
        row.receptor
    )

    if (
        lk not in stats.index
        or rk not in stats.index
    ):
        return (
            "UNMEASURED_OR_MISSING_LINEAGE",
            np.nan
        )

    l = stats.loc[lk]
    r = stats.loc[rk]

    if (
        l.n_cells < MIN_CELLS
        or r.n_cells < MIN_CELLS
    ):
        return (
            "INSUFFICIENT_CELLS",
            np.nan
        )

    if (
        l.det < MIN_DET
        or r.det < MIN_DET
    ):
        return (
            "EXPRESSION_INELIGIBLE",
            np.nan
        )

    return (
        "ELIGIBLE",
        float(l["mean"] * r["mean"])
    )


def score_all(stats, hypotheses, cohort):
    rows = []

    assert not stats.duplicated([
        "patient", "condition",
        "lineage", "gene"
    ]).any()

    for (patient, condition), z in (
        stats.groupby(["patient", "condition"])
    ):

        z = z.set_index([
            "lineage", "gene"
        ])

        for row in hypotheses.itertuples():

            status, score = score_one(
                z, row
            )

            rows.append({
                "cohort": cohort,
                "patient": patient,
                "condition": condition,
                "hypothesis_id":
                    row.hypothesis_id,
                "target_id": row.target_id,
                "group": row.group,
                "physical_pair_id":
                    row.physical_pair_id,
                "ligand": row.ligand,
                "receptor": row.receptor,
                "status": status,
                "score": score
            })

    return pd.DataFrame(rows)


def paired(scores):
    keys = [
        "cohort", "patient",
        "hypothesis_id", "target_id",
        "group", "physical_pair_id",
        "ligand", "receptor"
    ]

    t = scores[
        scores.condition.eq("CRC")
    ].drop(columns="condition")

    n = scores[
        scores.condition.eq("NAT")
    ].drop(columns="condition")

    p = t.merge(
        n,
        on=keys,
        how="inner",
        suffixes=("_CRC", "_NAT"),
        validate="one_to_one"
    )

    tc = p.status_CRC.eq("ELIGIBLE")
    nc = p.status_NAT.eq("ELIGIBLE")

    blocked = (
        p.status_CRC.isin([
            "UNMEASURED_OR_MISSING_LINEAGE",
            "INSUFFICIENT_CELLS"
        ])
        | p.status_NAT.isin([
            "UNMEASURED_OR_MISSING_LINEAGE",
            "INSUFFICIENT_CELLS"
        ])
    )

    p["paired_status"] = np.select(
        [
            blocked,
            tc & nc,
            tc & ~nc,
            ~tc & nc
        ],
        [
            "NOT_EVALUABLE",
            "COMMON",
            "CRC_ONLY_ELIGIBLE",
            "NAT_ONLY_ELIGIBLE"
        ],
        default="NEITHER_ELIGIBLE"
    )

    p["paired_effect"] = [
        effect(t, n)
        if status == "COMMON"
        else np.nan

        for t, n, status in zip(
            p.score_CRC,
            p.score_NAT,
            p.paired_status
        )
    ]

    return p


def replicate_independent(p, directions):
    q = p[
        p.group.eq("G1")
    ].merge(
        directions,
        on="target_id",
        how="left",
        validate="many_to_one"
    )

    rows = []

    for target, g in q.groupby("target_id"):

        direction = int(
            g.frozen_direction.iloc[0]
        )

        d = g.paired_effect.dropna()

        n = len(d)

        same = (
            int((direction * d > 0).sum())
            if direction else 0
        )

        opposite = (
            int((direction * d < 0).sum())
            if direction else 0
        )

        nonzero = same + opposite

        median = (
            float(d.median())
            if n else np.nan
        )

        pvalue = (
            binomtest(
                same,
                nonzero,
                p=0.5,
                alternative="greater"
            ).pvalue
            if direction != 0
            and n >= 6
            and nonzero >= 6
            else np.nan
        )

        supported = (
            direction != 0
            and n >= 6
            and same / n >= 0.70
            and direction * median > 0
        )

        rows.append({
            "target_id": target,
            "frozen_direction": direction,
            "n_paired_evaluable": n,
            "n_same_direction": same,
            "n_opposite_direction": opposite,
            "n_zero":
                int((d == 0).sum()),
            "same_fraction":
                same / n
                if n and direction
                else np.nan,
            "median_effect": median,
            "pvalue": pvalue,
            "directional_replication":
                supported
        })

    out = pd.DataFrame(rows)

    # Correct across the full tested family.
    out["qvalue"] = bh(out.pvalue)

    return out


def compare_controls(p, directions):
    """
    First aggregate matched controls
    within each target and patient.

    Avoid treating three matched controls
    as three independent patients.
    """

    p = p.merge(
        directions[
            ["target_id", "frozen_direction"]
        ],
        on="target_id",
        how="left",
        validate="many_to_one"
    )

    rows = []

    for (patient, target), q in p.groupby(
        ["patient", "target_id"]
    ):

        main = q[q.group.eq("G1")]

        assert len(main) == 1

        d = main.paired_effect.iloc[0]

        s = main.frozen_direction.iloc[0]

        for group in ["G2", "G3"]:

            g = q[
                q.group.eq(group)
                & q.paired_effect.notna()
            ]

            if (
                not np.isfinite(d)
                or g.empty
            ):
                rows.append({
                    "patient": patient,
                    "target_id": target,
                    "group": group,
                    "status": "NO_COMMON_SUPPORT",
                    "n_controls": len(g)
                })

                continue

            c = g.paired_effect.to_numpy(
                dtype=float
            )

            rows.append({
                "patient": patient,
                "target_id": target,
                "group": group,
                "status": "OK",
                "n_controls": len(c),
                "candidate_effect": d,
                "control_median":
                    np.median(c),
                "raw_effect_difference":
                    d - np.median(c),
                "absolute_effect_difference":
                    abs(d) - np.median(np.abs(c)),
                "directional_difference":
                    s * d - np.median(s * c)
                    if s != 0
                    else np.nan
            })

    return pd.DataFrame(rows)


def run(inputs, stats, cohort, out):
    inputs = Path(inputs)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)

    hypotheses = read(
        inputs / "hypotheses.tsv"
    )

    directions = read(
        inputs / "frozen_disease_direction.tsv"
    )

    scores = score_all(
        read(stats),
        hypotheses,
        cohort
    )

    p = paired(scores)

    save(
        scores,
        out / f"{cohort}_scores.tsv.gz"
    )

    save(
        p,
        out / f"{cohort}_paired.tsv.gz"
    )

    if cohort == "external":

        r = replicate_independent(
            p, directions
        )

        save(
            r,
            out / "external_replication.tsv"
        )

        test_pool = p

    elif cohort == "original":

        test_pool = p[
            p.patient.isin(["P2", "P5"])
        ]

    else:
        raise ValueError("Unknown cohort")

    comparison = compare_controls(
        test_pool, directions
    )

    save(
        comparison,
        out / f"{cohort}_matched.tsv"
    )

    valid = comparison[
        comparison.status.eq("OK")
    ].copy()

    if len(valid):
        summary = valid.groupby(
            ["patient", "group"],
            as_index=False
        ).agg(
            n_targets=("target_id", "nunique"),
            raw_median=(
                "raw_effect_difference", "median"
            ),
            absolute_median=(
                "absolute_effect_difference",
                "median"
            ),
            directional_median=(
                "directional_difference", "median"
            )
        )

        save(
            summary,
            out / f"{cohort}_matched_summary.tsv"
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()

    p.add_argument("--inputs", required=True)
    p.add_argument("--stats", required=True)

    p.add_argument(
        "--cohort",
        choices=["original", "external"],
        required=True
    )

    p.add_argument("--out", required=True)

    a = p.parse_args()

    run(
        a.inputs,
        a.stats,
        a.cohort,
        a.out
    )
