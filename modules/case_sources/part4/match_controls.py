from pathlib import Path
import argparse
import hashlib

import pandas as pd
import numpy as np

from prepare_part4 import read, save

DISCOVERY = ["P3CRC", "P4CRC"]

MIN_CELLS = 20
MIN_DET = 0.10

MAX_MATCH = 3
BASE_SEED = 2027


def stable_seed(*args):
    raw = "|".join(
        str(a) for a in args
    ).encode()

    return int(
        hashlib.sha256(raw).hexdigest()[:8],
        16
    )


def eligible(s):
    return (
        s.n_cells.ge(MIN_CELLS)
        & s.det.ge(MIN_DET)
        & s["mean"].gt(0)
    )


def run(inputs, out):
    inputs = Path(inputs)
    out = Path(out)

    targets = read(
        inputs / "frozen_targets.tsv"
    )

    pool = read(
        inputs / "strict_unknown_pool.tsv"
    )

    stats = read(
        inputs / "discovery_expression.tsv"
    )

    stats = stats[
        stats.patient.isin(DISCOVERY)
        & stats.condition.eq("tumor")
    ].copy()

    fields = [
        "physical_pair_id",
        "ligand", "receptor",
        "score", "receptor_class",
        "receptor_degree"
    ]

    assert set(fields) <= set(pool)

    assert not pool.duplicated(
        ["ligand", "receptor"]
    ).any()

    assert not pool.duplicated(
        "physical_pair_id"
    ).any()

    assert pool.score.between(0, 1).all()
    assert pool.receptor_degree.ge(0).all()

    lookup = pool.set_index(
        ["ligand", "receptor"]
    )

    stats_lookup = stats.set_index(
        ["patient", "cell_type", "gene"]
    )

    assert stats_lookup.index.is_unique

    candidate_ids = set(
        targets.physical_pair_id
    )

    rows = []
    audits = []

    for t in targets.itertuples():

        base = lookup.loc[
            (t.ligand, t.receptor)
        ]

        q = pool[
            pool.ligand.eq(t.ligand)
            & pool.receptor_class.eq(
                base.receptor_class
            )
            & pool.score.lt(0.99)
            & ~pool.physical_pair_id.isin(
                candidate_ids
            )
        ].copy()

        q["degree_distance"] = np.abs(
            np.log2(q.receptor_degree + 1)
            - np.log2(
                base.receptor_degree + 1
            )
        )

        q = q[
            q.degree_distance.le(1)
        ].copy()

        q["match_distance"] = (
            q.degree_distance
        )

        for patient in DISCOVERY:

            lkey = (
                patient, t.sender, t.ligand
            )

            rkey = (
                patient, t.receiver, t.receptor
            )

            if (
                lkey not in stats_lookup.index
                or rkey not in stats_lookup.index
            ):
                q = q.iloc[:0]
                break

            ligand_stats = stats_lookup.loc[
                lkey
            ]

            target_stats = stats_lookup.loc[
                rkey
            ]

            ligand_ok = bool(
                ligand_stats.n_cells >= MIN_CELLS
                and ligand_stats.det >= MIN_DET
                and ligand_stats["mean"] > 0
            )

            target_ok = bool(
                ligand_ok
                and target_stats.n_cells >= MIN_CELLS
                and target_stats.det >= MIN_DET
                and target_stats["mean"] > 0
            )

            st = stats[
                stats.patient.eq(patient)
                & stats.cell_type.eq(t.receiver)
            ][
                ["gene", "mean", "det", "n_cells"]
            ].rename(columns={
                "gene": "receptor"
            })

            q = q.merge(
                st,
                on="receptor",
                how="inner",
                validate="many_to_one"
            )

            expression_distance = np.abs(
                np.log2(
                    q["mean"] + 1e-6
                )
                - np.log2(
                    target_stats["mean"] + 1e-6
                )
            )

            detection_distance = np.abs(
                q.det - target_stats.det
            )

            control_ok = (
                ligand_ok & eligible(q)
            )

            keep = (
                control_ok.eq(target_ok)
                & expression_distance.le(1)
                & detection_distance.le(0.10)
            )

            q["match_distance"] += (
                expression_distance
                + detection_distance
            )

            q = q[keep].drop(columns=[
                "mean", "det", "n_cells"
            ])

        used = set()

        # Reserve low-score controls first.
        # G2 remains random within its
        # remaining qualified background.
        for group in ["G3", "G2"]:

            z = q[
                ~q.physical_pair_id.isin(used)
            ].copy()

            if group == "G3":
                z = z[z.score.lt(0.5)]

            z = z.sort_values(
                "physical_pair_id"
            )

            n_pool = len(z)

            rng = np.random.default_rng(
                stable_seed(
                    BASE_SEED,
                    t.target_id,
                    group
                )
            )

            if n_pool:

                idx = rng.choice(
                    len(z),
                    size=min(MAX_MATCH, n_pool),
                    replace=False
                )

                chosen = z.iloc[idx].copy()

            else:
                chosen = z

            audits.append({
                "target_id": t.target_id,
                "group": group,
                "eligible_pool_size": n_pool,
                "n_matched": len(chosen),
                "status":
                    "MATCHED"
                    if len(chosen)
                    else "NO_COMMON_SUPPORT"
            })

            for j, c in enumerate(
                chosen.itertuples(), 1
            ):
                used.add(c.physical_pair_id)

                rows.append({
                    "hypothesis_id":
                        f"{t.target_id}_{group}_{j}",
                    "target_id": t.target_id,
                    "group": group,
                    "match_order": j,
                    "physical_pair_id":
                        c.physical_pair_id,
                    "ligand": c.ligand,
                    "receptor": c.receptor,
                    "score": c.score,
                    "sender": t.sender,
                    "receiver": t.receiver,
                    "lineage_sender":
                        t.lineage_sender,
                    "lineage_receiver":
                        t.lineage_receiver,
                    "match_distance":
                        c.match_distance
                })

    controls = pd.DataFrame(
        rows,
        columns=[
            "hypothesis_id",
            "target_id", "group",
            "match_order",
            "physical_pair_id",
            "ligand", "receptor", "score",
            "sender", "receiver",
            "lineage_sender",
            "lineage_receiver",
            "match_distance"
        ]
    )

    main = targets.copy()
    main["hypothesis_id"] = main.target_id
    main["group"] = "G1"
    main["match_order"] = 0
    main["match_distance"] = 0.0

    hypotheses = pd.concat(
        [main, controls],
        ignore_index=True
    )

    assert hypotheses.hypothesis_id.is_unique

    save(controls, out / "controls.tsv")

    save(
        pd.DataFrame(audits),
        out / "matching_audit.tsv"
    )

    save(
        hypotheses,
        out / "hypotheses.tsv"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()

    p.add_argument("--inputs", required=True)
    p.add_argument("--out", required=True)

    a = p.parse_args()

    run(a.inputs, a.out)
