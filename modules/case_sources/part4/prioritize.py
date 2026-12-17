import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from prepare_part4 import read, save


def run(inputs, evidence, replication, out):
    inputs = Path(inputs)

    targets = read(
        inputs / "frozen_targets.tsv"
    )

    direction = read(
        inputs / "frozen_disease_direction.tsv"
    )

    molecular = read(evidence)

    assert not molecular.duplicated(
        "physical_pair_id"
    ).any()

    external = read(replication)

    spatial = read(
        inputs / "original_spatial.tsv"
    )

    spatial = spatial.merge(
        targets[
            [
                "physical_pair_id",
                "sender", "receiver",
                "target_id"
            ]
        ],
        on=[
            "physical_pair_id",
            "sender", "receiver"
        ],
        how="left",
        validate="many_to_one"
    )

    assert spatial.target_id.notna().all()

    spatial["positive"] = (
        spatial.status.eq("OK")
        & spatial.effect.gt(0)
    )

    spatial["evaluable"] = (
        spatial.status.eq("OK")
        & spatial.effect.notna()
    )

    s = spatial.groupby(
        "target_id",
        as_index=False
    ).agg(
        n_spatial_positive=(
            "positive", "sum"
        ),
        n_spatial_evaluable=(
            "evaluable", "sum"
        ),
        spatial_median_effect=(
            "effect", "median"
        )
    )

    z = targets.merge(
        direction,
        on="target_id",
        validate="one_to_one"
    ).merge(
        external.drop(
            columns=["frozen_direction"],
            errors="ignore"
        ),
        on="target_id",
        how="left",
        validate="one_to_one"
    ).merge(
        s,
        on="target_id",
        validate="one_to_one"
    ).merge(
        molecular,
        on=[
            "physical_pair_id",
            "ligand", "receptor"
        ],
        how="left",
        validate="many_to_one"
    )

    molecular_ok = (
        z.review_complete.eq(True)
        & z.identity_approved.eq(True)
        & z.molecular_conflict.eq(False)
    )

    disease_ok = (
        z.frozen_direction.ne(0)
        & z.directional_replication.eq(True)
    )

    spatial_ok = (
        z.n_spatial_positive.ge(2)
    )

    context_ok = (
        molecular_ok
        & disease_ok
        & spatial_ok
    )

    z["tier"] = np.select(
        [
            context_ok
            & z.grade.isin(["A", "B"]),

            context_ok
            & z.grade.isin(["C", "D", "E"])
        ],
        [
            "Tier 1",
            "Tier 2"
        ],
        default="Tier 3"
    )

    z["identity_gate"] = molecular_ok
    z["disease_gate"] = disease_ok
    z["spatial_gate"] = spatial_ok

    z["replication_q05"] = (
        z.qvalue.le(0.05)
    )

    z["abs_external_effect"] = (
        z.median_effect.abs()
    )

    z = z.sort_values(
        [
            "tier",
            "n_same_direction",
            "n_spatial_positive",
            "abs_external_effect",
            "score",
            "target_id"
        ],
        ascending=[
            True, False, False,
            False, False, True
        ]
    )

    save(z, out)

    # Fixed figure display budget.
    # Do not truncate the formal candidate table.
    shown = z[
        z.tier.isin(["Tier 1", "Tier 2"])
    ].drop_duplicates(
        "physical_pair_id"
    ).head(3)

    save(
        shown,
        Path(out).parent
        / "priority_display.tsv"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()

    p.add_argument("--inputs", required=True)
    p.add_argument("--evidence", required=True)
    p.add_argument("--replication", required=True)
    p.add_argument("--out", required=True)

    a = p.parse_args()

    run(
        a.inputs,
        a.evidence,
        a.replication,
        a.out
    )
