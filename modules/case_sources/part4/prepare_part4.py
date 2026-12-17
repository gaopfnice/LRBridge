from pathlib import Path
import hashlib
import json
import zipfile
import argparse
import shutil

import numpy as np
import pandas as pd


def read(path):
    return pd.read_csv(path, sep="\t")


def save(df, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(
        path, sep="\t", index=False,
        na_rep="NA"
    )


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1024**2), b""):
            h.update(b)
    return h.hexdigest()


def verify_zip(path):
    with zipfile.ZipFile(path) as z:

        manifest = json.loads(
            z.read("MANIFEST.json")
        )

        if not isinstance(manifest, list):
            raise ValueError(
                "Unexpected manifest contract"
            )

        names = z.namelist()

        assert len(names) == len(set(names))

        for row in manifest:
            name = row["member"]

            assert name in names

            h = hashlib.sha256()

            size = 0

            with z.open(name) as f:
                for b in iter(
                    lambda: f.read(1024**2), b""
                ):
                    h.update(b)
                    size += len(b)

            assert size == int(row["bytes"])
            assert h.hexdigest() == row["sha256"]

        return len(manifest)


def extract_member(zpath, member, target):
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(zpath) as z:
        with z.open(member) as src:
            with open(target, "wb") as dst:
                shutil.copyfileobj(src, dst)


def run(part1, part3, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)

    audit = {
        str(part1): {
            "sha256": sha256(part1),
            "verified_members": verify_zip(part1)
        },
        str(part3): {
            "sha256": sha256(part3),
            "verified_members": verify_zip(part3)
        }
    }

    members1 = {
        "context.tsv":
            "results/source_data/"
            "frozen_context_71_pairs_120_directions.tsv",

        "known.tsv":
            "results/source_data/resource_Known.tsv",

        "predicted.tsv":
            "results/source_data/resource_Predicted.tsv",

        "expanded.tsv":
            "results/source_data/resource_Expanded.tsv",

        "original_spatial.tsv":
            "results/source_data/"
            "context_spatial_all_360_observations.tsv",

        "discovery_expression.tsv":
            "calculation_inputs/celltype_expression.tsv",

        "candidate_selection.json":
            "calculation_inputs/candidate_selection.json"
    }

    for target, member in members1.items():
        extract_member(
            part1, member, out / target
        )

    members3 = {
        "context_mapping.tsv":
            "results/context_direction_mapping.tsv",

        "original_paired.tsv":
            "results/context_paired_observations.tsv"
    }

    for target, member in members3.items():
        extract_member(
            part3, member, out / target
        )

    ctx = read(out / "context.tsv")
    mp = read(out / "context_mapping.tsv")

    assert len(ctx) == 120
    assert ctx.physical_pair_id.nunique() == 71
    assert ctx.score.ge(0.99).all()

    keys = [
        "physical_pair_id", "ligand", "receptor",
        "sender", "receiver"
    ]

    assert not ctx.duplicated(keys).any()

    k = read(out / "known.tsv")
    p = read(out / "predicted.tsv")
    e = read(out / "expanded.tsv")

    pair = ["ligand", "receptor"]

    K = set(k[pair].itertuples(
        index=False, name=None
    ))

    P = set(p[pair].itertuples(
        index=False, name=None
    ))

    E = set(e[pair].itertuples(
        index=False, name=None
    ))

    assert len(K) == 3390
    assert len(P) == 887
    assert len(E) == 4277

    assert not K & P
    assert E == K | P

    assert set(
        ctx[pair].itertuples(
            index=False, name=None
        )
    ) <= P

    mp = mp.rename(columns={
        "sender": "lineage_sender",
        "receiver": "lineage_receiver",
        "original_sender": "sender",
        "original_receiver": "receiver"
    })

    cols = keys + [
        "lineage_sender",
        "lineage_receiver"
    ]

    frozen = ctx.merge(
        mp[cols],
        on=keys,
        how="left",
        validate="one_to_one"
    )

    assert frozen[
        ["lineage_sender", "lineage_receiver"]
    ].notna().all().all()

    assert not frozen.duplicated(
        ["ligand", "receptor",
         "lineage_sender", "lineage_receiver"]
    ).any()

    frozen = frozen.sort_values(keys)

    frozen["target_id"] = [
        f"T{i:03d}"
        for i in range(1, len(frozen) + 1)
    ]

    save(
        frozen,
        out / "frozen_targets.tsv"
    )

    paired = read(out / "original_paired.tsv")

    assert len(paired) == 360

    q = frozen.merge(
        paired,
        left_on=[
            "ligand", "receptor",
            "lineage_sender", "lineage_receiver"
        ],
        right_on=[
            "ligand", "receptor",
            "sender", "receiver"
        ],
        how="left",
        validate="one_to_many",
        suffixes=("_original", "_lineage")
    )

    assert len(q) == 360

    save(q, out / "original_context_joined.tsv")

    direction = []

    for target, g in q.groupby("target_id"):
        z = g[
            g.patient.isin(["P2", "P5"])
        ]

        assert set(z.patient) == {"P2", "P5"}

        v = z.paired_effect.to_numpy(float)

        sign = (
            int(np.sign(v[0]))
            if len(v) == 2
            and np.isfinite(v).all()
            and v[0] * v[1] > 0
            else 0
        )

        direction.append({
            "target_id": target,
            "frozen_direction": sign,
            "P2_P5_evaluable":
                int(np.isfinite(v).sum()),
            "original_median_effect":
                float(np.median(v))
                if np.isfinite(v).all()
                else np.nan
        })

    save(
        pd.DataFrame(direction),
        out / "frozen_disease_direction.tsv"
    )

    spatial = read(out / "original_spatial.tsv")

    assert len(spatial) == 360

    assert set(spatial.patient) == {
        "P1CRC", "P2CRC", "P5CRC"
    }

    (out / "INPUT_AUDIT.json").write_text(
        json.dumps(audit, indent=2)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()

    p.add_argument("--part1", required=True)
    p.add_argument("--part3", required=True)
    p.add_argument("--out", required=True)

    a = p.parse_args()

    run(a.part1, a.part3, a.out)
