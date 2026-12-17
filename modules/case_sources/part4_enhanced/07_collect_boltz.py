import argparse
import json
import re

from pathlib import Path

import pandas as pd

from common import ROOT, save, sha256


def run(run_root):

    run_root = Path(run_root)

    rows = []

    for status in run_root.rglob(
        "RUN_STATUS.tsv"
    ):

        jobs = pd.read_csv(
            status, sep="\t"
        )

        for job in jobs.itertuples():

            directory = Path(
                job.run_directory
            )

            for conf in directory.rglob(
                "confidence_*_model_*.json"
            ):

                name = conf.name

                match = re.fullmatch(
                    r"confidence_(.+)_model_(\d+)\.json",
                    name
                )

                if not match:
                    continue

                base, index = match.groups()

                cif = conf.parent / (
                    f"{base}_model_{index}.cif"
                )

                pae = conf.parent / (
                    f"pae_{base}_model_{index}.npz"
                )

                assert cif.is_file()

                assert pae.is_file()

                d = json.loads(
                    conf.read_text()
                )

                required = [
                    "confidence_score",
                    "iptm",
                    "ptm",
                    "complex_plddt",
                    "pair_chains_iptm"
                ]

                assert set(required) <= set(d)

                rows.append({
                    "job_id": job.job_id,
                    "stage": job.stage,
                    "seed": int(job.seed),
                    "sample_index": int(index),
                    "method": "Boltz-2",
                    "model_id":
                        f"{job.job_id}_"
                        f"{job.seed}_{index}",
                    "cif_path": str(cif),
                    "confidence_json": str(conf),
                    "pae_path": str(pae),
                    "confidence_score":
                        d["confidence_score"],
                    "iptm": d["iptm"],
                    "ptm": d["ptm"],
                    "complex_plddt":
                        d["complex_plddt"],
                    "pair_chains_iptm":
                        json.dumps(
                            d["pair_chains_iptm"]
                        ),
                    "cif_sha256":
                        sha256(cif)
                })

    z = pd.DataFrame(rows)

    if z.empty:
        raise RuntimeError(
            "No real candidate models found"
        )

    assert not z.duplicated([
        "job_id",
        "seed",
        "sample_index"
    ]).any()

    z = z.sort_values([
        "job_id",
        "confidence_score",
        "seed",
        "sample_index"
    ], ascending=[
        True, False, True, True
    ])

    z["representative"] = (
        ~z.job_id.duplicated()
    )

    save(
        z,
        ROOT /
        "results/structures/"
        "boltz_model_manifest.tsv"
    )


if __name__ == "__main__":

    p = argparse.ArgumentParser()

    p.add_argument(
        "--root", required=True
    )

    a = p.parse_args()

    run(a.root)
