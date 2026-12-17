import argparse
import itertools

import numpy as np
import pandas as pd

from common import ROOT, read, save, jaccard


def mapped_contacts(contact, mapping):

    idx = mapping[
        mapping.mapping_status.eq(
            "VERIFIED"
        )
    ].copy()

    idx["insertion_code"] = (
        idx.insertion_code
        .fillna("").astype(str)
    )

    idx = idx.set_index([
        "chain_id",
        "structure_residue",
        "insertion_code"
    ])

    assert idx.index.is_unique

    result = set()

    for r in contact.itertuples():

        a = (
            r.ligand_chain,
            r.ligand_residue,
            str(r.ligand_insertion)
            if pd.notna(
                r.ligand_insertion
            ) else ""
        )

        b = (
            r.receptor_chain,
            r.receptor_residue,
            str(r.receptor_insertion)
            if pd.notna(
                r.receptor_insertion
            ) else ""
        )

        if a not in idx.index:
            raise ValueError(
                "Missing residue mapping"
            )

        if b not in idx.index:
            raise ValueError(
                "Missing residue mapping"
            )

        x = idx.loc[a]
        y = idx.loc[b]

        result.add((
            x.accession,
            int(x.uniprot_residue),
            y.accession,
            int(y.uniprot_residue)
        ))

    return result


def run(models_path, mapping_path):

    models = read(models_path)

    mapping = read(mapping_path)

    root = ROOT / "results/structures"

    rows = []

    for job, q in models.groupby("job_id"):

        structures = []

        for r in q.itertuples():

            contact = read(
                root /
                f"{r.model_id}_contacts.tsv"
            )

            mp = mapping[
                mapping.model_id.eq(
                    r.model_id
                )
            ]

            structures.append((
                r.model_id,
                r.seed,
                mapped_contacts(
                    contact, mp
                )
            ))

        for a, b in itertools.combinations(
            structures, 2
        ):

            if a[1] == b[1]:
                continue

            rows.append({
                "job_id": job,
                "model_a": a[0],
                "model_b": b[0],
                "seed_a": a[1],
                "seed_b": b[1],
                "contact_jaccard":
                    jaccard(a[2], b[2]),
                "n_contacts_a": len(a[2]),
                "n_contacts_b": len(b[2])
            })

    save(
        pd.DataFrame(rows),
        root /
        "interface_reproducibility.tsv"
    )


if __name__ == "__main__":

    p = argparse.ArgumentParser()

    p.add_argument("--models", required=True)
    p.add_argument("--mapping", required=True)

    a = p.parse_args()

    run(a.models, a.mapping)
