import argparse
import copy
import json

from pathlib import Path

import numpy as np
import pandas as pd

from scipy.spatial import cKDTree

from Bio.PDB import MMCIFParser
from Bio.PDB import ShrakeRupley

from common import ROOT, read, save, jaccard


def atoms_of(model, ids):

    return [
        a
        for chain_id in ids
        for residue in model[chain_id]
        if residue.id[0] == " "
        for a in residue.get_atoms()
        if a.element.upper()
        not in {"H", "D"}
    ]


def key(a):

    r = a.get_parent()

    return (
        str(r.get_parent().id),
        int(r.id[1]),
        str(r.id[2]).strip(),
        str(r.resname)
    )


def contacts(cif, ligand_ids, receptor_ids):

    parser = MMCIFParser(QUIET=True)

    model = parser.get_structure(
        "complex", cif
    )[0]

    A = atoms_of(model, ligand_ids)
    B = atoms_of(model, receptor_ids)

    if not A or not B:
        raise ValueError(
            "Missing audited chain atoms"
        )

    xa = np.asarray(
        [a.coord for a in A]
    )

    xb = np.asarray(
        [b.coord for b in B]
    )

    hits = cKDTree(xa).query_ball_tree(
        cKDTree(xb),
        r=5.0
    )

    res = {}

    polar = []

    clashes = 0

    for i, jj in enumerate(hits):

        for j in jj:

            d = float(
                np.linalg.norm(
                    xa[i] - xb[j]
                )
            )

            ka = key(A[i])
            kb = key(B[j])

            k = ka + kb

            if k not in res or d < res[k]:

                res[k] = d

            if d < 2.0:

                clashes += 1

            if (
                d <= 3.5
                and A[i].element.upper()
                in {"N", "O"}
                and B[j].element.upper()
                in {"N", "O"}
            ):

                polar.append({
                    "ligand_chain": ka[0],
                    "ligand_residue": ka[1],
                    "ligand_insertion": ka[2],
                    "ligand_resname": ka[3],
                    "ligand_atom": A[i].name,
                    "receptor_chain": kb[0],
                    "receptor_residue": kb[1],
                    "receptor_insertion": kb[2],
                    "receptor_resname": kb[3],
                    "receptor_atom": B[j].name,
                    "distance_A": d,
                    "interpretation":
                        "POTENTIAL_POLAR_PROXIMITY"
                })

    cols = [
        "ligand_chain",
        "ligand_residue",
        "ligand_insertion",
        "ligand_resname",
        "receptor_chain",
        "receptor_residue",
        "receptor_insertion",
        "receptor_resname",
        "min_distance_A"
    ]

    frame = pd.DataFrame(
        [list(k) + [d] for k, d in res.items()],
        columns=cols
    )

    return frame, pd.DataFrame(polar), clashes


def load_pae(path):

    z = np.load(path)

    if "pae" in z.files:

        m = z["pae"]

    elif len(z.files) == 1:

        m = z[z.files[0]]

    else:

        raise ValueError(
            "Audit actual PAE format"
        )

    assert m.ndim == 2

    assert m.shape[0] == m.shape[1]

    return m


def interface_pae(contact, mapping, pae):

    mp = mapping.copy()

    mp["insertion_code"] = (
        mp.insertion_code
        .fillna("").astype(str)
    )

    mp = mp[
        mp.mapping_status.eq("VERIFIED")
    ]

    idx = mp.set_index([
        "chain_id",
        "structure_residue",
        "insertion_code"
    ]).token_index

    assert idx.index.is_unique

    values = []

    missing = 0

    for r in contact.itertuples():

        a = (
            r.ligand_chain,
            r.ligand_residue,
            r.ligand_insertion
        )

        b = (
            r.receptor_chain,
            r.receptor_residue,
            r.receptor_insertion
        )

        if a not in idx or b not in idx:

            missing += 1
            continue

        i = int(idx.loc[a])
        j = int(idx.loc[b])

        assert 0 <= i < len(pae)
        assert 0 <= j < len(pae)

        values.extend([
            pae[i, j],
            pae[j, i]
        ])

    return {
        "interface_pae_median":
            float(np.median(values))
            if values and missing == 0
            else np.nan,
        "n_unmapped_contact_pairs":
            missing
    }


def buried_surface(cif, ligand, receptor):

    p = MMCIFParser(QUIET=True)

    s = p.get_structure(
        "complex", cif
    )

    sr = ShrakeRupley(
        probe_radius=1.4,
        n_points=960
    )

    def area(ids):

        z = copy.deepcopy(s)

        for model in z:

            for chain in list(model):

                if chain.id not in ids:

                    model.detach_child(
                        chain.id
                    )

        sr.compute(z, level="S")

        return float(z.sasa)

    a = area(set(ligand))
    b = area(set(receptor))

    ab = area(
        set(ligand) | set(receptor)
    )

    return {
        "sasa_ligand_A2": a,
        "sasa_receptor_A2": b,
        "sasa_complex_A2": ab,
        "total_buried_sasa_A2":
            a + b - ab,
        "half_total_burial_A2":
            (a + b - ab) / 2
    }


def run(manifest_path, mapping_path):

    models = read(manifest_path)
    mapping = read(mapping_path)

    out = ROOT / "results/structures"

    metrics = []

    for r in models.itertuples():

        mp = mapping[
            mapping.model_id.eq(r.model_id)
        ].copy()

        assert not mp.empty

        ligand_ids = sorted(
            mp.loc[
                mp.role.eq("ligand"),
                "chain_id"
            ].unique()
        )

        receptor_ids = sorted(
            mp.loc[
                mp.role.eq("receptor"),
                "chain_id"
            ].unique()
        )

        contact, polar, clashes = contacts(
            r.cif_path,
            ligand_ids,
            receptor_ids
        )

        save(
            contact,
            out /
            f"{r.model_id}_contacts.tsv"
        )

        save(
            polar,
            out /
            f"{r.model_id}_polar.tsv"
        )

        row = {
            "job_id": r.job_id,
            "model_id": r.model_id,
            "seed": r.seed,
            "iptm": r.iptm,
            "ptm": r.ptm,
            "complex_plddt":
                r.complex_plddt,
            "n_contact_residue_pairs":
                len(contact),
            "n_polar_proximities":
                len(polar),
            "n_close_atom_pairs_lt2A":
                clashes
        }

        row.update(
            interface_pae(
                contact, mp,
                load_pae(r.pae_path)
            )
        )

        if bool(r.representative):

            row.update(
                buried_surface(
                    r.cif_path,
                    ligand_ids,
                    receptor_ids
                )
            )

        metrics.append(row)

    save(
        pd.DataFrame(metrics),
        out / "interface_metrics.tsv"
    )


if __name__ == "__main__":

    p = argparse.ArgumentParser()

    p.add_argument(
        "--manifest", required=True
    )

    p.add_argument(
        "--mapping", required=True
    )

    a = p.parse_args()

    run(a.manifest, a.mapping)
