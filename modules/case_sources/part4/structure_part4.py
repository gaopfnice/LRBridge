import argparse
import itertools
import json

from pathlib import Path

import numpy as np
import pandas as pd

from Bio.PDB import MMCIFParser
from Bio.PDB import ShrakeRupley
from scipy.spatial import cKDTree

from prepare_part4 import read, save


VALID_AA = set("ACDEFGHIKLMNPQRSTVWY")

SEEDS = [2027, 2028, 2029]


def prepare_af3(chains_path, out):
    chains = read(chains_path)

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)

    assert chains.identity_approved.eq(1).all()

    assert chains[
        "construct_evidence"
    ].notna().all()

    assert not chains.duplicated(
        ["job_id", "chain_id"]
    ).any()

    for job_id, q in chains.groupby("job_id"):

        assert set(q.role) <= {
            "ligand", "receptor", "cofactor"
        }

        assert {
            "ligand", "receptor"
        } <= set(q.role)

        sequences = []

        for r in q.itertuples():

            seq = str(r.sequence).strip().upper()

            assert seq
            assert set(seq) <= VALID_AA

            assert int(r.construct_end) >= int(
                r.construct_start
            )

            assert len(seq) == (
                int(r.construct_end)
                - int(r.construct_start) + 1
            ), (
                "Non-contiguous construct requires "
                "an explicit residue mapping adapter"
            )

            sequences.append({
                "protein": {
                    "id": str(r.chain_id),
                    "sequence": seq
                }
            })

        data = {
            "name": str(job_id),
            "modelSeeds": SEEDS,
            "sequences": sequences,
            "dialect": "alphafold3",
            "version": 1
        }

        (
            out / f"{job_id}.json"
        ).write_text(
            json.dumps(data, indent=2)
        )


def protein_atoms(chain):
    return [
        a
        for r in chain
        if r.id[0] == " "
        for a in r.get_atoms()
        if a.element.upper() not in ["H", "D"]
    ]


def residue_key(atom):
    residue = atom.get_parent()

    chain = residue.get_parent()

    return (
        str(chain.id),
        int(residue.id[1]),
        str(residue.id[2]).strip(),
        str(residue.resname)
    )


def interface_contacts(cif, ligand_ids, receptor_ids):
    parser = MMCIFParser(
        QUIET=True,
        auth_chains=True,
        auth_residues=True
    )

    model = parser.get_structure(
        "complex", cif
    )[0]

    assert set(ligand_ids).isdisjoint(
        receptor_ids
    )

    A = [
        a
        for chain_id in ligand_ids
        for a in protein_atoms(model[chain_id])
    ]

    B = [
        a
        for chain_id in receptor_ids
        for a in protein_atoms(model[chain_id])
    ]

    if not A or not B:
        raise ValueError(
            "Missing audited protein chains"
        )

    xa = np.asarray(
        [a.coord for a in A]
    )

    xb = np.asarray(
        [a.coord for a in B]
    )

    tree_a = cKDTree(xa)
    tree_b = cKDTree(xb)

    hits = tree_a.query_ball_tree(
        tree_b,
        r=5.0
    )

    residue_contacts = {}

    atom_rows = []

    for i, neighbors in enumerate(hits):

        for j in neighbors:

            distance = float(
                np.linalg.norm(
                    xa[i] - xb[j]
                )
            )

            l = residue_key(A[i])
            r = residue_key(B[j])

            key = l + r

            if (
                key not in residue_contacts
                or distance < residue_contacts[key]
            ):
                residue_contacts[key] = (
                    distance
                )

            # Geometric polar-atom candidates,
            # not confirmed hydrogen bonds.
            polar = (
                A[i].element.upper()
                in {"N", "O"}
                and B[j].element.upper()
                in {"N", "O"}
                and distance <= 3.5
            )

            if polar:

                atom_rows.append({
                    "ligand_chain": l[0],
                    "ligand_residue": l[1],
                    "ligand_insertion": l[2],
                    "ligand_resname": l[3],
                    "ligand_atom": A[i].name,
                    "receptor_chain": r[0],
                    "receptor_residue": r[1],
                    "receptor_insertion": r[2],
                    "receptor_resname": r[3],
                    "receptor_atom": B[j].name,
                    "distance_A": distance,
                    "interpretation":
                        "POTENTIAL_POLAR_PROXIMITY"
                })

    contacts = []

    for key, distance in (
        residue_contacts.items()
    ):

        contacts.append({
            "ligand_chain": key[0],
            "ligand_residue": key[1],
            "ligand_insertion": key[2],
            "ligand_resname": key[3],
            "receptor_chain": key[4],
            "receptor_residue": key[5],
            "receptor_insertion": key[6],
            "receptor_resname": key[7],
            "min_distance_A": distance
        })

    contact_columns = [
        "ligand_chain", "ligand_residue",
        "ligand_insertion", "ligand_resname",
        "receptor_chain", "receptor_residue",
        "receptor_insertion", "receptor_resname",
        "min_distance_A"
    ]

    atom_columns = [
        "ligand_chain", "ligand_residue",
        "ligand_insertion", "ligand_resname",
        "ligand_atom",
        "receptor_chain", "receptor_residue",
        "receptor_insertion", "receptor_resname",
        "receptor_atom", "distance_A",
        "interpretation"
    ]

    return (
        pd.DataFrame(
            contacts, columns=contact_columns
        ),
        pd.DataFrame(
            atom_rows, columns=atom_columns
        )
    )


def summarize_af3(
    summary_json, confidence_json,
    contacts, ligand_ids, receptor_ids
):
    summary = json.loads(
        Path(summary_json).read_text()
    )

    confidence = json.loads(
        Path(confidence_json).read_text()
    )

    matrix = np.asarray(
        summary["chain_pair_iptm"],
        dtype=float
    )

    chain_ids = list(dict.fromkeys(
        summary.get(
            "chain_ids",
            confidence["token_chain_ids"]
        )
    ))

    assert matrix.shape == (
        len(chain_ids), len(chain_ids)
    )

    iptm = []

    for a in ligand_ids:
        for b in receptor_ids:

            i = chain_ids.index(a)
            j = chain_ids.index(b)

            iptm.extend([
                matrix[i, j],
                matrix[j, i]
            ])

    # AF3 predicted protein residue token
    # identifiers must be checked against
    # structure chain/residue numbering.

    tokens = list(zip(
        confidence["token_chain_ids"],
        confidence["token_res_ids"]
    ))

    assert len(tokens) == len(set(tokens)), (
        "Token mapping needs explicit adaptation"
    )

    token_index = {
        key: i
        for i, key in enumerate(tokens)
    }

    pae = np.asarray(
        confidence["pae"],
        dtype=float
    )

    assert pae.shape == (
        len(tokens), len(tokens)
    )

    interface_pae = []

    for r in contacts.itertuples():

        a = (
            r.ligand_chain,
            int(r.ligand_residue)
        )

        b = (
            r.receptor_chain,
            int(r.receptor_residue)
        )

        if (
            a not in token_index
            or b not in token_index
        ):
            raise ValueError(
                "Unresolved interface token mapping"
            )

        i = token_index[a]
        j = token_index[b]

        interface_pae.extend([
            pae[i, j],
            pae[j, i]
        ])

    return {
        "iptm": summary.get("iptm"),
        "ptm": summary.get("ptm"),
        "ranking_score":
            summary.get("ranking_score"),
        "has_clash":
            summary.get("has_clash"),
        "cross_role_chain_pair_iptm_median":
            float(np.median(iptm)),
        "cross_role_chain_pair_iptm_min":
            float(np.min(iptm)),
        "interface_pae_median":
            float(np.median(interface_pae))
            if interface_pae
            else np.nan,
        "n_interface_residue_pairs":
            len(contacts)
    }


def contact_set(table):
    cols = [
        "ligand_chain",
        "ligand_residue",
        "receptor_chain",
        "receptor_residue"
    ]

    return set(
        table[cols].itertuples(
            index=False, name=None
        )
    )


def jaccard(a, b):
    return (
        len(a & b) / len(a | b)
        if a | b
        else np.nan
    )


def buried_surface(cif, ligand_ids, receptor_ids):
    # Pairwise buried solvent-accessible
    # surface area.
    #
    # Use an explicitly defined isolated
    # ligand and receptor group.
    #
    # Additional cofactors are excluded
    # from this pairwise metric and their
    # omission must be reported.

    import copy

    parser = MMCIFParser(
        QUIET=True,
        auth_chains=True,
        auth_residues=True
    )

    structure = parser.get_structure(
        "complex", cif
    )

    sr = ShrakeRupley(
        probe_radius=1.4,
        n_points=960
    )

    def area(keep):
        s = copy.deepcopy(structure)

        for model in s:
            for chain in list(model):
                if chain.id not in keep:
                    model.detach_child(
                        chain.id
                    )
                else:
                    # Protein-only SASA: omit waters, ions and hetero-residues
                    # instead of accidentally counting chain-assigned solvent.
                    for residue in list(chain):
                        if residue.id[0] != ' ':chain.detach_child(residue.id)

        sr.compute(
            s, level="S"
        )

        return float(s.sasa)

    l = area(set(ligand_ids))
    r = area(set(receptor_ids))

    complex_area = area(
        set(ligand_ids)
        | set(receptor_ids)
    )

    total_burial = l + r - complex_area

    return {
        "sasa_ligand_A2": l,
        "sasa_receptor_A2": r,
        "sasa_complex_A2": complex_area,
        "total_buried_area_A2":
            total_burial,
        "half_total_burial_A2":
            total_burial / 2
    }


def analyze_models(manifest, out):
    manifest = read(manifest)

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)

    rows = []

    for r in manifest.itertuples():

        ligand_ids = str(
            r.ligand_chains
        ).split(",")

        receptor_ids = str(
            r.receptor_chains
        ).split(",")

        contact, polar = interface_contacts(
            r.cif_path,
            ligand_ids,
            receptor_ids
        )

        prefix = f"{r.job_id}_{r.model_id}"

        save(
            contact,
            out / (
                prefix + "_contacts.tsv"
            )
        )

        save(
            polar,
            out / (
                prefix + "_polar_geometry.tsv"
            )
        )

        record = {
            "job_id": r.job_id,
            "job_group": r.job_group,
            "model_id": r.model_id,
            "source_type": r.source_type,
            "seed": r.seed,
            "cif_path": r.cif_path,
            "n_contacts_5A": len(contact),
            "n_polar_atom_pairs_3_5A":
                len(polar)
        }

        if r.source_type == "AF3":

            record.update(
                summarize_af3(
                    r.summary_json,
                    r.confidence_json,
                    contact,
                    ligand_ids,
                    receptor_ids
                )
            )

        # Interface area is calculated for
        # audited representative structures.
        # Do not recompute expensive SASA
        # for every diffusion sample.

        if int(r.representative) == 1:

            record.update(
                buried_surface(
                    r.cif_path,
                    ligand_ids,
                    receptor_ids
                )
            )

        rows.append(record)

    metrics = pd.DataFrame(rows)

    save(
        metrics,
        out / "structure_metrics.tsv"
    )

    reproducibility = []

    for job, group in manifest[
        manifest.source_type.eq("AF3")
    ].groupby("job_id"):

        sets = []

        for r in group.itertuples():

            t = read(
                out / (
                    f"{r.job_id}_{r.model_id}"
                    "_contacts.tsv"
                )
            )

            sets.append((
                r.model_id,
                r.seed,
                contact_set(t)
            ))

        for a, b in itertools.combinations(
            sets, 2
        ):

            # Compare different seeds,
            # not only different samples
            # from the same seed.

            if a[1] == b[1]:
                continue

            reproducibility.append({
                "job_id": job,
                "model_a": a[0],
                "model_b": b[0],
                "seed_a": a[1],
                "seed_b": b[1],
                "contact_jaccard":
                    jaccard(a[2], b[2])
            })

    save(
        pd.DataFrame(
            reproducibility,
            columns=[
                "job_id", "model_a", "model_b",
                "seed_a", "seed_b",
                "contact_jaccard"
            ]
        ),
        out / "interface_reproducibility.tsv"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()

    p.add_argument(
        "--mode",
        choices=["prepare", "analyze"],
        required=True
    )

    p.add_argument("--chains")
    p.add_argument("--manifest")
    p.add_argument("--out", required=True)

    a = p.parse_args()

    if a.mode == "prepare":

        prepare_af3(
            a.chains, a.out
        )

    else:

        analyze_models(
            a.manifest, a.out
        )
