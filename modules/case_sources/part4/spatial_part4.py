from pathlib import Path
import argparse
import importlib.util
import json

import numpy as np
import pandas as pd

from prepare_part4 import read, save, sha256


def load_core(path):
    spec = importlib.util.spec_from_file_location(
        "crc_core_frozen", path
    )

    module = importlib.util.module_from_spec(
        spec
    )

    spec.loader.exec_module(module)

    return module


def run(
    core_path, config_path, sample_path,
    patient, panel_path, map_ids_path, out
):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)

    c = load_core(core_path)

    cfg = json.loads(
        Path(config_path).read_text()
    )

    assert cfg["grid_um"] == 8
    assert cfg["near_um"] == 50
    assert cfg["far_um"] == 100
    assert cfg["min_receivers"] == 20

    sample_path = Path(sample_path)

    audit = {
        str(sample_path / k):
            sha256(sample_path / k)

        for k in [
            "counts.npz", "genes.tsv",
            "obs.tsv", "provenance.json"
        ]
    }

    X, obs, genes = c.load_matrix(
        sample_path
    )

    setup = c.grid_setup(
        obs, cfg
    )

    lib = np.asarray(
        X.sum(axis=1)
    ).ravel()

    fac = np.divide(
        1e4,
        lib,
        out=np.zeros(len(lib), dtype=float),
        where=lib > 0
    )

    gene_idx = {
        g: i for i, g in enumerate(genes)
    }

    assert len(gene_idx) == len(genes)

    cell = obs.cell_type.to_numpy()
    valid = lib > 0

    panel = read(panel_path)

    maps = (
        set(read(map_ids_path).hypothesis_id)
        if map_ids_path
        else set()
    )

    # All target and background pairs must
    # have audited molecular identities.
    # This code handles exact single-gene
    # entities only. Complexes use the frozen
    # original complex rule after audit.

    required = sorted(
        (
            set(panel.ligand)
            | set(panel.receptor)
        ) & set(gene_idx)
    )

    Y = X[
        :, [gene_idx[g] for g in required]
    ].tocsc()

    del X

    idx = {
        g: i for i, g in enumerate(required)
    }

    def expression(g):
        if g not in idx:
            return None

        x = Y[:, idx[g]].toarray().ravel()

        return np.log1p(x * fac)

    near = c.disk_kernel(0, 50, 8)
    far = c.disk_kernel(50, 100, 8)

    results = []

    for (sender, ligand), block in panel.groupby(
        ["sender", "ligand"], sort=True
    ):

        sm = valid & (cell == sender)

        lv = expression(ligand)

        if lv is not None and sm.sum() >= 20:

            nn, nd = c.masked_conv(
                lv, sm, setup, near
            )

            ff, fd = c.masked_conv(
                lv, sm, setup, far
            )

            available = True

        else:
            available = False

        for r in block.itertuples():

            rv = expression(r.receptor)

            rm = valid & (
                cell == r.receiver
            )

            record = {
                "patient": patient,
                "hypothesis_id":
                    r.hypothesis_id,
                "target_id": r.target_id,
                "group": r.group,
                "ligand": ligand,
                "receptor": r.receptor,
                "sender": sender,
                "receiver": r.receiver,
                "n_receivers": 0,
                "near_score": np.nan,
                "far_score": np.nan,
                "effect": np.nan
            }

            if not available or rv is None:

                record["status"] = (
                    "GENE_UNMEASURED"
                    if lv is None or rv is None
                    else "LOW_SENDERS"
                )

                results.append(record)
                continue

            common = (
                rm & (nd > 0) & (fd > 0)
            )

            count = int(common.sum())
            coords = np.column_stack([obs.row.to_numpy()[common], obs.col.to_numpy()[common]]).astype('<i8')
            record['common_receiver_sha256'] = __import__('hashlib').sha256(coords.tobytes()).hexdigest()
            record['common_mask_rule'] = 'receiver & positive all-gene library & near sender support & far sender support; receptor-independent'

            record["n_receivers"] = count

            if count < 20:
                record["status"] = (
                    "LOW_COMMON_RECEIVERS"
                )

            else:

                sn = float(np.mean(
                    nn[common] * rv[common]
                ))

                sf = float(np.mean(
                    ff[common] * rv[common]
                ))

                record["near_score"] = sn
                record["far_score"] = sf

                if sn + sf > 0:

                    record["effect"] = (
                        (sn - sf) / (sn + sf)
                    )

                    record["status"] = "OK"

                else:
                    record["status"] = "ZERO_SIGNAL"

            results.append(record)

            if r.hypothesis_id in maps:

                table = pd.DataFrame({
                    "row": obs.row,
                    "col": obs.col,
                    "cell_type": cell,
                    "ligand_expr":
                        np.where(sm, lv, np.nan),
                    "receptor_expr":
                        np.where(rm, rv, np.nan),
                    "near_local":
                        np.where(
                            common, nn * rv,
                            np.nan
                        ),
                    "far_local":
                        np.where(
                            common, ff * rv,
                            np.nan
                        )
                })

                save(
                    table,
                    out / (
                        f"{patient}_"
                        f"{r.hypothesis_id}"
                        "_spatial_map.tsv.gz"
                    )
                )

        print(
            patient, sender, ligand,
            len(results), flush=True
        )

    save(
        pd.DataFrame(results),
        out / f"{patient}_spatial.tsv"
    )

    assert all(
        sha256(path) == h
        for path, h in audit.items()
    )

    (
        out / f"{patient}_input_audit.json"
    ).write_text(
        json.dumps(audit, indent=2)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()

    for name in [
        "core", "config", "sample",
        "patient", "panel", "out"
    ]:
        p.add_argument(
            "--" + name, required=True
        )

    p.add_argument("--map-ids")

    a = p.parse_args()

    run(
        a.core, a.config,
        a.sample, a.patient,
        a.panel, a.map_ids, a.out
    )
