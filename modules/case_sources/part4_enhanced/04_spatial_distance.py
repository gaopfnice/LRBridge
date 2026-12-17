import argparse
import importlib.util
import json
import sys

from pathlib import Path

import numpy as np
import pandas as pd

from common import ROOT, read, save, effect


def load_core(path):

    path = Path(path).resolve()

    sys.path.insert(
        0, str(path.parent)
    )

    spec = importlib.util.spec_from_file_location(
        "crc_core_frozen", path
    )

    m = importlib.util.module_from_spec(
        spec
    )

    sys.modules[spec.name] = m

    spec.loader.exec_module(m)

    return m


def run(
    core_path,
    config_path,
    sample_path,
    panel_path,
    patient,
    write_maps
):

    c = load_core(core_path)

    cfg = json.loads(
        Path(config_path).read_text()
    )

    assert cfg["grid_um"] == 8

    X, obs, genes = c.load_matrix(
        Path(sample_path)
    )

    assert not obs.duplicated(
        ["row", "col"]
    ).any()

    setup = c.grid_setup(obs, cfg)

    lib = np.asarray(
        X.sum(axis=1)
    ).ravel()

    scale = np.divide(
        1e4,
        lib,
        out=np.zeros(len(lib), float),
        where=lib > 0
    )

    valid = lib > 0

    cell = obs.cell_type.to_numpy()

    panel = read(panel_path)

    gene_index = {
        str(g): i
        for i, g in enumerate(genes)
    }

    assert len(gene_index) == len(genes)

    selected = sorted(
        (
            set(panel.ligand)
            | set(panel.receptor)
        )
        & set(gene_index)
    )

    Y = X[
        :, [gene_index[g] for g in selected]
    ].tocsc()

    del X

    lookup = {
        g: i
        for i, g in enumerate(selected)
    }

    def expr(g):

        if g not in lookup:
            return None

        x = Y[
            :, lookup[g]
        ].toarray().ravel()

        return np.log1p(
            x * scale
        )

    bands = [
        (0, 25),
        (25, 50),
        (50, 75),
        (75, 100)
    ]

    kernels = [
        c.disk_kernel(a, b, 8)
        for a, b in bands
    ]

    near_kernel = c.disk_kernel(
        0, 50, 8
    )

    far_kernel = c.disk_kernel(
        50, 100, 8
    )

    rows = []
    summary = []

    out = ROOT / "results/spatial"

    for (sender, ligand), q in (
        panel.groupby(
            ["sender", "ligand"]
        )
    ):

        lv = expr(ligand)

        sm = valid & (cell == sender)

        if lv is None or sm.sum() < 20:

            for r in q.itertuples():

                summary.append({
                    "patient": patient,
                    "hypothesis_id":
                        r.hypothesis_id,
                    "target_id": r.target_id,
                    "status":
                        "GENE_UNMEASURED"
                        if lv is None
                        else "LOW_SENDERS",
                    "effect": np.nan
                })

            continue

        # Reuse one sender-ligand convolution
        # for all receptors.

        conv = [
            c.masked_conv(
                lv, sm, setup, kernel
            )
            for kernel in kernels
        ]

        near, nd = c.masked_conv(
            lv, sm, setup, near_kernel
        )

        far, fd = c.masked_conv(
            lv, sm, setup, far_kernel
        )

        for r in q.itertuples():

            rv = expr(r.receptor)

            if rv is None:

                summary.append({
                    "patient": patient,
                    "hypothesis_id":
                        r.hypothesis_id,
                    "target_id": r.target_id,
                    "status":
                        "GENE_UNMEASURED",
                    "effect": np.nan
                })

                continue

            rm = valid & (
                cell == r.receiver
            )

            common = (
                rm
                & (nd > 0)
                & (fd > 0)
            )

            all_bands = common.copy()

            for mean, count in conv:

                all_bands &= count > 0

            nc = int(common.sum())

            na = int(all_bands.sum())

            sn = (
                float(np.mean(
                    near[common] * rv[common]
                ))
                if nc >= 20 else np.nan
            )

            sf = (
                float(np.mean(
                    far[common] * rv[common]
                ))
                if nc >= 20 else np.nan
            )

            d = float(
                effect([sn], [sf])[0]
            )

            status = (
                "LOW_COMMON_RECEIVERS"
                if nc < 20 else
                "ZERO_SIGNAL"
                if not np.isfinite(d)
                else "OK"
            )

            summary.append({
                "patient": patient,
                "hypothesis_id":
                    r.hypothesis_id,
                "target_id": r.target_id,
                "ligand": ligand,
                "receptor": r.receptor,
                "sender": sender,
                "receiver": r.receiver,
                "n_common": nc,
                "n_all_bands": na,
                "near_score": sn,
                "far_score": sf,
                "effect": d,
                "status": status
            })

            for (left, right), (m, n) in zip(
                bands, conv
            ):

                # Common four-band support
                # is the primary distance profile.

                x = (
                    m[all_bands] * rv[all_bands]
                )

                rows.append({
                    "patient": patient,
                    "hypothesis_id":
                        r.hypothesis_id,
                    "target_id": r.target_id,
                    "left_um": left,
                    "right_um": right,
                    "mid_um":
                        (left + right) / 2,
                    "n_common": na,
                    "mean_score":
                        float(np.mean(x))
                        if na >= 20
                        else np.nan,
                    "median_score":
                        float(np.median(x))
                        if na >= 20
                        else np.nan,
                    "status":
                        "OK" if na >= 20
                        else "LOW_COMMON_SUPPORT"
                })

            if write_maps:

                # Retain one full tissue coordinate
                # table and compressed numeric maps.

                prefix = (
                    f"{patient}_"
                    f"{r.hypothesis_id}"
                )

                np.savez_compressed(
                    out / f"{prefix}_map.npz",
                    ligand=np.where(
                        sm, lv, np.nan
                    ).astype(np.float32),
                    receptor=np.where(
                        rm, rv, np.nan
                    ).astype(np.float32),
                    near=np.where(
                        common,
                        near * rv,
                        np.nan
                    ).astype(np.float32),
                    far=np.where(
                        common,
                        far * rv,
                        np.nan
                    ).astype(np.float32),
                    common=common
                )

    save(
        obs[["row", "col", "cell_type"]],
        out / f"{patient}_grid.tsv.gz"
    )

    save(
        pd.DataFrame(summary),
        out / f"{patient}_spatial_summary.tsv"
    )

    save(
        pd.DataFrame(rows),
        out / f"{patient}_distance_profiles.tsv"
    )


if __name__ == "__main__":

    p = argparse.ArgumentParser()

    for name in [
        "core", "config", "sample",
        "panel", "patient"
    ]:
        p.add_argument(
            "--" + name,
            required=True
        )

    p.add_argument(
        "--write-maps",
        action="store_true"
    )

    a = p.parse_args()

    run(
        a.core, a.config, a.sample,
        a.panel, a.patient, a.write_maps
    )
