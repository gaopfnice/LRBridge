import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import gzip

from prepare_part4 import read, save


def chunks(path, size=64, wanted=None):
    # Same gene-by-cell text contract, parsed in bounded row blocks. NumPy's
    # C parser avoids constructing 63,689 pandas column parsers per block.
    # No data approximation, subsampling or change to normalization.
    opener = gzip.open if str(path).endswith('.gz') else open
    with opener(path, 'rt') as stream:
        header = stream.readline().rstrip('\r\n').split('\t')
        assert header[0] == 'Index'
        cols = header[1:];rows=[];genes=[]
        for line in stream:
            gene, raw = line.rstrip('\r\n').split('\t',1)
            if wanted is not None and gene not in wanted:continue
            values=np.fromstring(raw,sep='\t',dtype=np.float64)
            assert len(values)==len(cols),(gene,len(values),len(cols))
            rows.append(values);genes.append(gene)
            if len(rows)==size:
                yield pd.DataFrame(np.vstack(rows),index=genes,columns=cols)
                rows=[];genes=[]
        if rows:yield pd.DataFrame(np.vstack(rows),index=genes,columns=cols)


def verify_integer_counts(x):
    if (
        not np.isfinite(x).all()
        or (x < 0).any()
        or not np.equal(
            x, np.floor(x)
        ).all()
    ):
        raise ValueError(
            "Input is not raw integer UMI counts"
        )


def run(matrix, metadata, genes, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    metadata = read(metadata)

    assert metadata.cell_id.is_unique

    assert metadata.condition.isin(
        ["CRC", "NAT"]
    ).all()

    assert metadata.include.isin(
        [0, 1]
    ).all()

    wanted = set(
        read(genes).gene.astype(str)
    )

    lib = None
    cols = None

    measured = set()

    n_genes = 0
    for block in chunks(matrix):

        if cols is None:
            cols = pd.Index(
                block.columns.astype(str)
            )

            assert cols.is_unique

            assert set(cols) == set(
                metadata.cell_id.astype(str)
            )

            lib = np.zeros(
                len(cols), dtype=np.float64
            )

        assert list(block.columns) == list(cols)

        x = block.to_numpy(
            dtype=np.float64
        )

        verify_integer_counts(x)

        lib += x.sum(axis=0)
        n_genes += len(block)
        if n_genes % 1024 == 0:
            print('FULL_LIBRARY_GENES', n_genes, flush=True)

        for gene in block.index.astype(str):

            if gene in measured:
                raise ValueError(
                    f"Duplicate gene identity: {gene}"
                )

            measured.add(gene)

    metadata = metadata.set_index(
        "cell_id"
    ).loc[cols].reset_index()
    save(pd.DataFrame({'cell_id': cols, 'library_size': lib}), out / 'external_library_sizes_all_genes.tsv.gz')
    (out / 'library_protocol.json').write_text(__import__('json').dumps({'measured_genes': len(measured), 'cells': len(cols), 'all_genes_used': True, 'normalization': 'mean log1p(raw UMI * 10000 / all-gene library size)'}, indent=2))

    keep = (
        metadata.include.eq(1).to_numpy()
        & (lib > 0)
        & metadata.lineage.notna().to_numpy()
    )

    group_cols = [
        "patient", "condition", "lineage"
    ]

    groups = metadata.loc[
        keep, group_cols
    ].drop_duplicates().sort_values(
        group_cols
    ).reset_index(drop=True)

    groups["group_id"] = np.arange(
        len(groups)
    )

    metadata["cell_index"] = np.arange(
        len(metadata)
    )

    mapping = metadata.merge(
        groups,
        on=group_cols,
        how="left",
        validate="many_to_one"
    ).sort_values("cell_index")

    ids = mapping.loc[
        keep, "group_id"
    ].to_numpy(int)

    n = np.bincount(
        ids,
        minlength=len(groups)
    )

    scale = np.divide(
        1e4,
        lib,
        out=np.zeros_like(lib),
        where=lib > 0
    )

    rows = []

    for block in chunks(matrix, wanted=wanted):

        mask = block.index.astype(str).isin(
            wanted
        )

        if not mask.any():
            continue

        q = block.loc[mask]

        for gene, raw in q.iterrows():

            x = raw.to_numpy(dtype=float)

            verify_integer_counts(x)

            z = np.log1p(x * scale)

            total = np.bincount(
                ids,
                weights=z[keep],
                minlength=len(groups)
            )

            detected = np.bincount(
                ids,
                weights=(
                    x[keep] > 0
                ).astype(float),
                minlength=len(groups)
            )

            frame = groups.copy()

            frame["gene"] = str(gene)
            frame["n_cells"] = n
            frame["mean"] = total / n
            frame["det"] = detected / n

            rows.append(
                frame.drop(columns="group_id")
            )

    if not rows:
        raise ValueError(
            "No target genes measured"
        )

    result = pd.concat(
        rows, ignore_index=True
    )

    assert not result.duplicated(
        group_cols + ["gene"]
    ).any()

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)

    save(
        result,
        out / "external_expression.tsv.gz"
    )

    save(
        groups.assign(n_cells=n),
        out / "external_cell_composition.tsv"
    )

    save(
        pd.DataFrame({
            "gene": sorted(wanted),
            "measured": [
                g in measured
                for g in sorted(wanted)
            ]
        }),
        out / "external_gene_coverage.tsv"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()

    p.add_argument("--matrix", required=True)
    p.add_argument("--metadata", required=True)
    p.add_argument("--genes", required=True)
    p.add_argument("--out", required=True)

    a = p.parse_args()

    run(
        a.matrix, a.metadata,
        a.genes, a.out
    )
