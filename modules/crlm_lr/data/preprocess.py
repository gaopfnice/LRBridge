"""Read interaction matrices, align protein annotations and audit sequences."""

import csv
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from crlm_lr.data.schema import CanonicalDataset, canonical_sha256


STANDARD_AA = set("ACDEFGHIKLMNPQRSTVWY")
ALLOWED_EXTENDED_AA = STANDARD_AA | {"U", "X"}


def read_fasta(path: Path) -> list[tuple[str, str]]:
    """Return each FASTA identifier (the first header token) and its sequence."""
    records: list[tuple[str, str]] = []
    identifier = None
    fragments: list[str] = []

    def finish_record(protein_id: str) -> None:
        if not fragments:
            raise ValueError(f"{path}: empty sequence for {protein_id!r}")
        records.append((protein_id, "".join(fragments)))

    with path.open(encoding="utf-8-sig") as stream:
        for line_no, line in enumerate(stream, start=1):
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if identifier is not None:
                    finish_record(identifier)
                fields = line[1:].split(maxsplit=1)
                if not fields:
                    raise ValueError(f"{path}:{line_no}: empty FASTA header")
                identifier = fields[0]
                fragments = []
            elif identifier is None:
                raise ValueError(f"{path}:{line_no}: sequence before first FASTA header")
            else:
                fragments.append("".join(line.split()).upper())
    if identifier is None:
        raise ValueError(f"{path}: no FASTA records")
    finish_record(identifier)
    return records


def _read_matrix(path: Path) -> tuple[list[str], list[str], np.ndarray]:
    ligands: list[str] = []
    seen: set[str] = set()
    positives: list[tuple[int, int]] = []
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        header = next(reader, [])
        receptors = [cell.strip() for cell in header[1:]]
        if not receptors or not all(receptors):
            raise ValueError(f"{path}: missing receptor ID in matrix header")
        if len(set(receptors)) != len(receptors):
            raise ValueError(f"{path}: duplicate receptor ID in matrix header")
        for line_no, row in enumerate(reader, start=2):
            if len(row) != len(header):
                raise ValueError(f"{path}:{line_no}: expected {len(header)} cells, got {len(row)}")
            protein_id = row[0].strip()
            if not protein_id or protein_id in seen:
                raise ValueError(f"{path}:{line_no}: empty or duplicate ligand ID {protein_id!r}")
            ligand_idx = len(ligands)
            ligands.append(protein_id)
            seen.add(protein_id)
            for receptor_idx, value in enumerate(row[1:]):
                if value == "1":
                    positives.append((ligand_idx, receptor_idx))
                elif value != "0":
                    raise ValueError(
                        f"{path}:{line_no}: invalid matrix cell {value!r} for "
                        f"({protein_id}, {receptors[receptor_idx]}), expected 0 or 1"
                    )
    if not ligands:
        raise ValueError(f"{path}: no ligand rows")
    # Traversing each cell once in matrix order yields sorted, unique pairs.
    pairs = np.asarray(positives, dtype=np.int64).reshape(-1, 2)  # [N_pos, 2]
    return ligands, receptors, pairs


def _aligned_sequences(path: Path, ids: list[str], mode: str) -> list[str]:
    records = read_fasta(path)
    for protein_id, seq in records:
        if len(seq) < 10:
            raise ValueError(f"{path}: sequence {protein_id!r} has length {len(seq)}, minimum is 10")
        illegal = set(seq) - ALLOWED_EXTENDED_AA
        if illegal:
            raise ValueError(f"{path}: illegal amino acids {sorted(illegal)} in {protein_id!r}")

    if mode == "positional_match":
        if len(records) != len(ids):
            raise ValueError(f"{path}: expected {len(ids)} FASTA records, got {len(records)}")
        return [seq for _, seq in records]
    if mode != "id_match":
        raise ValueError(f"{path}: unknown alignment_mode {mode!r}")

    by_id = {}
    for protein_id, seq in records:
        if protein_id in by_id:
            raise ValueError(f"{path}: duplicate FASTA ID {protein_id!r}")
        by_id[protein_id] = seq
    try:
        return [by_id[protein_id] for protein_id in ids]
    except KeyError as exc:
        raise ValueError(f"{path}: missing FASTA ID {exc}") from exc


def _read_genes(
    raw_root: Path, project_root: Path, config: dict[str, Any], role: str, ids: list[str],
) -> list[str]:
    if "gene_map_tsv" in config:
        path = project_root / config["gene_map_tsv"]
        by_id = {}
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.reader(stream, delimiter="\t")
            if next(reader, []) != ["uniprot_id", "gene_symbol"]:
                raise ValueError(f"{path}: expected header ['uniprot_id', 'gene_symbol']")
            for line_no, row in enumerate(reader, start=2):
                fields = [cell.strip() for cell in row]
                if len(fields) != 2 or not all(fields):
                    raise ValueError(f"{path}:{line_no}: expected two non-empty gene mapping columns")
                accession, gene = fields
                if accession in by_id:
                    raise ValueError(f"{path}:{line_no}: duplicate uniprot_id {accession!r}")
                by_id[accession] = gene
        genes = []
        for protein_id in ids:
            accession = protein_id if protein_id in by_id else protein_id.split("-", 1)[0]
            if accession not in by_id:
                raise ValueError(f"{path}: missing gene mapping for {role} ID {protein_id!r}")
            genes.append(by_id[accession])
        return genes
    if f"{role}_meta_csv" in config:
        path = raw_root / config[f"{role}_meta_csv"]
        gene_column = 1 if role == "ligand" else 0
        by_id = {}
        with path.open(encoding="utf-8-sig", newline="") as stream:
            for line_no, row in enumerate(csv.reader(stream), start=1):
                if len(row) != 3:
                    raise ValueError(f"{path}:{line_no}: expected 3 metadata columns, got {len(row)}")
                protein_id = row[2].strip()
                if protein_id in by_id:
                    raise ValueError(f"{path}:{line_no}: duplicate metadata ID {protein_id!r}")
                by_id[protein_id] = row[gene_column].strip()
        try:
            return [by_id[protein_id] for protein_id in ids]
        except KeyError as exc:
            raise ValueError(f"{path}: missing metadata for {role} ID {exc}") from exc
    if f"{role}_gene_list" in config:
        path = raw_root / config[f"{role}_gene_list"]
        with path.open(encoding="utf-8-sig") as stream:
            genes = [line.strip() for line in stream]
        if len(genes) != len(ids):
            raise ValueError(f"{path}: expected {len(ids)} gene symbols, got {len(genes)}")
        return genes
    return [""] * len(ids)


def _cross_check_genes(path: Path, ligand_genes: dict[str, str], receptor_genes: dict[str, str]) -> None:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        for line_no, row in enumerate(reader, start=2):
            for role in ("ligand", "receptor"):
                protein_id = row[f"{role}_gene_id"].strip()
                symbol = row[f"{role}_symbol"].strip()
                for genes in (ligand_genes, receptor_genes):
                    if protein_id in genes and genes[protein_id] != symbol:
                        raise ValueError(
                            f"{path}:{line_no}: gene symbol mismatch for {protein_id!r}, "
                            f"matrix gene list has {genes[protein_id]!r}, pair table has {symbol!r}"
                        )


def _length_summary(seqs: list[str]) -> dict[str, int | float]:
    lengths = [len(seq) for seq in seqs]
    return {
        "min": min(lengths),
        "median": float(np.median(lengths)),
        "mean": sum(lengths) / len(lengths),
        "max": max(lengths),
    }


def preprocess_dataset(dataset_key: str, config_path: Path, project_root: Path) -> CanonicalDataset:
    with (project_root / config_path).open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    spec = config["datasets"][dataset_key]
    raw_root = project_root / config["raw_root"]
    ligand_ids, receptor_ids, pairs = _read_matrix(raw_root / spec["matrix_path"])
    shape = (len(ligand_ids), len(receptor_ids))
    if shape != tuple(spec["expected_shape"]):
        raise ValueError(f"{dataset_key}: expected_shape {spec['expected_shape']}, got {shape}")
    if len(pairs) != spec["expected_positives"]:
        raise ValueError(f"{dataset_key}: expected_positives {spec['expected_positives']}, got {len(pairs)}")

    mode = spec["alignment_mode"]
    ligand_seqs = _aligned_sequences(raw_root / spec["ligand_fasta"], ligand_ids, mode)
    receptor_seqs = _aligned_sequences(raw_root / spec["receptor_fasta"], receptor_ids, mode)
    ligand_genes = _read_genes(raw_root, project_root, spec, "ligand", ligand_ids)
    receptor_genes = _read_genes(raw_root, project_root, spec, "receptor", receptor_ids)
    if "cross_check_pairs_csv" in spec:
        _cross_check_genes(
            raw_root / spec["cross_check_pairs_csv"],
            dict(zip(ligand_ids, ligand_genes, strict=True)),
            dict(zip(receptor_ids, receptor_genes, strict=True)),
        )

    non_standard = []
    extended = sorted(ALLOWED_EXTENDED_AA - STANDARD_AA)
    for role, ids, seqs, genes in (
        ("ligand", ligand_ids, ligand_seqs, ligand_genes),
        ("receptor", receptor_ids, receptor_seqs, receptor_genes),
    ):
        for idx, (protein_id, seq, gene) in enumerate(zip(ids, seqs, genes, strict=True)):
            chars = [char for char in extended if char in seq]
            if chars:
                non_standard.append(
                    {"role": role, "idx": idx, "protein_id": protein_id, "gene": gene, "chars": chars}
                )
    audit: dict[str, Any] = {
        "n_ligands": shape[0],
        "n_receptors": shape[1],
        "n_positives": len(pairs),
        "n_unlabeled": shape[0] * shape[1] - len(pairs),
        "non_standard_aa_records": non_standard,
        "shared_lr_sequences": len(set(ligand_seqs).intersection(receptor_seqs)),
        "seq_len_summary": {
            "ligand": _length_summary(ligand_seqs),
            "receptor": _length_summary(receptor_seqs),
        },
    }
    return CanonicalDataset(
        dataset_name=dataset_key,
        display_name=spec["display_name"],
        species=spec["species"],
        ligand_ids=ligand_ids,
        receptor_ids=receptor_ids,
        ligand_seqs=ligand_seqs,
        receptor_seqs=receptor_seqs,
        ligand_genes=ligand_genes,
        receptor_genes=receptor_genes,
        positive_pairs=pairs,
        dataset_sha256=canonical_sha256(ligand_ids, receptor_ids, ligand_seqs, receptor_seqs, pairs),
        audit_report=audit,
    )
