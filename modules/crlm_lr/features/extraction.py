#!/usr/bin/env python3
"""Extract sequence features in canonical ligand and receptor order."""

import argparse
from pathlib import Path
from time import perf_counter

import torch

from crlm_lr.data.schema import CanonicalDataset, load_canonical
from crlm_lr.features.base import BaseFeatureExtractor, deduplicate_sequences
from crlm_lr.features.esm_extractors import ESM3OpenExtractor, ESMC6BExtractor, ESMC600MExtractor, _WindowedExtractor
from crlm_lr.features.saprot_extractor import SaProt13BExtractor
from crlm_lr.features.store import FeatureBundle, load_feature_bundle, save_feature_bundle
from crlm_lr.features.traditional import TraditionalSequenceExtractor


PLM_EXTRACTORS = {
    cls.name: cls for cls in (ESMC600MExtractor, ESM3OpenExtractor, ESMC6BExtractor, SaProt13BExtractor)
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extractor", choices=["traditional", *PLM_EXTRACTORS], required=True)
    parser.add_argument("--datasets", nargs="+", default=["d1_human", "d2_mouse", "d3_mouse_heart", "d4_human"])
    parser.add_argument("--processed-root", type=Path, default=Path("output/processed"))
    parser.add_argument("--out-dir", type=Path, default=Path("output/features"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--dtype", choices=["bfloat16", "float16", "float32"], default="bfloat16",
        help="Model weight dtype. The ESM SDK controls autocast inside logits().",
    )
    parser.add_argument("--residue-cap", type=int, default=256)
    parser.add_argument("--cache-dir", type=Path, default=Path("output/cache/hub"))
    parser.add_argument(
        "--skip-existing", action="store_true", help="Skip bundles verified against the canonical SHA-256",
    )
    return parser


def extract_dataset(dataset: CanonicalDataset, extractor: BaseFeatureExtractor, residue_cap: int) -> FeatureBundle:
    unique, ligand_idx, receptor_idx = deduplicate_sequences(dataset.ligand_seqs, dataset.receptor_seqs)
    features = extractor.extract_unique(unique, residue_cap=residue_cap)
    global_emb = features["global_emb"]  # [N_u, D]
    has_residue = extractor.has_residue_features
    metadata: dict[str, int | str] = {"n_unique_sequences": len(unique)}
    if isinstance(extractor, _WindowedExtractor):
        metadata.update(
            window_size=extractor.window_size, stride=extractor.stride,
            model_id=extractor.model_id, dtype=str(extractor.dtype).removeprefix("torch."),
        )
    return FeatureBundle(
        dataset_name=dataset.dataset_name, dataset_sha256=dataset.dataset_sha256,
        extractor_name=extractor.name, has_residue_features=has_residue,
        hidden_dim=global_emb.shape[1], residue_cap=residue_cap if has_residue else 0,
        ligand_global=global_emb[ligand_idx], receptor_global=global_emb[receptor_idx],
        ligand_residue=features["residue_emb"][ligand_idx] if has_residue else None,
        receptor_residue=features["residue_emb"][receptor_idx] if has_residue else None,
        ligand_mask=features["residue_mask"][ligand_idx] if has_residue else None,
        receptor_mask=features["residue_mask"][receptor_idx] if has_residue else None,
        metadata=metadata,
    )


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    extractor = None
    uses_cuda = args.extractor != "traditional" and torch.device(args.device).type == "cuda"
    for key in args.datasets:
        start = perf_counter()
        dataset = load_canonical(args.processed_root / key)
        if dataset.dataset_name != key:
            raise ValueError(f"{args.processed_root / key}: expected dataset {key}, got {dataset.dataset_name}")
        path = args.out_dir / key / f"{args.extractor}.h5"
        if args.skip_existing and path.exists():
            load_feature_bundle(
                path, expected_dataset_sha256=dataset.dataset_sha256,
                expected_n_ligands=len(dataset.ligand_ids), expected_n_receptors=len(dataset.receptor_ids),
            )
            print(f"{key}: skipped {path} (verified dataset SHA-256)")
            continue

        if extractor is None:
            if args.extractor == "traditional":
                extractor = TraditionalSequenceExtractor()
            else:
                extractor = PLM_EXTRACTORS[args.extractor](device=args.device, dtype=args.dtype, cache_dir=args.cache_dir)
        if uses_cuda:
            torch.cuda.set_device(args.device)
            torch.cuda.reset_peak_memory_stats(args.device)
        save_feature_bundle(extract_dataset(dataset, extractor, args.residue_cap), path)
        peak = torch.cuda.max_memory_allocated(args.device) if uses_cuda else 0
        print(f"{key}: {path} | elapsed {perf_counter() - start:.2f} s | peak CUDA allocated {peak / 1024**3:.2f} GiB")


if __name__ == "__main__":
    main()
