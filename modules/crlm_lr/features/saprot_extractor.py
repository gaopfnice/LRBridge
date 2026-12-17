"""SaProt residue embeddings from amino acids and optional aligned 3Di tracks."""

from pathlib import Path

import numpy as np

from crlm_lr.features.base import encode_with_sliding_window, normalize_sequence_for_alphabet
from crlm_lr.features.esm_extractors import _HuggingFaceExtractor


def format_saprot_sequence(seq: str, struct_3di: str | None = None) -> str:
    seq = normalize_sequence_for_alphabet(seq, map_u_to_c=True, allow_x=True)
    # SaProt's published 446-token vocabulary encodes unknown amino acids with '#' (e.g. '##', '#p'..'#c').
    saprot_aa = seq.replace("X", "#")
    if struct_3di is None:
        return "".join(f"{aa}#" for aa in saprot_aa)
    if len(struct_3di) != len(saprot_aa):
        raise ValueError(f"3Di track has length {len(struct_3di)}, expected {len(saprot_aa)} residues")
    return "".join(f"{aa}{st}" for aa, st in zip(saprot_aa, struct_3di.lower(), strict=True))


class SaProt13BExtractor(_HuggingFaceExtractor):
    """The optional 3Di map is keyed by the original full-length sequence."""

    name = "saprot_1_3b"
    hidden_dim = 1280
    window_size = 1022
    stride = 511

    def __init__(
        self, device: str = "cuda:0", dtype: str = "bfloat16", cache_dir: Path | None = None,
        window_size: int | None = None, stride: int | None = None,
        model_id: str = "westlake-repl/SaProt_1.3B_AF2", structure_3di_map: dict[str, str] | None = None,
    ) -> None:
        super().__init__(device, dtype, cache_dir, window_size, stride)
        self.model_id = model_id
        self.structure_3di_map = structure_3di_map

    def _load_model(self) -> None:
        from transformers import EsmModel, EsmTokenizer

        self.tokenizer = EsmTokenizer.from_pretrained(self.model_id, cache_dir=self.cache_dir)
        self.model = EsmModel.from_pretrained(
            self.model_id, cache_dir=self.cache_dir, torch_dtype=self.dtype, add_pooling_layer=False,
        ).to(self.device).eval()

    def _encode_window(self, subseq: str) -> np.ndarray:
        return self._encode_tokens(format_saprot_sequence(subseq), len(subseq))

    def _encode_sequence(self, seq: str) -> np.ndarray:
        if self.structure_3di_map is None:
            return super()._encode_sequence(seq)
        if seq not in self.structure_3di_map:
            raise KeyError(f"{self.name}: missing 3Di track for sequence {seq!r}")
        pairs = format_saprot_sequence(seq, self.structure_3di_map[seq])
        amino_acids = pairs[::2]
        tail_start = max(0, len(amino_acids) - self.window_size)
        start = 0

        def encode_window(subseq: str) -> np.ndarray:
            nonlocal start
            stop = start + len(subseq)
            text = pairs[2 * start:2 * stop]
            # Identical AA windows can have different 3Di tracks. Follow the
            # residue offsets, including the final window anchored at the tail.
            start = min(start + self.stride, tail_start)
            return self._encode_tokens(text, len(subseq))

        return encode_with_sliding_window(amino_acids, encode_window, self.window_size, self.stride)
