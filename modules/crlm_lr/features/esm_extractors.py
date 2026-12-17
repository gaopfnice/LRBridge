"""Windowed protein embeddings from the ESM SDK and Hugging Face checkpoints."""

from abc import abstractmethod
from pathlib import Path

import numpy as np
import torch

from crlm_lr.features.base import (
    BaseFeatureExtractor,
    encode_with_sliding_window,
    normalize_sequence_for_alphabet,
    pool_residue_to_fixed_cap,
)


def strip_special_tokens(
    embeddings: torch.Tensor | None, length: int, hidden_dim: int,
) -> np.ndarray:
    """Remove BOS and EOS from one window with exactly one token per residue."""
    if embeddings is None:
        raise ValueError("model returned no token embeddings")
    if embeddings.ndim == 3:
        embeddings = embeddings.squeeze(0)  # [L+2, D] for a single protein
    if embeddings.shape != (length + 2, hidden_dim):
        raise ValueError(
            f"expected token embeddings of shape {(length + 2, hidden_dim)} including BOS/EOS, "
            f"got {tuple(embeddings.shape)}"
        )
    return embeddings[1:-1].float().cpu().numpy()  # [L, D]


class _WindowedExtractor(BaseFeatureExtractor):
    has_residue_features = True
    model_id: str
    hidden_dim: int
    window_size: int
    stride: int

    def __init__(
        self, device: str = "cuda:0", dtype: str = "bfloat16", cache_dir: Path | None = None,
        window_size: int | None = None, stride: int | None = None,
    ) -> None:
        if dtype not in ("bfloat16", "float16", "float32"):
            raise ValueError(f"{self.name}: unsupported model dtype {dtype!r}")
        self.dtype = getattr(torch, dtype)
        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(f"{self.name}: requested {self.device}, but CUDA is unavailable")
        self.cache_dir = cache_dir
        if window_size is not None:
            self.window_size = window_size
        if stride is not None:
            self.stride = stride
        if self.window_size < 16 or not 0 < self.stride <= self.window_size:
            raise ValueError(
                f"{self.name}: expected window_size >= 16 and 0 < stride <= window_size, "
                f"got {self.window_size}, {self.stride}"
            )
        self.model = None

    @abstractmethod
    def _encode_window(self, subseq: str) -> np.ndarray:
        """Return one float32 row per normalized residue in the window."""

    def _encode_sequence(self, seq: str) -> np.ndarray:
        seq = normalize_sequence_for_alphabet(seq, map_u_to_c=True, allow_x=True)
        return encode_with_sliding_window(seq, self._encode_window, self.window_size, self.stride)

    @torch.inference_mode()
    def extract_unique(self, unique_seqs: list[str], residue_cap: int = 256) -> dict[str, np.ndarray]:
        if residue_cap < 1:
            raise ValueError(f"residue_cap must be positive, got {residue_cap}")
        count, dim = len(unique_seqs), self.hidden_dim
        global_emb = np.empty((count, dim), dtype=np.float32)  # [N_u, D]
        residue_emb = np.empty((count, residue_cap, dim), dtype=np.float16)  # [N_u, L_cap, D]
        residue_mask = np.empty((count, residue_cap), dtype=bool)  # [N_u, L_cap]
        seq_lengths = np.empty(count, dtype=np.int32)  # [N_u]
        for i, seq in enumerate(unique_seqs):
            try:
                residues = self._encode_sequence(seq)  # [L, D]
                global_emb[i], residue_emb[i], residue_mask[i] = pool_residue_to_fixed_cap(residues, residue_cap)
            except ValueError as exc:
                raise ValueError(f"{self.name}, unique sequence {i}: {exc}") from exc
            seq_lengths[i] = len(residues)
        return {
            "global_emb": global_emb, "residue_emb": residue_emb,
            "residue_mask": residue_mask, "seq_lengths": seq_lengths,
        }


class _ESMSDKExtractor(_WindowedExtractor):
    window_size = 2048
    stride = 1024

    def _load_model(self) -> None:
        from huggingface_hub import constants

        # The SDK calls snapshot_download without a cache_dir argument.
        previous_cache = constants.HF_HUB_CACHE
        try:
            if self.cache_dir is not None:
                constants.HF_HUB_CACHE = str(self.cache_dir)
            from esm.sdk.api import ESMProtein, LogitsConfig

            if self.name == "esmc_600m":
                from esm.models.esmc import ESMC

                model = ESMC.from_pretrained(self.model_id, device=self.device)
            else:
                from esm.models.esm3 import ESM3

                model = ESM3.from_pretrained(self.model_id, device=self.device)
        finally:
            constants.HF_HUB_CACHE = previous_cache
        self._protein_type = ESMProtein
        self._logits_config = LogitsConfig(sequence=True, return_embeddings=True)
        self.model = model.to(dtype=self.dtype).eval()

    def _encode_window(self, subseq: str) -> np.ndarray:
        if self.model is None:
            self._load_model()
        protein = self.model.encode(self._protein_type(sequence=subseq))  # sequence: [L+2]
        # On CPU the SDK leaves autocast to the caller.
        cpu_autocast = self.device.type == "cpu" and self.dtype != torch.float32
        with torch.autocast("cpu", dtype=self.dtype, enabled=cpu_autocast):
            out = self.model.logits(protein, self._logits_config)  # embeddings: [1, L+2, D] or [L+2, D]
        return strip_special_tokens(out.embeddings, len(subseq), self.hidden_dim)  # [L, D]


class ESMC600MExtractor(_ESMSDKExtractor):
    name = "esmc_600m"
    model_id = "esmc_600m"
    hidden_dim = 1152


class ESM3OpenExtractor(_ESMSDKExtractor):
    name = "esm3_open_1_4b"
    model_id = "esm3_sm_open_v1"
    hidden_dim = 1536
    window_size = 1024
    stride = 512


class _HuggingFaceExtractor(_WindowedExtractor):
    @abstractmethod
    def _load_model(self) -> None:
        """Load this checkpoint's tokenizer and encoder."""

    def _encode_tokens(self, text: str, length: int) -> np.ndarray:
        if self.model is None:
            self._load_model()
        inputs = self.tokenizer(text, add_special_tokens=True, return_tensors="pt")
        ids = inputs["input_ids"]  # [1, L+2]
        if (ids == self.tokenizer.unk_token_id).any():
            width = len(text) // length
            tokens = {text[i:i + width] for i in range(0, len(text), width)}
            missing = sorted(tokens.difference(self.tokenizer.get_vocab()))
            raise ValueError(f"{self.name}: tokenizer returned <unk> for residue tokens {missing}")
        if ids.shape != (1, length + 2):
            raise ValueError(f"{self.name}: expected tokens of shape {(1, length + 2)}, got {tuple(ids.shape)}")
        inputs = {key: tensor.to(self.device) for key, tensor in inputs.items()}  # [1, L+2] per input
        out = self.model(**inputs).last_hidden_state  # [1, L+2, D]
        if out is None or out.ndim != 3 or out.shape[0] != 1:
            shape = None if out is None else tuple(out.shape)
            raise ValueError(f"{self.name}: expected a single batched last_hidden_state [1, L+2, D], got {shape}")
        return strip_special_tokens(out[0], length, self.hidden_dim)  # [L, D]

    def _encode_window(self, subseq: str) -> np.ndarray:
        return self._encode_tokens(subseq, len(subseq))


class ESMC6BExtractor(_HuggingFaceExtractor):
    name = "esmc_6b"
    model_id = "biohub/ESMC-6B"
    hidden_dim = 2560
    window_size = 1536
    stride = 768

    def _load_model(self) -> None:
        from transformers import AutoModel, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_id, cache_dir=self.cache_dir)
        self.model = AutoModel.from_pretrained(
            self.model_id, cache_dir=self.cache_dir, trust_remote_code=False, dtype=self.dtype,
        ).to(self.device).eval()

    def _encode_sequence(self, seq: str) -> np.ndarray:
        residues = super()._encode_sequence(seq)  # [L, D], CPU
        if len(residues) > self.window_size and self.device.type == "cuda":
            with torch.cuda.device(self.device):
                torch.cuda.empty_cache()
        return residues
