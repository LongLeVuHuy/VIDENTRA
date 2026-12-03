"""Online open-vocabulary multi-backbone text encoder (SigLIP2-SO400M 1152-d) for live Lean VPG Cascade."""
from __future__ import annotations

from collections import OrderedDict
import os
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

SIG400_MODEL_ID = "google/siglip2-so400m-patch14-384"
SIG400_REVISION = "e8e487298228002f3d8a82e0cd5c8ea9c567f57f"
SIG400_DIM = 1152

DEFAULT_SIG400_HF_DIR = Path("models/hf_cache/hf/models--google--siglip2-so400m-patch14-384/snapshots")


def resolve_local_sig400_dir(model_dir: Path | str | None = None) -> Path | None:
    """Resolve local HuggingFace snapshot directory for `google/siglip2-so400m-patch14-384`."""
    candidates: list[Path] = []
    if model_dir is not None:
        p = Path(model_dir)
        candidates.extend([p, p / "snapshots" / SIG400_REVISION])
    env_dir = os.environ.get("VIDENTRA_SIG400_DIR")
    if env_dir:
        candidates.append(Path(env_dir))
    candidates.append(DEFAULT_SIG400_HF_DIR / SIG400_REVISION)
    if DEFAULT_SIG400_HF_DIR.is_dir():
        for child in sorted(DEFAULT_SIG400_HF_DIR.iterdir()):
            if child.is_dir():
                candidates.append(child)
    for cand in candidates:
        if (cand / "config.json").is_file():
            return cand
    return None


class OnlineMultiBackboneTextEncoder:
    """Encode arbitrary unseen query clauses into normalized multi-backbone embeddings on demand."""

    def __init__(
        self,
        *,
        device: str = "auto",
        model_dir: Path | str | None = None,
        encode_fns: Mapping[str, Callable[[Sequence[str]], np.ndarray]] | None = None,
        cache_size: int = 512,
    ) -> None:
        self.device_pref = str(device or "auto").lower()
        self.model_dir = resolve_local_sig400_dir(model_dir) if encode_fns is None else (
            Path(model_dir) if model_dir is not None else None
        )
        self._encode_fns: dict[str, Callable[[Sequence[str]], np.ndarray]] = (
            {str(k): fn for k, fn in encode_fns.items()} if encode_fns is not None else {}
        )
        self.cache_size = max(0, int(cache_size))
        self._cache: OrderedDict[tuple[str, str], np.ndarray] = OrderedDict()
        self.cache_hits: int = 0
        self.cache_misses: int = 0
        self._sig400_model: Any | None = None
        self._sig400_tokenizer: Any | None = None
        self._loaded_device: str | None = None

    def available_backbones(self) -> tuple[str, ...]:
        """Return backbones available for online encoding without crashing if unconfigured."""
        if self._encode_fns:
            return tuple(self._encode_fns.keys())
        if self.model_dir is not None and (self.model_dir / "config.json").is_file():
            return ("sig400",)
        return ()

    def _ensure_sig400_loaded(self) -> bool:
        if self._sig400_model is not None and self._sig400_tokenizer is not None:
            return True
        if self.model_dir is None or not (self.model_dir / "config.json").is_file():
            return False

        import torch  # type: ignore
        from transformers import AutoTokenizer, SiglipTextModel  # type: ignore

        use_cuda = (self.device_pref in ("auto", "cuda")) and torch.cuda.is_available()
        dev = "cuda:0" if use_cuda else "cpu"
        dtype = torch.float16 if use_cuda else torch.float32
        src = str(self.model_dir)
        self._sig400_tokenizer = AutoTokenizer.from_pretrained(src, local_files_only=True)
        self._sig400_model = (
            SiglipTextModel.from_pretrained(src, torch_dtype=dtype, local_files_only=True)
            .eval()
            .to(dev)
        )
        self._loaded_device = dev
        return True

    def _encode_sig400_raw(self, texts: Sequence[str]) -> np.ndarray:
        """Exact `modal_videntra_worker.py` `sig400` text encoding contract (lowercased, max_length=64)."""
        if not texts:
            return np.zeros((0, SIG400_DIM), dtype=np.float32)
        if not self._ensure_sig400_loaded():
            raise RuntimeError("Local SigLIP2-SO400M snapshot unavailable for online sig400 text encoding")

        import torch  # type: ignore

        dev = self._loaded_device or "cpu"
        sub_t = [str(t).lower() for t in texts]
        inputs = self._sig400_tokenizer(
            sub_t,
            padding="max_length",
            max_length=64,
            truncation=True,
            return_tensors="pt",
        )
        inputs = {k: v.to(dev) for k, v in inputs.items()}
        with torch.inference_mode():
            out_obj = self._sig400_model(**inputs)
            tf = (
                out_obj.pooler_output
                if hasattr(out_obj, "pooler_output") and out_obj.pooler_output is not None
                else out_obj[1]
            )
            tf = tf / tf.norm(dim=-1, keepdim=True).clamp_min(1e-12)
            return tf.float().cpu().numpy().astype(np.float32)

    def _encode_backbone(self, backbone: str, uncached: Sequence[str]) -> np.ndarray:
        if backbone in self._encode_fns:
            arr = np.asarray(self._encode_fns[backbone](uncached), dtype=np.float32)
        elif backbone == "sig400":
            arr = self._encode_sig400_raw(uncached)
        else:
            raise KeyError(f"Unsupported online text backbone: {backbone}")
        norms = np.maximum(np.linalg.norm(arr, axis=-1, keepdims=True), 1e-12)
        return (arr / norms).astype(np.float32)

    def encode_clauses(
        self,
        clauses: Sequence[str],
        *,
        backbones: Sequence[str] | None = None,
    ) -> dict[str, np.ndarray]:
        """Encode `clauses` for requested (or available) backbones with LRU memoization."""
        norms = [str(c or "").strip() for c in clauses]
        avail = set(self.available_backbones())
        target_bbs = [str(b) for b in (backbones if backbones is not None else self.available_backbones()) if b in avail]
        if not norms or not target_bbs:
            return {}

        out: dict[str, np.ndarray] = {}
        for b in target_bbs:
            rows: list[np.ndarray | None] = [None] * len(norms)
            missing_idxs: list[int] = []
            missing_texts: list[str] = []
            for i, txt in enumerate(norms):
                ckey = (b, txt)
                hit = self._cache.get(ckey) if self.cache_size > 0 else None
                if hit is not None:
                    self._cache.move_to_end(ckey)
                    self.cache_hits += 1
                    rows[i] = hit
                else:
                    self.cache_misses += 1
                    missing_idxs.append(i)
                    missing_texts.append(txt)
            if missing_texts:
                encoded = self._encode_backbone(b, missing_texts)
                for idx_m, txt_m, vec_m in zip(missing_idxs, missing_texts, encoded):
                    rows[idx_m] = vec_m
                    if self.cache_size > 0:
                        ckey = (b, txt_m)
                        self._cache[ckey] = vec_m
                        self._cache.move_to_end(ckey)
                        while len(self._cache) > self.cache_size:
                            self._cache.popitem(last=False)
            out[b] = np.stack([r for r in rows if r is not None], axis=0).astype(np.float32)
        return out

    def unload(self) -> None:
        """Release model/tokenizer references and free CUDA memory cleanly."""
        self._sig400_model = None
        self._sig400_tokenizer = None
        self._loaded_device = None
        try:
            import gc
            import torch  # type: ignore

            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
        except Exception:
            pass
