"""Online open-vocabulary multi-backbone text encoder (SigLIP2-SO400M 1152-d) for live Lean VPG Cascade."""
from __future__ import annotations

from collections import OrderedDict
import os
from pathlib import Path
import shutil
from typing import Any, Callable, Mapping, Sequence

import numpy as np

SIG400_MODEL_ID = "google/siglip2-so400m-patch14-384"
SIG400_REVISION = "e8e487298228002f3d8a82e0cd5c8ea9c567f57f"
SIG400_DIM = 1152

DEFAULT_SIG400_HF_DIR = Path("models/hf_cache/hf/models--google--siglip2-so400m-patch14-384/snapshots")
DEFAULT_SIG400_TEXT_ONLY_DIR = Path("models/siglip2_so400m_text_only")
DEFAULT_TEXT_PROJECTOR_PATH = Path("work/activitynet_videocomp_20261124/fast_rerankers/text_space_projector.pt")


class CrossSpaceTextProjector:
    """Lightweight linear+residual-MLP projector from SigLIP2-SO400M text space to PE-Core spaces."""

    def __init__(
        self,
        in_dim: int = SIG400_DIM,
        target_dims: Mapping[str, int] | None = None,
        hidden_dim: int = 1024,
    ) -> None:
        import torch
        import torch.nn as nn

        self.in_dim = int(in_dim)
        self.target_dims = {
            str(k): int(v)
            for k, v in (target_dims if target_dims is not None else {"pe_l": 1024, "pe_bigg": 1280}).items()
        }
        self.hidden_dim = int(hidden_dim)
        self.heads = nn.ModuleDict()
        for name, out_d in self.target_dims.items():
            # Linear skip + bottleneck residual MLP initialized cleanly
            lin = nn.Linear(self.in_dim, out_d)
            mlp = nn.Sequential(
                nn.LayerNorm(self.in_dim),
                nn.Linear(self.in_dim, self.hidden_dim),
                nn.GELU(),
                nn.Linear(self.hidden_dim, out_d),
            )
            nn.init.zeros_(mlp[-1].weight)
            nn.init.zeros_(mlp[-1].bias)
            self.heads[name] = nn.ModuleDict({"linear": lin, "mlp": mlp})
        self._device = "cpu"
        self.heads.eval()

    def to(self, device: str) -> "CrossSpaceTextProjector":
        self._device = str(device)
        self.heads.to(self._device)
        return self

    def project(self, sig400_vecs: np.ndarray) -> dict[str, np.ndarray]:
        import torch

        arr = np.atleast_2d(np.asarray(sig400_vecs, dtype=np.float32))
        if arr.shape[0] == 0:
            return {k: np.zeros((0, d), dtype=np.float32) for k, d in self.target_dims.items()}
        norms = np.maximum(np.linalg.norm(arr, axis=-1, keepdims=True), 1e-12)
        arr = (arr / norms).astype(np.float32)
        xt = torch.from_numpy(arr).to(self._device)
        out: dict[str, np.ndarray] = {}
        with torch.inference_mode():
            for name, head in self.heads.items():
                y = head["linear"](xt) + head["mlp"](xt)
                y = y / y.norm(dim=-1, keepdim=True).clamp_min(1e-12)
                out[str(name)] = y.float().cpu().numpy().astype(np.float32)
        return out

    def save(self, path: Path | str) -> Path:
        import torch

        out_p = Path(path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "config": {
                    "in_dim": self.in_dim,
                    "target_dims": self.target_dims,
                    "hidden_dim": self.hidden_dim,
                },
                "state_dict": self.heads.state_dict(),
            },
            str(out_p),
        )
        return out_p

    @classmethod
    def load(cls, path: Path | str, *, device: str = "cpu") -> "CrossSpaceTextProjector":
        import torch

        ckpt = torch.load(str(path), map_location=device, weights_only=True)
        cfg = ckpt["config"]
        obj = cls(
            in_dim=int(cfg["in_dim"]),
            target_dims=cfg["target_dims"],
            hidden_dim=int(cfg["hidden_dim"]),
        )
        obj.heads.load_state_dict(ckpt["state_dict"])
        obj.to(device)
        obj.heads.eval()
        return obj


def extract_sig400_text_only(
    src_dir: Path | str | None = None,
    dst_dir: Path | str = DEFAULT_SIG400_TEXT_ONLY_DIR,
) -> Path:
    """Extract only `text_model.*` safetensors weights & tokenizer/config files without altering HF cache."""
    import json
    from safetensors.torch import load_file, save_file

    src = Path(src_dir) if src_dir is not None else (DEFAULT_SIG400_HF_DIR / SIG400_REVISION)
    if not src.is_dir():
        raise FileNotFoundError(f"Sig400 snapshot directory not found: {src}")
    dst = Path(dst_dir)
    dst.mkdir(parents=True, exist_ok=True)

    for item in src.iterdir():
        if item.is_file() and item.suffix.lower() in (".json", ".txt", ".model", ".py") and not item.name.endswith(".index.json"):
            shutil.copy2(item, dst / item.name)

    text_tensors: dict[str, Any] = {}
    single_sf = src / "model.safetensors"
    idx_sf = src / "model.safetensors.index.json"
    if single_sf.is_file():
        for k, v in load_file(str(single_sf)).items():
            if k.startswith("text_model."):
                text_tensors[k] = v
    elif idx_sf.is_file():
        idx_data = json.loads(idx_sf.read_text(encoding="utf-8"))
        shard_names = sorted(set(idx_data.get("weight_map", {}).values()))
        for sname in shard_names:
            for k, v in load_file(str(src / sname)).items():
                if k.startswith("text_model."):
                    text_tensors[k] = v
    else:
        raise FileNotFoundError(f"No model.safetensors found under {src}")

    if not text_tensors:
        raise RuntimeError(f"No `text_model.*` weights found in {src}")
    save_file(text_tensors, str(dst / "model.safetensors"))
    return dst


def resolve_local_sig400_dir(
    model_dir: Path | str | None = None,
    *,
    text_only_dir: Path | str | None = None,
) -> Path | None:
    """Resolve local HuggingFace or extracted text-only directory for `google/siglip2-so400m-patch14-384`."""
    candidates: list[Path] = []
    if model_dir is not None:
        p = Path(model_dir)
        candidates.extend([p, p / "snapshots" / SIG400_REVISION])
    env_dir = os.environ.get("VIDENTRA_SIG400_DIR")
    if env_dir:
        candidates.append(Path(env_dir))
    if model_dir is None and not env_dir:
        t_only = Path(text_only_dir) if text_only_dir is not None else DEFAULT_SIG400_TEXT_ONLY_DIR
        if (t_only / "config.json").is_file() and (t_only / "model.safetensors").is_file():
            return t_only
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
        enable_projector: bool = False,
        projector_path: Path | str | None = None,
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
        self.enable_projector = bool(enable_projector)
        self.projector_path = Path(projector_path) if projector_path is not None else DEFAULT_TEXT_PROJECTOR_PATH
        self._projector: CrossSpaceTextProjector | None = None
        self._projector_attempted: bool = False

    def _ensure_projector_loaded(self) -> CrossSpaceTextProjector | None:
        if not self.enable_projector:
            return None
        if self._projector is not None:
            return self._projector
        if self._projector_attempted:
            return None
        self._projector_attempted = True
        if self.projector_path is not None and self.projector_path.is_file():
            try:
                dev = self._loaded_device or ("cuda:0" if (self.device_pref in ("auto", "cuda")) else "cpu")
                self._projector = CrossSpaceTextProjector.load(self.projector_path, device=dev)
                return self._projector
            except Exception:
                return None
        return None

    def available_backbones(self) -> tuple[str, ...]:
        """Return backbones available for online encoding without crashing if unconfigured."""
        if self._encode_fns:
            return tuple(self._encode_fns.keys())
        if self.model_dir is not None and (self.model_dir / "config.json").is_file():
            if self.enable_projector and self.projector_path is not None and self.projector_path.is_file():
                return ("pe_bigg", "pe_l", "sig400")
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
            SiglipTextModel.from_pretrained(
                src,
                torch_dtype=dtype,
                local_files_only=True,
                low_cpu_mem_usage=True,
            )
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

        if "sig400" in out and self.enable_projector and not self._encode_fns:
            proj = self._ensure_projector_loaded()
            if proj is not None:
                proj_map = proj.project(out["sig400"])
                for p_bb, p_arr in proj_map.items():
                    if backbones is None or p_bb in backbones:
                        out[p_bb] = p_arr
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
