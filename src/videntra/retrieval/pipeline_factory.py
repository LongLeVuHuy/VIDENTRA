"""Canonical Unified Pipeline Factory shared by CLI search, serve, API, and benchmarks."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Mapping


@dataclass(frozen=True)
class UnifiedPipelineConfig:
    db_path: Path
    faiss_path: Path
    model_dir: str
    device: str
    text_encoder_device: str
    sig400_device: str
    use_disk_cache: bool
    preload_all: bool
    llm_quant: str
    cuda_ok: bool
    total_vram_gb: float
    enable_llm: bool
    enable_vlm: bool
    rules_only: bool
    fast_reranker_mode: str
    translator_backend: str
    grounder_dir: Path | None
    mb48_dir: Path | None
    mb128_dir: Path | None
    lean_vpg_cascade: bool
    coarse_to_fine_top_k: int
    c2f_multiscale_fusion: bool
    span2d_mode: str
    span2d_gain_thresh: float
    span2d_blend: float
    vlm_refine_weakest: bool
    disable_mb_text_store_lookup: bool = False
    selective_reloc_config: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        raw = asdict(self)
        for k in ("db_path", "faiss_path", "grounder_dir", "mb48_dir", "mb128_dir"):
            if raw[k] is not None:
                raw[k] = str(raw[k])
        return raw


def resolve_default_grounder_dir(
    base_dir: Path = Path("work/activitynet_videocomp_20261124"),
) -> Path | None:
    """Resolve the default VPG grounder directory, preferring `vpg_sota_v4/rl`."""
    for candidate in (
        base_dir / "vpg_sota_v4" / "rl",
        base_dir / "vpg_sota_v3_span2d",
        base_dir / "vpg_sota_v3",
    ):
        if candidate.is_dir():
            return candidate
    return None


def resolve_unified_runtime(args: Any, resolved_device: str) -> dict[str, object]:
    """Resolve hardware-aware runtime defaults shared across `search` and `serve`."""
    from videntra.query.llm import LocalSmallLLMBackend

    preload_all = bool(getattr(args, "preload_all", True))
    llm_quant = str(getattr(args, "llm_quant", "auto") or "auto")
    rules_only_arg = getattr(args, "rules_only", None)
    vlm_arg = getattr(args, "vlm_rerank", None)
    fr_arg = getattr(args, "fast_reranker", None)
    tr_arg = getattr(args, "translator", None)

    cuda_ok = False
    total_vram_gb = 0.0
    if resolved_device == "cuda":
        try:
            import torch  # type: ignore

            cuda_ok = bool(torch.cuda.is_available())
            if cuda_ok:
                total_vram_gb = float(torch.cuda.get_device_properties(0).total_memory) / (1024.0 ** 3)
        except Exception:
            cuda_ok = False

    has_local_llm = LocalSmallLLMBackend(enabled=True, quant=llm_quant)._discover_model_path() is not None
    has_lgbm_fr = Path("work/activitynet_videocomp_20261124/fast_rerankers/lgbm_lambdarank.txt").is_file()
    has_opus_tr = Path("models/translation/opus-mt-vi-en/config.json").is_file()

    if rules_only_arg is not None:
        enable_llm = not bool(rules_only_arg)
    else:
        enable_llm = bool(preload_all and cuda_ok and has_local_llm)

    enable_vlm = bool(vlm_arg) if vlm_arg is not None else False
    if fr_arg is not None:
        fast_reranker_mode = str(fr_arg).strip().lower()
    else:
        fast_reranker_mode = "lgbm_lambdarank" if has_lgbm_fr else "training_free"

    if tr_arg is not None:
        translator_backend = str(tr_arg).strip().lower()
    elif enable_llm:
        translator_backend = "qwen_llm"
    else:
        translator_backend = "opus_mt" if has_opus_tr else "off"

    text_enc_device = "cpu" if (cuda_ok and enable_llm and enable_vlm and total_vram_gb <= 8.5) else resolved_device
    sig400_device = resolved_device if (cuda_ok and total_vram_gb >= 5.5) else "cpu"
    return {
        "preload_all": preload_all,
        "llm_quant": llm_quant,
        "cuda_ok": cuda_ok,
        "total_vram_gb": total_vram_gb,
        "enable_llm": enable_llm,
        "enable_vlm": enable_vlm,
        "fast_reranker_mode": fast_reranker_mode,
        "translator_backend": translator_backend,
        "rules_only": not enable_llm,
        "text_enc_device": text_enc_device,
        "sig400_device": sig400_device,
    }


def resolve_unified_pipeline_config(
    args: Any,
    resolved_device: str,
    rt: Mapping[str, object] | None = None,
) -> UnifiedPipelineConfig:
    """Resolve canonical `UnifiedPipelineConfig` from CLI args or defaults."""
    from videntra.config.paths import resolve_env_db_path, resolve_env_faiss_path

    rt_eff = dict(rt) if rt is not None else resolve_unified_runtime(args, resolved_device)
    db_path = resolve_env_db_path(getattr(args, "db_path", None))
    faiss_path = resolve_env_faiss_path(getattr(args, "faiss_path", None))
    model_path = str(getattr(args, "model_path", None) or os.environ.get("VIDENTRA_MODEL_DIR") or "models/siglip2")

    default_gdir = resolve_default_grounder_dir()
    default_mb48 = Path("work/activitynet_videocomp_20261124/features/tune")
    default_mb128 = Path("work/activitynet_videocomp_20261124/features/tune_dense128")

    gdir_arg = getattr(args, "grounder_dir", None)
    grounder_dir = Path(gdir_arg) if gdir_arg is not None else default_gdir
    mb48_arg = getattr(args, "multibackbone_features_dir", None)
    mb48_dir = Path(mb48_arg) if mb48_arg is not None else (default_mb48 if default_mb48.is_dir() else None)
    mb128_arg = getattr(args, "multibackbone_dense128_dir", None)
    mb128_dir = Path(mb128_arg) if mb128_arg is not None else (default_mb128 if default_mb128.is_dir() else None)

    lean_arg = getattr(args, "lean_vpg_cascade", None)
    lean_flag = bool(lean_arg) if lean_arg is not None else bool(grounder_dir is not None and mb48_dir is not None)
    c2f_arg = getattr(args, "coarse_to_fine_top_k", None)
    c2f_k = int(c2f_arg) if c2f_arg is not None else (5 if (lean_flag and mb128_dir is not None) else 0)
    s2d_arg = getattr(args, "span2d_mode", None)
    span2d_mode = str(s2d_arg) if s2d_arg is not None else ("gated" if (grounder_dir is not None and "span2d" in str(grounder_dir).lower()) else "off")

    enable_llm_eff = bool(rt_eff.get("enable_llm", False))
    rules_only_eff = bool(rt_eff.get("rules_only", not enable_llm_eff))
    text_enc_dev_eff = str(rt_eff.get("text_enc_device", "cpu"))
    return UnifiedPipelineConfig(
        db_path=db_path,
        faiss_path=faiss_path,
        model_dir=model_path,
        device=resolved_device,
        text_encoder_device=text_enc_dev_eff,
        sig400_device=str(rt_eff.get("sig400_device", text_enc_dev_eff)),
        use_disk_cache=False,
        preload_all=bool(rt_eff.get("preload_all", getattr(args, "preload_all", True))),
        llm_quant=str(rt_eff.get("llm_quant", getattr(args, "llm_quant", "auto") or "auto")),
        cuda_ok=bool(rt_eff.get("cuda_ok", resolved_device == "cuda")),
        total_vram_gb=float(rt_eff.get("total_vram_gb", 0.0)),
        enable_llm=enable_llm_eff,
        enable_vlm=bool(rt_eff.get("enable_vlm", False)),
        rules_only=rules_only_eff,
        fast_reranker_mode=str(rt_eff.get("fast_reranker_mode") or "lgbm_lambdarank"),
        translator_backend=str(rt_eff.get("translator_backend") or "off"),
        grounder_dir=grounder_dir,
        mb48_dir=mb48_dir,
        mb128_dir=mb128_dir,
        lean_vpg_cascade=lean_flag,
        coarse_to_fine_top_k=c2f_k,
        c2f_multiscale_fusion=bool(getattr(args, "c2f_multiscale_fusion", False)),
        span2d_mode=span2d_mode,
        span2d_gain_thresh=float(getattr(args, "span2d_gain_thresh", 0.2)),
        span2d_blend=float(getattr(args, "span2d_blend", 1.0)),
        vlm_refine_weakest=bool(getattr(args, "vlm_refine_weakest", False)),
        disable_mb_text_store_lookup=bool(getattr(args, "disable_mb_text_store_lookup", False)),
        selective_reloc_config=getattr(args, "selective_reloc_config", None),
    )


def pipeline_config_fingerprint(cfg: UnifiedPipelineConfig) -> str:
    """Return deterministic SHA-256 fingerprint of resolved pipeline configuration for benchmark receipts."""
    blob = json.dumps(cfg.to_dict(), sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def build_unified_pipeline(
    cfg: UnifiedPipelineConfig,
    *,
    lazy_load: bool = False,
) -> tuple[Any, Any | None, bool]:
    """Instantiate `UnifiedMultimodalSearchPipeline` and optional `OnlineMultiBackboneTextEncoder`."""
    from videntra.encoders.multibackbone_text import OnlineMultiBackboneTextEncoder, resolve_local_sig400_dir
    from videntra.query.llm import AdaptiveQueryDecomposer, LocalSmallLLMBackend
    from videntra.query.translator import VietnameseToEnglishTranslator
    from videntra.ranking.vlm_reranker import Qwen25VLReranker, VLMFusionConfig
    from videntra.retrieval import unified_pipeline as up_mod

    online_mb_enc = (
        OnlineMultiBackboneTextEncoder(device=cfg.sig400_device)
        if (cfg.lean_vpg_cascade and not lazy_load and resolve_local_sig400_dir() is not None)
        else None
    )

    query_decomposer = None
    if cfg.enable_llm and not lazy_load:
        llm_backend = LocalSmallLLMBackend(
            enabled=True,
            quant=cfg.llm_quant,
            deadline_ms=4500 if cfg.cuda_ok else 8000,
            max_new_tokens=96,
            prompt_version="event-chunk-aligned-v2",
        )
        query_decomposer = AdaptiveQueryDecomposer(
            llm_backend=llm_backend,
            rules_only=False,
            enable_disk_cache=False,
            prompt_version="event-chunk-aligned-v2",
            fast_sentence_bypass=True,
        )
        decomp_kwargs: dict[str, Any] = {"query_decomposer": query_decomposer}
    else:
        decomp_kwargs = {"rules_only": True}

    vlm_reranker = Qwen25VLReranker(
        enabled=cfg.enable_vlm,
        quant="nf4_4bit",
        device=cfg.device,
        fusion_config=VLMFusionConfig(margin_gate=0.32, top_k_rerank=3),
        tile_size=(160, 120),
        min_pixels=128 * 28 * 28,
        max_pixels=256 * 28 * 28,
        attn_implementation="sdpa",
        storyboard_workers=4,
    )

    shared_tr_llm = (
        query_decomposer.llm_backend
        if (cfg.translator_backend == "qwen_llm" and query_decomposer is not None and getattr(query_decomposer, "llm_backend", None) is not None)
        else None
    )
    translator_obj = (
        VietnameseToEnglishTranslator(
            backend=cfg.translator_backend,
            device=cfg.device,
            shared_llm_backend=shared_tr_llm,
            structure_preserving=True,
        )
        if (cfg.translator_backend != "off" and not lazy_load)
        else None
    )

    pipeline = up_mod.UnifiedMultimodalSearchPipeline(
        db_path=cfg.db_path,
        faiss_path=cfg.faiss_path,
        model_dir=cfg.model_dir,
        device=cfg.device,
        text_encoder_device=cfg.text_encoder_device,
        use_disk_cache=cfg.use_disk_cache,
        lazy_load=lazy_load,
        vlm_reranker=vlm_reranker,
        translator=translator_obj,
        fast_reranker_mode=cfg.fast_reranker_mode,
        **decomp_kwargs,
        enable_grounder_v2=bool(cfg.grounder_dir is not None),
        grounder_v2_dir=cfg.grounder_dir,
        multibackbone_features_dir=cfg.mb48_dir,
        multibackbone_dense128_dir=cfg.mb128_dir,
        lean_vpg_cascade=cfg.lean_vpg_cascade,
        coarse_to_fine_top_k=cfg.coarse_to_fine_top_k,
        c2f_multiscale_fusion=cfg.c2f_multiscale_fusion,
        span2d_mode=cfg.span2d_mode,
        span2d_gain_thresh=cfg.span2d_gain_thresh,
        span2d_blend=cfg.span2d_blend,
        vlm_refine_weakest=cfg.vlm_refine_weakest,
        online_mb_text_encoder=online_mb_enc,
        disable_mb_text_store_lookup=cfg.disable_mb_text_store_lookup,
        grounder_vpg_rerank_weight=0.35 if cfg.lean_vpg_cascade else 0.0,
        grounder_vpg_alpha=0.25,
        selective_reloc_config=cfg.selective_reloc_config,
    )
    return pipeline, online_mb_enc, cfg.lean_vpg_cascade
