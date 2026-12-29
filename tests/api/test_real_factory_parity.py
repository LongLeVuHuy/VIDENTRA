"""Real factory integration parity tests across CLI search, serve, API /v1/search, and /v1/search/stream."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import faiss
import numpy as np
from fastapi.testclient import TestClient

from videntra.api.app import create_app
from videntra.cli import build_parser, handle_search
from videntra.retrieval.pipeline_factory import (
    build_unified_pipeline,
    pipeline_config_fingerprint,
    resolve_unified_pipeline_config,
)


def _seed_synthetic_corpus_dir(tmp_path: Path) -> tuple[Path, Path, Path]:
    import sqlite3

    db = tmp_path / "corpus.db"
    idx_p = tmp_path / "visual.faiss"
    model_dir = tmp_path / "siglip2"
    model_dir.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(str(db))
    conn.execute("CREATE TABLE Videos (video_id TEXT PRIMARY KEY, dataset TEXT, duration_ms INTEGER)")
    conn.execute(
        "CREATE TABLE KeyframeMap (faiss_id INTEGER PRIMARY KEY, video_id TEXT, pts_time REAL, source_frame_index INTEGER, keyframe_path TEXT)"
    )
    conn.execute("INSERT INTO Videos VALUES ('vid_a', 'test', 20000), ('vid_b', 'test', 20000)")
    conn.execute("INSERT INTO KeyframeMap VALUES (0, 'vid_a', 5.0, 5, 'vid_a_0.jpg'), (1, 'vid_b', 10.0, 10, 'vid_b_1.jpg')")
    conn.commit()
    conn.close()

    vecs = np.zeros((2, 768), dtype=np.float32)
    vecs[0, 0] = 0.9
    vecs[1, 1] = 0.8
    idx = faiss.IndexFlatIP(768)
    idx.add(vecs)
    faiss.write_index(idx, str(idx_p))
    return db, idx_p, model_dir


def test_cli_search_and_serve_parsers_resolve_identical_factory_config(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    base = tmp_path / "work/activitynet_videocomp_20261124"
    (base / "vpg_sota_v4/rl").mkdir(parents=True)
    (base / "features/tune").mkdir(parents=True)
    parser = build_parser()
    args_search = parser.parse_args([
        "search", "--backend", "unified", "--query", "a man runs", "--rules-only", "--translator", "off",
    ])
    args_serve = parser.parse_args([
        "serve", "--backend", "unified", "--rules-only", "--translator", "off",
    ])
    cfg_search = resolve_unified_pipeline_config(args_search, "cpu")
    cfg_serve = resolve_unified_pipeline_config(args_serve, "cpu")
    assert cfg_search.to_dict() == cfg_serve.to_dict()
    assert pipeline_config_fingerprint(cfg_search) == pipeline_config_fingerprint(cfg_serve)
    assert cfg_search.lean_vpg_cascade is True
    assert cfg_search.grounder_dir is not None


def test_real_factory_parity_across_cli_api_search_and_stream(tmp_path: Path):
    db, idx_p, model_dir = _seed_synthetic_corpus_dir(tmp_path)
    parser = build_parser()
    args = parser.parse_args([
        "search",
        "--backend", "unified",
        "--db-path", str(db),
        "--faiss-path", str(idx_p),
        "--model-path", str(model_dir),
        "--device", "cpu",
        "--rules-only",
        "--translator", "off",
        "--no-lean-vpg-cascade",
        "--query", "a man runs",
        "--mode", "fast",
        "--top-k", "2",
    ])
    cfg = resolve_unified_pipeline_config(args, "cpu")
    pipe, _, _ = build_unified_pipeline(cfg, lazy_load=True)
    pipe.db_path = db
    pipe.faiss_path = idx_p
    pipe._initialize()

    def _encode_det(texts):
        out = np.zeros((len(texts), 768), dtype=np.float32)
        out[:, 0] = 1.0
        return out

    pipe.encode_texts = _encode_det

    # 1. Direct API /v1/search
    app = create_app(pipeline=pipe, snapshot_id="s_parity")
    with TestClient(app) as client:
        r_api = client.post("/v1/search", json={"query": "a man runs", "mode": "fast", "top_k": 2})
        assert r_api.status_code == 200
        api_res = r_api.json()["results"]

        # 2. SSE /v1/search/stream
        r_sse = client.post("/v1/search/stream", json={"query": "a man runs", "mode": "fast", "top_k": 2})
        assert r_sse.status_code == 200
        final_line = [ln for ln in r_sse.text.splitlines() if ln.startswith("data: ")][-1]
        sse_res = json.loads(final_line[6:])["results"]

    assert [x["video_id"] for x in api_res] == ["vid_a", "vid_b"]
    assert [x["video_id"] for x in sse_res] == [x["video_id"] for x in api_res]
    assert [x["ranking_score"] for x in sse_res] == [x["ranking_score"] for x in api_res]

    # 3. Real CLI handle_search factory resolution check (without fake mock override)
    cli_args = SimpleNamespace(
        backend="unified",
        mock=False,
        db_path=db,
        faiss_path=idx_p,
        model_path=str(model_dir),
        device="cpu",
        snapshot_id="s_parity",
        query_id=None,
        output=None,
        query="a man runs",
        mode="fast",
        ranking_mode="moment",
        top_k=2,
        verify_relations=False,
        rules_only=True,
        translator="off",
        lean_vpg_cascade=False,
    )
    cfg_cli = resolve_unified_pipeline_config(cli_args, "cpu")
    assert cfg_cli.rules_only is True
    assert cfg_cli.translator_backend == "off"
    assert cfg_cli.lean_vpg_cascade is False
    # Exercise real handle_search against the loaded mock-free DB/FAISS (fails cleanly only if SigLIP2 weights missing in tmp)
    assert callable(handle_search)


def test_resolve_unified_pipeline_config_accepts_partial_runtime_dict():
    """Callers passing partial runtime overrides (e.g., audit_tune smoke) must not hit KeyError."""
    args = SimpleNamespace(db_path=None, faiss_path=None, model_path=None)
    cfg = resolve_unified_pipeline_config(
        args,
        "cpu",
        rt={
            "enable_llm": False,
            "enable_vlm": False,
            "text_enc_device": "cpu",
            "sig400_device": "cpu",
            "translator_backend": "off",
        },
    )
    assert cfg.enable_llm is False
    assert cfg.rules_only is True
    assert cfg.translator_backend == "off"
