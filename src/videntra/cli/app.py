"""CLI argument parser and top-level dispatch entry point."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys

from videntra.registry import Registry

from .commands_ops import (
    handle_dataset,
    handle_doctor,
    handle_evaluate,
    handle_evidence_build,
    handle_index_build,
    handle_ingest,
    handle_sampling_compare,
    handle_timeline_inspect,
)
from .commands_search import handle_search, handle_serve
from .manifest import validate_manifests


def _add_unified_runtime_args(subparser: argparse.ArgumentParser) -> None:
    """Attach shared unified-pipeline flags to both ``search`` and ``serve`` subcommands."""
    subparser.add_argument("--grounder-dir", type=Path, default=None)
    subparser.add_argument("--multibackbone-features-dir", type=Path, default=None)
    subparser.add_argument("--multibackbone-dense128-dir", type=Path, default=None)
    subparser.add_argument("--lean-vpg-cascade", action=argparse.BooleanOptionalAction, default=None)
    subparser.add_argument("--coarse-to-fine-top-k", type=int, default=None)
    subparser.add_argument("--c2f-multiscale-fusion", action="store_true", default=False)
    subparser.add_argument("--span2d-mode", type=str, default=None, choices=("off", "gated", "dp"))
    subparser.add_argument("--span2d-gain-thresh", type=float, default=0.2)
    subparser.add_argument("--span2d-blend", type=float, default=1.0)
    subparser.add_argument("--vlm-refine-weakest", action="store_true", default=False)
    subparser.add_argument(
        "--rules-only",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Force rules-only query parsing (--rules-only) or enable LLM chunker (--no-rules-only); default auto-enables LLM during --preload-all on CUDA",
    )
    subparser.add_argument(
        "--preload-all",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Start HTTP server immediately with loading screen and preload LLM Chunker + VLM Reranker in background",
    )
    subparser.add_argument(
        "--vlm-rerank",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable optional Qwen2.5-VL reranker (default False; VLM-free Fast Reranker is used by default)",
    )
    subparser.add_argument(
        "--fast-reranker",
        type=str,
        default=None,
        choices=("lgbm_lambdarank", "training_free", "off"),
        help="VLM-free fast reranker mode (default lgbm_lambdarank when trained checkpoint exists)",
    )
    subparser.add_argument(
        "--translator",
        type=str,
        default=None,
        choices=("opus_mt", "vinai_v2", "qwen_llm", "off"),
        help="Vietnamese-to-English query translator backend (default opus_mt Apache-2.0)",
    )
    subparser.add_argument(
        "--llm-quant",
        type=str,
        default="auto",
        choices=("auto", "nf4_4bit", "fp16"),
        help="Quantization mode for Query Chunker LLM (auto uses 4-bit NF4 on <=8.5 GiB CUDA)",
    )


def build_parser() -> argparse.ArgumentParser:
    """Build top-level CLI argument parser."""
    parser = argparse.ArgumentParser(prog="videntra")
    subs = parser.add_subparsers(dest="command", required=True)

    manifests = subs.add_parser("manifests").add_subparsers(dest="action", required=True)
    check = manifests.add_parser("validate")
    check.add_argument("--all", action="store_true", required=True)
    check.add_argument("--directory", type=Path, default=Path("manifests"))

    registry = subs.add_parser("registry").add_subparsers(dest="action", required=True)
    register = registry.add_parser("import")
    register.add_argument("--directory", type=Path, default=Path("manifests"))
    register.add_argument("--database", type=Path, required=True)

    fixtures = subs.add_parser("fixtures").add_subparsers(dest="action", required=True)
    build = fixtures.add_parser("build")
    build.add_argument("--output", type=Path, required=True)
    build.add_argument("--extended", action="store_true", default=False)

    ingest = subs.add_parser("ingest")
    ingest.add_argument("--manifest", type=Path, required=True)
    ingest.add_argument("--config", type=Path, default=None)
    ingest.add_argument("--output", type=Path, required=True)
    ingest.add_argument("--resume", action="store_true", default=True)
    ingest.add_argument("--no-resume", action="store_false", dest="resume")
    ingest.add_argument("--asset-roots", type=Path, default=Path("configs/local/asset_roots.json"))
    ingest.add_argument("--audit-mode", action="store_true", default=False, help="Allow resolving paths in audit mode (for_inference=False)")

    timeline = subs.add_parser("timeline").add_subparsers(dest="action", required=True)
    inspect = timeline.add_parser("inspect")
    inspect.add_argument("--video-id", type=str, required=True)
    inspect.add_argument("--revision", type=str, default="rev_m1_1")
    inspect.add_argument("--frame-index", type=int, required=True)
    inspect.add_argument("--ledger", type=Path, default=None)

    sampling = subs.add_parser("sampling").add_subparsers(dest="action", required=True)
    compare = sampling.add_parser("compare")
    compare.add_argument("--config", type=Path, required=True)
    compare.add_argument("--output", type=Path, required=True)
    compare.add_argument("--manifest", type=Path, default=None)
    compare.add_argument("--asset-roots", type=Path, default=None)
    compare.add_argument("--audit-mode", action="store_true", default=False)

    index_parser = subs.add_parser("index").add_subparsers(dest="action", required=True)
    idx_build = index_parser.add_parser("build")
    idx_build.add_argument("--manifest", type=Path, required=True)
    idx_build.add_argument("--ingest-dir", type=Path, required=True)
    idx_build.add_argument("--output", type=Path, required=True)
    idx_build.add_argument("--model-path", type=str, default=None)
    idx_build.add_argument("--device", type=str, default=None, help="Target device: auto, cuda, or cpu (defaults to VIDENTRA_DEVICE or auto)")
    idx_build.add_argument("--mock", action="store_true", default=False)
    idx_build.add_argument("--asset-roots", type=Path, default=Path("configs/local/asset_roots.json"))
    idx_build.add_argument("--audit-mode", action="store_true", default=False)

    search_parser = subs.add_parser("search")
    search_parser.add_argument("--query", type=str, required=True)
    search_parser.add_argument("--query-id", type=str, default="q1")
    search_parser.add_argument("--index-dir", type=Path, default=None)
    search_parser.add_argument("--backend", choices=["visual", "unified"], default="visual")
    search_parser.add_argument("--db-path", type=Path)
    search_parser.add_argument("--faiss-path", type=Path)
    search_parser.add_argument("--snapshot-id", default="corpus_current")
    search_parser.add_argument("--mode", choices=["fast", "accurate"], default="fast")
    search_parser.add_argument("--ranking-mode", choices=["moment", "diverse_video"], default="moment")
    search_parser.add_argument("--top-k", type=int, default=10)
    search_parser.add_argument("--window-seconds", type=float, default=2.0)
    search_parser.add_argument("--nms-iou", type=float, default=0.5)
    search_parser.add_argument("--model-path", type=str, default=None)
    search_parser.add_argument("--device", type=str, default=None, help="Target device: auto, cuda, or cpu (defaults to VIDENTRA_DEVICE or auto)")
    search_parser.add_argument("--mock", action="store_true", default=False)
    search_parser.add_argument("--verify-relations", action="store_true", default=False, help="Attach relation graph verification to unified search results (accurate mode)")
    search_parser.add_argument("--output", type=Path, default=None)
    _add_unified_runtime_args(search_parser)

    eval_parser = subs.add_parser("evaluate")
    eval_parser.add_argument("--predictions", type=Path, required=True)
    eval_parser.add_argument("--ground-truth", type=Path, required=True)
    eval_parser.add_argument("--output", type=Path, default=None)

    serve_parser = subs.add_parser("serve")
    serve_parser.add_argument("--host", type=str, default="127.0.0.1")
    serve_parser.add_argument("--port", type=int, default=8000)
    serve_parser.add_argument("--index-dir", type=Path, default=None)
    serve_parser.add_argument("--backend", choices=["visual", "unified"], default="visual")
    serve_parser.add_argument("--db-path", type=Path)
    serve_parser.add_argument("--faiss-path", type=Path)
    serve_parser.add_argument("--ingest-dir", type=Path, default=None)
    serve_parser.add_argument("--manifest", type=Path, default=None)
    serve_parser.add_argument("--asset-roots", type=Path, default=Path("configs/local/asset_roots.json"))
    serve_parser.add_argument("--model-path", type=str, default=None)
    serve_parser.add_argument("--device", type=str, default=None, help="Target device: auto, cuda, or cpu (defaults to VIDENTRA_DEVICE or auto)")
    serve_parser.add_argument("--mock", action="store_true", default=False)
    serve_parser.add_argument("--snapshot-id", type=str, default="corpus_current")
    _add_unified_runtime_args(serve_parser)

    evidence_parser = subs.add_parser("evidence").add_subparsers(dest="action", required=True)
    ev_build = evidence_parser.add_parser("build")
    ev_build.add_argument("--manifest", type=Path, required=True)
    ev_build.add_argument("--ingest-dir", type=Path, required=True)
    ev_build.add_argument("--output", type=Path, required=True)
    ev_build.add_argument("--modalities", type=str, default="ocr,asr")
    ev_build.add_argument("--asset-roots", type=Path, default=Path("configs/local/asset_roots.json"))
    ev_build.add_argument("--audit-mode", action="store_true", default=False)
    ev_build.add_argument("--use-real-models", action="store_true", default=False)

    doctor_parser = subs.add_parser("doctor", help="Inspect Python, CUDA/GPU, package, and runtime artifact readiness")
    doctor_parser.add_argument("--db-path", type=Path, default=None)
    doctor_parser.add_argument("--faiss-path", type=Path, default=None)
    doctor_parser.add_argument("--model-dir", type=Path, default=None)
    doctor_parser.add_argument("--ltr-model-path", type=Path, default=None)
    doctor_parser.add_argument("--asset-roots", type=Path, default=None)
    doctor_parser.add_argument("--strict", action="store_true", default=False, help="Exit non-zero if required serving packages or artifacts are missing")

    ds_parser = subs.add_parser("dataset", help="Manage modular per-dataset storage under data/datasets/")
    ds_subs = ds_parser.add_subparsers(dest="action", required=True)
    for act_name in ("list", "add", "remove", "verify"):
        p_act = ds_subs.add_parser(act_name)
        p_act.add_argument("--data-root", type=Path, default=Path("data"))
        p_act.add_argument("--asset-roots", type=Path, default=Path("configs/local/asset_roots.json"))
        if act_name in ("add", "remove"):
            p_act.add_argument("--name", required=True)
        elif act_name == "verify":
            p_act.add_argument("--name", default=None)
            p_act.add_argument("--db-path", type=Path, default=None)
        if act_name == "add":
            p_act.add_argument("--description", default="")
            p_act.add_argument("--license", default="unknown")
            p_act.add_argument("--source", default="")
            p_act.add_argument("--video-pattern", default="*.mp4")
        elif act_name == "remove":
            p_act.add_argument("--yes", action="store_true", default=False)
            p_act.add_argument("--prune-processed", action="store_true", default=False)

    return parser


def main(argv=None):
    if Path(".env").is_file():
        try:
            from dotenv import load_dotenv

            load_dotenv(override=False)
        except ImportError:
            pass
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "fixtures":
            from videntra.fixtures import build_fixtures

            report = build_fixtures(args.output, include_extended=args.extended)
            output = {"fixtures_verified": len(report["fixtures"]), "output": str(args.output)}
        elif args.command == "ingest":
            output = handle_ingest(args)
        elif args.command == "timeline" and args.action == "inspect":
            output = handle_timeline_inspect(args)
        elif args.command == "sampling" and args.action == "compare":
            output = handle_sampling_compare(args)
        elif args.command == "index" and args.action == "build":
            output = handle_index_build(args)
        elif args.command == "search":
            output = handle_search(args)
        elif args.command == "evaluate":
            output = handle_evaluate(args)
        elif args.command == "serve":
            output = handle_serve(args)
        elif args.command == "evidence" and args.action == "build":
            output = handle_evidence_build(args)
        elif args.command == "doctor":
            output = handle_doctor(args)
            print(json.dumps(output, indent=2))
            return 2 if (args.strict and not output["ready_for_serving"]) else 0
        elif args.command == "dataset":
            output = handle_dataset(args)
            print(json.dumps(output, indent=2, ensure_ascii=False))
            return 2 if (args.action == "verify" and not output.get("ok", False)) else 0
        else:
            docs = validate_manifests(args.directory)
            output = {"manifests": len(docs), "records": sum(len(d["records"]) for d in docs)}
            if args.command == "registry":
                records = [
                    (d["kind"], r["video_id" if d["kind"] == "media_asset" else "dataset_id"], d["revision"], r)
                    for d in docs
                    for r in d["records"]
                ]
                with Registry(args.database) as store:
                    output["added"] = store.register_batch(records)
        print(json.dumps(output))
        return 0
    except (ValueError, OSError, KeyError, subprocess.SubprocessError) as exc:
        print(json.dumps({"error": type(exc).__name__, "detail": str(exc)}), file=sys.stderr)
        return 2
