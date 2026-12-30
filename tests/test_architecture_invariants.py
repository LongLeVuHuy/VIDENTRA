"""AST and dual-order import architecture invariants (P4, P7).

Static AST limitation:
    Dynamic calls such as ``importlib.import_module(var)`` or
    ``runpy.run_module(var)`` with non-literal variables cannot be resolved
    statically and are therefore outside the static import graph.
"""
from __future__ import annotations

import ast
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
import subprocess
import sys

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_ROOT = _REPO_ROOT / "src" / "videntra"


@dataclass(frozen=True, slots=True)
class ImportEdge:
    """One static import occurrence between two repository modules."""

    caller: str
    raw_target: str
    resolved_target: str
    caller_path: str
    lineno: int
    imported_names: tuple[str, ...]
    is_relative: bool = False
    is_local: bool = False
    is_bare_stem: bool = False


@dataclass(slots=True)
class RepoImportReport:
    """Structured AST import report across src/videntra, scripts, and experiments."""

    shim_targets: dict[str, str] = field(default_factory=dict)
    shim_forwarding: list[tuple[str, str]] = field(default_factory=list)
    raw_script_edges: list[ImportEdge] = field(default_factory=list)
    resolved_script_pairs: dict[tuple[str, str], set[str]] = field(default_factory=dict)
    private_symbol_edges: list[ImportEdge] = field(default_factory=list)
    src_cycles: list[list[str]] = field(default_factory=list)
    script_cycles: list[list[str]] = field(default_factory=list)
    reverse_imports: list[tuple[str, int, str]] = field(default_factory=list)
    non_shim_root_scripts: list[str] = field(default_factory=list)
    dynamic_import_note: str = (
        "Static AST cannot resolve dynamic importlib.import_module(var) or "
        "runpy.run_module(var) with non-literal variables."
    )


def _path_to_mod(p: Path, base: Path) -> str:
    rel = p.relative_to(base).with_suffix("")
    parts = list(rel.parts)
    if parts and parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def _detect_shim_target(tree: ast.Module) -> str | None:
    """Return literal ``_TARGET`` string for thin compatibility shims."""
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if (
                    isinstance(target, ast.Name)
                    and target.id == "_TARGET"
                    and isinstance(node.value, ast.Constant)
                    and isinstance(node.value.value, str)
                ):
                    return node.value.value
    return None


def _collect_local_node_ids(tree: ast.Module) -> set[int]:
    """Collect AST node ids of imports nested inside functions or methods."""
    local_ids: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for child in ast.walk(node):
                if isinstance(child, (ast.Import, ast.ImportFrom)):
                    local_ids.add(id(child))
    return local_ids


def _resolve_relative_module(mod: str, is_init: bool, level: int, module: str | None) -> str:
    pkg_parts = mod.split(".") if is_init else mod.split(".")[:-1]
    trim = max(0, level - 1)
    base_parts = pkg_parts[: len(pkg_parts) - trim] if trim else pkg_parts
    if module:
        return ".".join([*base_parts, module]) if base_parts else module
    return ".".join(base_parts)


def _find_sccs(nodes: list[str], graph: dict[str, set[str]]) -> list[list[str]]:
    index: dict[str, int] = {}
    lowlink: dict[str, int] = {}
    stack: list[str] = []
    on_stack: set[str] = set()
    sccs: list[list[str]] = []
    counter = [0]

    def strongconnect(v: str) -> None:
        index[v] = lowlink[v] = counter[0]
        counter[0] += 1
        stack.append(v)
        on_stack.add(v)
        for w in sorted(graph.get(v, ())):
            if w not in index:
                strongconnect(w)
                lowlink[v] = min(lowlink[v], lowlink[w])
            elif w in on_stack:
                lowlink[v] = min(lowlink[v], index[w])
        if lowlink[v] == index[v]:
            comp: list[str] = []
            while True:
                w = stack.pop()
                on_stack.remove(w)
                comp.append(w)
                if w == v:
                    break
            if len(comp) > 1:
                sccs.append(sorted(comp))

    for n in sorted(nodes):
        if n not in index:
            strongconnect(n)
    return sccs


def scan_repo_import_graph(repo_root: Path = _REPO_ROOT) -> RepoImportReport:
    """Scan static imports in src/videntra, scripts, and experiments."""
    report = RepoImportReport()
    src_base = repo_root / "src"
    src_root = src_base / "videntra"

    # 1. Scan src/videntra internal graph and reverse imports.
    src_graph: dict[str, set[str]] = defaultdict(set)
    src_files = sorted(src_root.rglob("*.py")) if src_root.is_dir() else []
    src_mod_to_path = {_path_to_mod(p, src_base): p for p in src_files}
    for p in src_files:
        mod = _path_to_mod(p, src_base)
        tree = ast.parse(p.read_text(encoding="utf-8-sig"), filename=str(p))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    name = alias.name
                    if name == "scripts" or name.startswith("scripts.") or name == "experiments" or name.startswith("experiments."):
                        report.reverse_imports.append((str(p.relative_to(repo_root)).replace("\\", "/"), node.lineno, name))
                    if name in src_mod_to_path and name != mod:
                        src_graph[mod].add(name)
            elif isinstance(node, ast.ImportFrom):
                if node.level > 0:
                    base = _resolve_relative_module(mod, p.name == "__init__.py", node.level, node.module)
                else:
                    base = node.module or ""
                if base == "scripts" or base.startswith("scripts.") or base == "experiments" or base.startswith("experiments."):
                    report.reverse_imports.append((str(p.relative_to(repo_root)).replace("\\", "/"), node.lineno, base))
                if base in src_mod_to_path and base != mod:
                    src_graph[mod].add(base)
                for alias in node.names:
                    sub = f"{base}.{alias.name}" if base else alias.name
                    if sub in src_mod_to_path and sub != mod:
                        src_graph[mod].add(sub)
    report.src_cycles = _find_sccs(sorted(src_mod_to_path.keys()), src_graph)

    # 2. Scan scripts/ and experiments/ (tracking shims, aliases, local/relative/stem imports).
    runner_files: list[Path] = []
    for folder in ("scripts", "experiments"):
        d = repo_root / folder
        if d.is_dir():
            runner_files.extend(sorted(d.rglob("*.py")))
    mod_to_path = {_path_to_mod(p, repo_root): p for p in runner_files}
    stem_to_root_scripts: dict[str, list[str]] = defaultdict(list)
    for mod, p in mod_to_path.items():
        if p.name != "__init__.py" and mod.startswith("scripts.") and mod.count(".") == 1:
            stem_to_root_scripts[p.stem].append(mod)

    parsed_trees: dict[str, ast.Module] = {}
    for mod, p in sorted(mod_to_path.items()):
        tree = ast.parse(p.read_text(encoding="utf-8-sig"), filename=str(p))
        parsed_trees[mod] = tree
        target = _detect_shim_target(tree)
        if target is not None:
            report.shim_targets[mod] = target
            report.shim_forwarding.append((mod, target))

    scripts_root = repo_root / "scripts"
    if scripts_root.is_dir():
        for p in sorted(scripts_root.glob("*.py")):
            if p.name == "__init__.py":
                continue
            mod = _path_to_mod(p, repo_root)
            if mod not in report.shim_targets:
                report.non_shim_root_scripts.append(p.name)

    def resolve_alias(target_mod: str) -> str:
        seen: set[str] = set()
        cur = target_mod
        while cur in report.shim_targets and cur not in seen:
            seen.add(cur)
            cur = report.shim_targets[cur]
        return cur

    script_graph: dict[str, set[str]] = defaultdict(set)
    resolved_pairs: dict[tuple[str, str], set[str]] = defaultdict(set)

    for mod, p in sorted(mod_to_path.items()):
        if mod in report.shim_targets:
            # Thin compatibility shims are tracked in shim_forwarding, not caller edges.
            continue
        tree = parsed_trees[mod]
        local_ids = _collect_local_node_ids(tree)
        rel_path = str(p.relative_to(repo_root)).replace("\\", "/")

        def record_edge(
            raw_target: str,
            lineno: int,
            names: tuple[str, ...],
            *,
            is_relative: bool,
            is_local: bool,
            is_bare_stem: bool,
        ) -> None:
            resolved = resolve_alias(raw_target)
            if resolved == mod:
                return
            edge = ImportEdge(
                caller=mod,
                raw_target=raw_target,
                resolved_target=resolved,
                caller_path=rel_path,
                lineno=lineno,
                imported_names=names,
                is_relative=is_relative,
                is_local=is_local,
                is_bare_stem=is_bare_stem,
            )
            report.raw_script_edges.append(edge)
            resolved_pairs[(mod, resolved)].update(names)
            script_graph[mod].add(resolved)
            if any(n.startswith("_") and not (n.startswith("__") and n.endswith("__")) for n in names):
                report.private_symbol_edges.append(edge)

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                is_local = id(node) in local_ids
                for alias in node.names:
                    tgt = alias.name
                    if tgt in mod_to_path and tgt != mod:
                        record_edge(tgt, node.lineno, ("*",), is_relative=False, is_local=is_local, is_bare_stem=False)
                    elif "." not in tgt and tgt in stem_to_root_scripts:
                        for cand in stem_to_root_scripts[tgt]:
                            if cand != mod:
                                record_edge(cand, node.lineno, ("*",), is_relative=False, is_local=is_local, is_bare_stem=True)
            elif isinstance(node, ast.ImportFrom):
                is_local = id(node) in local_ids
                is_rel = node.level > 0
                if is_rel:
                    base = _resolve_relative_module(mod, p.name == "__init__.py", node.level, node.module)
                else:
                    base = node.module or ""
                names = tuple(a.name for a in node.names)
                matched_sub = False
                for alias in node.names:
                    sub = f"{base}.{alias.name}" if base else alias.name
                    if sub in mod_to_path and sub != mod:
                        record_edge(sub, node.lineno, (alias.name,), is_relative=is_rel, is_local=is_local, is_bare_stem=False)
                        matched_sub = True
                if not matched_sub:
                    if base in mod_to_path and base != mod:
                        record_edge(base, node.lineno, names, is_relative=is_rel, is_local=is_local, is_bare_stem=False)
                    elif not is_rel and "." not in base and base in stem_to_root_scripts:
                        for cand in stem_to_root_scripts[base]:
                            if cand != mod:
                                record_edge(cand, node.lineno, names, is_relative=False, is_local=is_local, is_bare_stem=True)

    non_shim_nodes = sorted(m for m in mod_to_path if m not in report.shim_targets)
    report.script_cycles = _find_sccs(non_shim_nodes, script_graph)
    report.resolved_script_pairs = {k: set(v) for k, v in resolved_pairs.items()}
    return report


def check_disallowed_script_edges(
    report: RepoImportReport,
    allowlist: dict[tuple[str, str], str],
) -> list[tuple[str, str]]:
    """Return every resolved (caller, target) edge not explicitly allowlisted."""
    return sorted(pair for pair in report.resolved_script_pairs if pair not in allowlist)


# Pair-level allowlist for baseline (caller, resolved_target) edges (P7 baseline).
# P8 will eliminate these edges and shrink this dictionary to only documented exceptions.
_ALLOWED_SCRIPT_RUNNER_EDGES: dict[tuple[str, str], str] = {
    ("experiments.ablations.ablate_h1_multiscale_fusion", "experiments.activitynet.run_activitynet_grounder_upgrade"): "P8 Cluster B: activitynet stage1 helpers",
    ("experiments.ablations.eval_hcore1_hubcal_softdrop", "scripts.eval_vprg_benchmark"): "Locked SHA-256 VPRG evaluator",
    ("experiments.ablations.eval_hcore7_complementary_fusion", "experiments.ablations.eval_hcore1_hubcal_softdrop"): "P8 Cluster D: vprg ranking helpers",
    ("experiments.ablations.eval_hcore7_complementary_fusion", "experiments.activitynet.run_activitynet_grounder_upgrade"): "P8 Cluster B: split_train_clean_internal",
    ("experiments.ablations.eval_hcore7_complementary_fusion", "scripts.eval_vprg_benchmark"): "Locked SHA-256 VPRG evaluator",
    ("experiments.activitynet.capture_msr_candidate_pools", "scripts.benchmark.run_validation_benchmark"): "P8 Cluster A: load_validation_queries",
    ("experiments.activitynet.run_activitynet_grounder_upgrade", "experiments.activitynet.run_activitynet_videocomp_pipeline"): "P8 Cluster B: stage1 context/eval",
    ("experiments.activitynet.run_activitynet_grounder_upgrade", "scripts.modal_app_functions"): "Modal remote GPU dispatch",
    ("experiments.activitynet.run_activitynet_grounder_upgrade", "scripts.modal_videntra_worker"): "P8 Cluster E: normalize_media_key",
    ("experiments.activitynet.run_activitynet_videocomp_pipeline", "scripts.modal_app_functions"): "Modal remote GPU dispatch",
    ("experiments.activitynet.run_activitynet_videocomp_pipeline", "scripts.modal_videntra_worker"): "Modal worker extraction functions",
    ("experiments.activitynet.run_activitynet_videocomp_pipeline", "scripts.prepare.prepare_activitynet_videocomp_splits"): "P8 Cluster E: split_lock helper",
    ("experiments.activitynet.run_clip_vp_replay", "experiments.activitynet.capture_msr_candidate_pools"): "P8 Cluster E: apply_clip_reserve/sha256_text",
    ("experiments.activitynet.run_clip_vp_replay", "scripts.kaggle_videoprism_worker"): "P8 Cluster E: SHARD_FILENAMES",
    ("experiments.diagnostics.diagnose_entity_state_errors", "experiments.diagnostics.diagnose_core_bottlenecks"): "P8 Cluster D: chain_diagnostics",
    ("experiments.diagnostics.diagnose_v3_abcd", "scripts.benchmark.benchmark_local_unified"): "P8 Cluster A: tune queries & cuda helpers",
    ("experiments.diagnostics.diagnose_v4_full_chain", "experiments.diagnostics.diagnose_v3_abcd"): "P8 Cluster D: chain_diagnostics & telemetry",
    ("experiments.diagnostics.diagnose_v4_full_chain", "scripts.benchmark.benchmark_local_unified"): "P8 Cluster A: tune queries & cuda helpers",
    ("experiments.diagnostics.profile_deferred_768d_ab", "experiments.ablations.run_phase9_ablations"): "P8 Cluster A: hardware_info & tune200 workload",
    ("experiments.diagnostics.profile_deferred_768d_ab", "scripts.run_corrected_relocalization_ablation"): "P8 Cluster A: relocalization_metrics",
    ("scripts.ablate_single_event_boundary_refine", "experiments.ablations.ablate_h1_multiscale_fusion"): "P8 Cluster D: bucket metrics & latency stats",
    ("scripts.ablate_single_event_boundary_refine", "experiments.activitynet.run_activitynet_grounder_upgrade"): "P8 Cluster B: activitynet stage1 helpers",
    ("scripts.ablate_single_event_boundary_refine", "experiments.diagnostics.diagnose_chain_buckets"): "P8 Cluster D: diagnose_predictions_by_bucket",
    ("scripts.benchmark.benchmark_vi_translation", "scripts.eval_live_query_gap"): "P8 Cluster D: paraphrase pairs & primary selector",
    ("scripts.benchmark.benchmark_vlm_free_reranking", "experiments.ablations.ablate_h1_multiscale_fusion"): "P8 Cluster D: bucket metrics & latency stats",
    ("scripts.benchmark.benchmark_vlm_free_reranking", "scripts.train.train_fast_rerankers"): "P8 Cluster B: fast_reranker_features",
    ("scripts.benchmark_hardware_optimizations", "scripts.train_tvr_vcmr_v3"): "P8 Cluster C: TVR dataset",
    ("scripts.benchmark_hardware_optimizations", "scripts.train_tvr_vcmr_v4"): "P8 Cluster C: TVR collate",
    ("scripts.eval_phase8_evidence_reliability", "experiments.ablations.run_phase9_ablations"): "P8 Cluster A: tune200 workload",
    ("scripts.eval_phase8_evidence_reliability", "scripts.run_corrected_relocalization_ablation"): "P8 Cluster A: load_uncertainty_calibrator",
    ("scripts.eval_tvr_vcmr_v4_final", "scripts.train_tvr_vcmr_v4"): "P8 Cluster C: TVR dev eval",
    ("scripts.eval_vpg_v5_e2e", "experiments.ablations.run_phase9_ablations"): "P8 Cluster A: hardware_info & tune200 workload",
    ("scripts.eval_vpg_v5_e2e", "scripts.run_corrected_relocalization_ablation"): "P8 Cluster A: calibrator & reloc metrics",
    ("scripts.eval_vprg_dev", "scripts.eval_vprg_benchmark"): "Locked SHA-256 VPRG evaluator",
    ("scripts.evaluate.eval_full_groundtruth_comparison", "scripts.benchmark.benchmark_vlm_free_reranking"): "P8 Cluster D: zscore_array",
    ("scripts.evaluate.eval_full_groundtruth_comparison", "scripts.train.train_fast_rerankers"): "P8 Cluster B: fast_reranker_features",
    ("scripts.evaluate.eval_multiscale_vpg", "experiments.ablations.eval_hcore1_hubcal_softdrop"): "P8 Cluster D: vprg ranking helpers",
    ("scripts.evaluate.eval_multiscale_vpg", "experiments.ablations.run_phase9_ablations"): "P8 Cluster A: tune200 workload",
    ("scripts.evaluate.eval_multiscale_vpg", "experiments.diagnostics.diagnose_core_bottlenecks"): "P8 Cluster D: chain_diagnostics",
    ("scripts.evaluate.eval_multiscale_vpg", "scripts.eval_vprg_benchmark"): "Locked SHA-256 VPRG evaluator",
    ("scripts.evaluate.eval_multiscale_vpg", "scripts.train.train_vpg_transformer"): "P8 Cluster B: BACKBONE_DIMS_3BB",
    ("scripts.extract_vprg_pel_features", "scripts.modal_videntra_worker"): "Locked SHA-256 VPRG extractor calling modal worker",
    ("scripts.kaggle_videoprism_worker", "scripts.prepare.prepare_clip_vp_kaggle_bundle"): "P8 Cluster E: videoprism_recipe",
    ("scripts.modal_app_functions", "scripts.modal_videntra_worker"): "Modal app wraps modal worker functions",
    ("scripts.offline_processor", "scripts.prepare.build_e5_text_index"): "P8 Cluster E: e5_index",
    ("scripts.offline_processor", "scripts.prepare.extract_all_keyframes"): "P8 Cluster E: keyframe_io",
    ("scripts.prepare.backfill_local_dense128", "scripts.modal_videntra_worker"): "Modal worker GPU extractor",
    ("scripts.prepare.build_e5_text_index", "scripts.kaggle_multimodal_offline_worker"): "P8 Cluster E: e5_index",
    ("scripts.prepare.extract_train_clean_ext_local", "experiments.activitynet.run_activitynet_videocomp_pipeline"): "P8 Cluster B: blinded split & vocab helpers",
    ("scripts.prepare.extract_train_clean_ext_local", "scripts.modal_app_functions"): "Modal remote GPU dispatch",
    ("scripts.prepare.extract_train_clean_ext_local", "scripts.modal_videntra_worker"): "Modal worker GPU extractor",
    ("scripts.prepare.rebuild_corpus_hybrid_adaptive", "scripts.prepare.extract_all_keyframes"): "P8 Cluster E: keyframe_io",
    ("scripts.run_adaptive_grounding_experiments", "experiments.ablations.run_phase9_ablations"): "P8 Cluster A: hardware_info & tune200 workload",
    ("scripts.run_adaptive_grounding_experiments", "scripts.run_corrected_relocalization_ablation"): "P8 Cluster A: calibrator & reloc metrics",
    ("scripts.run_corrected_relocalization_ablation", "experiments.ablations.run_phase9_ablations"): "P8 Cluster A: hardware_info & tune200 workload",
    ("scripts.run_track_d_hw_parity", "scripts.train_tvr_vcmr_v3"): "P8 Cluster C: TVR dataset",
    ("scripts.run_track_d_hw_parity", "scripts.train_tvr_vcmr_v4"): "P8 Cluster C: TVR collate/optim helpers",
    ("scripts.run_vprg_dev_wave2_ablations", "scripts.eval_vprg_benchmark"): "Locked SHA-256 VPRG evaluator",
    ("scripts.run_vprg_h4_peakwin4", "scripts.eval_vprg_benchmark"): "Locked SHA-256 VPRG evaluator",
    ("scripts.run_vprg_h4_peakwin4", "scripts.train.train_vpg_transformer"): "P8 Cluster B: VPG training helpers",
    ("scripts.train.train_cross_space_text_projector", "scripts.train.train_fast_rerankers"): "P8 Cluster B: verify_zero_overlap",
    ("scripts.train.train_vpg_transformer", "experiments.activitynet.run_activitynet_grounder_upgrade"): "P8 Cluster B: activitynet stage1 helpers",
    ("scripts.train_ltr_ranker_cv", "scripts.benchmark.run_validation_benchmark"): "P8 Cluster A: load_validation_queries",
    ("scripts.train_multiscale_vpg", "experiments.activitynet.run_activitynet_grounder_upgrade"): "P8 Cluster B: DEFAULT_UPGRADE_SEED & split helper",
    ("scripts.train_multiscale_vpg", "scripts.train.train_vpg_transformer"): "P8 Cluster B: VPG training helpers",
    ("scripts.train_tvr_vcmr_v4", "scripts.train_tvr_vcmr_v3"): "P8 Cluster C: TVR dataset & collate",
}


# ---------------------------------------------------------------------------
# Repository-level architecture invariants
# ---------------------------------------------------------------------------


def test_src_videntra_has_no_circular_dependencies() -> None:
    report = scan_repo_import_graph(_REPO_ROOT)
    assert report.src_cycles == [], f"Circular dependencies detected in src/videntra: {report.src_cycles}"


def test_src_videntra_never_imports_scripts_or_experiments() -> None:
    report = scan_repo_import_graph(_REPO_ROOT)
    assert report.reverse_imports == [], f"Reverse imports from src/videntra into scripts/experiments: {report.reverse_imports}"


def test_scripts_and_experiments_have_no_circular_dependencies() -> None:
    report = scan_repo_import_graph(_REPO_ROOT)
    assert report.script_cycles == [], f"Circular dependencies detected in scripts/experiments: {report.script_cycles}"


def test_no_unlisted_script_or_runner_edges() -> None:
    report = scan_repo_import_graph(_REPO_ROOT)
    unexpected = check_disallowed_script_edges(report, _ALLOWED_SCRIPT_RUNNER_EDGES)
    assert unexpected == [], (
        "New script/runner import edge(s) detected outside pair-level allowlist: "
        f"{unexpected}"
    )


def test_modal_worker_and_app_functions_are_acyclic() -> None:
    worker_tree = ast.parse((_REPO_ROOT / "scripts" / "modal_videntra_worker.py").read_text(encoding="utf-8"))
    for node in ast.walk(worker_tree):
        if isinstance(node, ast.ImportFrom) and node.module and "modal_app_functions" in node.module:
            raise AssertionError(f"modal_videntra_worker.py still imports modal_app_functions at line {node.lineno}")
        if isinstance(node, ast.Import):
            for alias in node.names:
                if "modal_app_functions" in alias.name:
                    raise AssertionError(f"modal_videntra_worker.py still imports modal_app_functions at line {node.lineno}")


# ---------------------------------------------------------------------------
# Unit fixture tests proving AST scanner invariants (P7)
# ---------------------------------------------------------------------------


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def test_scanner_catches_cycle_through_shim(tmp_path: Path) -> None:
    _write(tmp_path / "scripts" / "__init__.py", "")
    _write(tmp_path / "experiments" / "__init__.py", "")
    _write(tmp_path / "scripts" / "shim_b.py", '_TARGET = "experiments.mod_b"\n')
    _write(tmp_path / "scripts" / "mod_a.py", "from scripts import shim_b\n")
    _write(tmp_path / "experiments" / "mod_b.py", "from scripts.mod_a import x\n")

    report = scan_repo_import_graph(tmp_path)
    assert ("scripts.shim_b", "experiments.mod_b") in report.shim_forwarding
    assert ("scripts.mod_a", "experiments.mod_b") in report.resolved_script_pairs
    assert ("experiments.mod_b", "scripts.mod_a") in report.resolved_script_pairs
    assert report.script_cycles == [["experiments.mod_b", "scripts.mod_a"]]


def test_scanner_accepts_thin_compatibility_shim_without_caller_edge(tmp_path: Path) -> None:
    _write(tmp_path / "scripts" / "__init__.py", "")
    _write(tmp_path / "experiments" / "__init__.py", "")
    _write(tmp_path / "scripts" / "legacy.py", '_TARGET = "experiments.real"\n')
    _write(tmp_path / "experiments" / "real.py", "VALUE = 1\n")

    report = scan_repo_import_graph(tmp_path)
    assert report.shim_forwarding == [("scripts.legacy", "experiments.real")]
    assert report.raw_script_edges == []
    assert report.resolved_script_pairs == {}
    assert report.non_shim_root_scripts == []


def test_scanner_flags_new_edge_even_when_total_count_shrinks(tmp_path: Path) -> None:
    _write(tmp_path / "scripts" / "__init__.py", "")
    _write(tmp_path / "scripts" / "caller.py", "from scripts.new_helper import fn\n")
    _write(tmp_path / "scripts" / "new_helper.py", "def fn(): return 1\n")

    report = scan_repo_import_graph(tmp_path)
    # Allowlist has 2 old edges, report has only 1 new edge -> MUST fail!
    old_allowlist = {
        ("scripts.old_a", "scripts.old_b"): "legacy 1",
        ("scripts.old_c", "scripts.old_d"): "legacy 2",
    }
    assert len(report.resolved_script_pairs) < len(old_allowlist)
    assert check_disallowed_script_edges(report, old_allowlist) == [
        ("scripts.caller", "scripts.new_helper")
    ]


def test_scanner_catches_local_relative_reverse_and_private_imports(tmp_path: Path) -> None:
    _write(tmp_path / "src" / "videntra" / "__init__.py", "")
    _write(tmp_path / "src" / "videntra" / "bad.py", "def f():\n    import scripts.helper\n")
    _write(tmp_path / "scripts" / "__init__.py", "")
    _write(tmp_path / "scripts" / "sub" / "__init__.py", "")
    _write(tmp_path / "scripts" / "helper.py", "def _priv(): return 1\n")
    _write(tmp_path / "scripts" / "sub" / "user.py", "def g():\n    from ..helper import _priv as p\n    return p()\n")

    report = scan_repo_import_graph(tmp_path)
    assert len(report.reverse_imports) == 1
    assert report.reverse_imports[0][2] == "scripts.helper"
    assert len(report.raw_script_edges) == 1
    edge = report.raw_script_edges[0]
    assert edge.caller == "scripts.sub.user"
    assert edge.resolved_target == "scripts.helper"
    assert edge.is_relative is True
    assert edge.is_local is True
    assert edge.imported_names == ("_priv",)
    assert report.private_symbol_edges == [edge]


# ---------------------------------------------------------------------------
# Dual-order import isolation tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("first", "second"),
    [
        ("videntra.contracts.evidence", "videntra.contracts.validation"),
        ("videntra.contracts.validation", "videntra.contracts.evidence"),
        ("videntra.localization.refine", "videntra.retrieval.alignment"),
        ("videntra.retrieval.alignment", "videntra.localization.refine"),
        ("videntra.fusion", "videntra.retrieval"),
        ("videntra.retrieval", "videntra.fusion"),
        ("videntra.pipelines", "videntra.retrieval"),
        ("videntra.retrieval", "videntra.pipelines"),
    ],
)
def test_decoupled_pairs_import_in_both_orders(first: str, second: str) -> None:
    code = f"import importlib; importlib.import_module({first!r}); importlib.import_module({second!r})"
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"{first} -> {second} failed:\n{proc.stderr}\n{proc.stdout}"


@pytest.mark.parametrize(
    ("first", "second"),
    [
        ("scripts.modal_videntra_worker", "scripts.modal_app_functions"),
        ("scripts.modal_app_functions", "scripts.modal_videntra_worker"),
    ],
)
def test_modal_modules_import_in_both_orders_with_mocked_modal(first: str, second: str) -> None:
    code = (
        "import importlib, sys, types\n"
        "m = types.ModuleType('modal')\n"
        "class _Deco:\n"
        "    def __call__(self, *a, **kw):\n"
        "        return lambda fn: fn\n"
        "class _FakeApp:\n"
        "    def __init__(self, *a, **kw): pass\n"
        "    def function(self, *a, **kw): return _Deco()\n"
        "    def local_entrypoint(self, *a, **kw): return _Deco()\n"
        "class _FakeImage:\n"
        "    @classmethod\n"
        "    def debian_slim(cls, *a, **kw): return cls()\n"
        "    def apt_install(self, *a, **kw): return self\n"
        "    def pip_install(self, *a, **kw): return self\n"
        "    def env(self, *a, **kw): return self\n"
        "    def add_local_python_source(self, *a, **kw): return self\n"
        "    def add_local_dir(self, *a, **kw): return self\n"
        "class _FakeVol:\n"
        "    @classmethod\n"
        "    def from_name(cls, *a, **kw): return cls()\n"
        "m.App = _FakeApp; m.Image = _FakeImage; m.Volume = _FakeVol\n"
        "sys.modules['modal'] = m\n"
        f"importlib.import_module({first!r})\n"
        f"importlib.import_module({second!r})\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"{first} -> {second} failed:\n{proc.stderr}\n{proc.stdout}"
