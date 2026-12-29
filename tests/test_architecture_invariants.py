"""AST and dual-order import architecture invariants (P4)."""
from __future__ import annotations

import ast
from collections import defaultdict
from pathlib import Path
import subprocess
import sys

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_ROOT = _REPO_ROOT / "src" / "videntra"


def _path_to_mod(p: Path) -> str:
    rel = p.relative_to(_REPO_ROOT / "src").with_suffix("")
    parts = list(rel.parts)
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def _scan_internal_graph() -> tuple[dict[str, set[str]], list[tuple[str, int, str]]]:
    src_files = sorted(_SRC_ROOT.rglob("*.py"))
    mod_to_path = {_path_to_mod(p): p for p in src_files}
    graph: dict[str, set[str]] = defaultdict(set)
    reverse_script_imports: list[tuple[str, int, str]] = []

    for p in src_files:
        mod = _path_to_mod(p)
        tree = ast.parse(p.read_text(encoding="utf-8"), filename=str(p))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    name = alias.name
                    if name == "scripts" or name.startswith("scripts.") or name == "experiments" or name.startswith("experiments."):
                        reverse_script_imports.append((str(p.relative_to(_REPO_ROOT)), node.lineno, name))
                    if name in mod_to_path and name != mod:
                        graph[mod].add(name)
            elif isinstance(node, ast.ImportFrom):
                if node.level > 0:
                    pkg_parts = mod.split(".") if p.name == "__init__.py" else mod.split(".")[:-1]
                    base_parts = pkg_parts[: len(pkg_parts) - (node.level - 1)]
                    base = ".".join(base_parts + ([node.module] if node.module else []))
                else:
                    base = node.module or ""
                if base == "scripts" or base.startswith("scripts.") or base == "experiments" or base.startswith("experiments."):
                    reverse_script_imports.append((str(p.relative_to(_REPO_ROOT)), node.lineno, base))
                if base in mod_to_path and base != mod:
                    graph[mod].add(base)
                for alias in node.names:
                    sub = f"{base}.{alias.name}" if base else alias.name
                    if sub in mod_to_path and sub != mod:
                        graph[mod].add(sub)
    return graph, reverse_script_imports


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
        for w in graph.get(v, ()):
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

    for n in nodes:
        if n not in index:
            strongconnect(n)
    return sccs


def test_src_videntra_has_no_circular_dependencies() -> None:
    graph, _ = _scan_internal_graph()
    all_mods = sorted({_path_to_mod(p) for p in _SRC_ROOT.rglob("*.py")})
    sccs = _find_sccs(all_mods, graph)
    assert sccs == [], f"Circular dependencies detected in src/videntra: {sccs}"


def test_src_videntra_never_imports_scripts_or_experiments() -> None:
    _, bad = _scan_internal_graph()
    assert bad == [], f"Reverse imports from src/videntra into scripts/experiments: {bad}"


def test_modal_worker_and_app_functions_are_acyclic() -> None:
    worker_tree = ast.parse((_REPO_ROOT / "scripts" / "modal_videntra_worker.py").read_text(encoding="utf-8"))
    for node in ast.walk(worker_tree):
        if isinstance(node, ast.ImportFrom) and node.module and "modal_app_functions" in node.module:
            raise AssertionError(f"modal_videntra_worker.py still imports modal_app_functions at line {node.lineno}")
        if isinstance(node, ast.Import):
            for alias in node.names:
                if "modal_app_functions" in alias.name:
                    raise AssertionError(f"modal_videntra_worker.py still imports modal_app_functions at line {node.lineno}")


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
