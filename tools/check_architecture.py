#!/usr/bin/env python3
"""Architecture guardrail checker for news-auto.

Enforces pipeline isolation, syntax validity across all packages,
downstream validator decoupling, and reports complexity metrics.
Zero-dependency script (uses Python standard library only).
"""

from __future__ import annotations

import ast
from pathlib import Path
import sys
from typing import NamedTuple

# Phase 3 complete: Zero cross-agent imports are allowed.
# Format: (importer_filename, target_module_name)
LEGACY_CROSS_AGENT_ALLOWLIST: set[tuple[str, str]] = set()

# Phase 3 transition facades delegating to their internal split sub-agents
STAGE_FACADE_DELEGATIONS: dict[str, set[str]] = {
    "editor.py": {"src.agents.curator", "src.agents.scriptwriter"},
    "media.py": {"src.agents.media_scout", "src.agents.media_conform"},
}


class AgentMetrics(NamedTuple):
    filename: str
    loc: int
    max_func_loc: int
    max_complexity: int
    max_func_name: str


def compute_cyclomatic_complexity(fn_node: ast.FunctionDef | ast.AsyncFunctionDef) -> int:
    """Computes McCabe cyclomatic complexity for an AST function node.
    
    Inner functions are not recursively counted toward the outer function's complexity.
    """
    complexity = 1
    for node in ast.walk(fn_node):
        if node is not fn_node and isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if isinstance(node, (ast.If, ast.IfExp, ast.For, ast.AsyncFor, ast.While, ast.ExceptHandler, ast.With, ast.AsyncWith, ast.Assert)):
            complexity += 1
        elif isinstance(node, ast.BoolOp):
            complexity += len(node.values) - 1
        elif hasattr(ast, "match_case") and isinstance(node, ast.match_case):
            complexity += 1
    return complexity


def check_syntax(repo_root: Path) -> list[str]:
    """1. Syntax check: runs ast.parse on every .py file under src/, web_office/, tools/, and run_daily.py."""
    errors: list[str] = []
    py_files: list[Path] = []

    for sub in ("src", "web_office", "tools"):
        d = repo_root / sub
        if d.exists():
            py_files.extend(sorted(d.rglob("*.py")))

    run_daily = repo_root / "run_daily.py"
    if run_daily.exists():
        py_files.append(run_daily)

    for py_file in py_files:
        try:
            content = py_file.read_text(encoding="utf-8")
            ast.parse(content, filename=str(py_file))
        except SyntaxError as e:
            rel_path = py_file.relative_to(repo_root).as_posix()
            errors.append(f"SyntaxError in {rel_path}:{e.lineno}: {e.msg}")
        except Exception as e:
            rel_path = py_file.relative_to(repo_root).as_posix()
            errors.append(f"Error reading/parsing {rel_path}: {e}")

    return errors


def check_cross_agent_imports(repo_root: Path) -> list[str]:
    """2. Cross-agent import check:
    Inspects every src/agents/*.py file (excluding base.py and __init__.py).
    Fails if it imports another src.agents.* module, except for base.py and legacy allowlist.
    """
    errors: list[str] = []
    agents_dir = repo_root / "src" / "agents"
    if not agents_dir.exists():
        return ["Directory src/agents not found"]

    for agent_file in sorted(agents_dir.glob("*.py")):
        if agent_file.name in ("__init__.py", "base.py"):
            continue

        try:
            tree = ast.parse(agent_file.read_text(encoding="utf-8"), filename=str(agent_file))
        except Exception:
            continue

        for node in ast.walk(tree):
            imported_modules: list[str] = []
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imported_modules.append(alias.name)
            elif isinstance(node, ast.ImportFrom):
                if node.module:
                    if node.level == 0:
                        imported_modules.append(node.module)
                    elif node.level == 1:
                        # relative import inside src/agents: e.g. from .scraper import ...
                        imported_modules.append(f"src.agents.{node.module}")

            for mod in imported_modules:
                if not mod.startswith("src.agents.") and mod != "src.agents":
                    continue
                # Allowed: src.agents.base
                if mod == "src.agents.base":
                    continue

                # Normalize target module to top-level agent package name: e.g. src.agents.scraper
                mod_parts = mod.split(".")
                if len(mod_parts) >= 3:
                    target_pkg = f"src.agents.{mod_parts[2]}"
                else:
                    target_pkg = mod

                pair = (agent_file.name, target_pkg)
                is_facade_delegation = (
                    agent_file.name in STAGE_FACADE_DELEGATIONS
                    and target_pkg in STAGE_FACADE_DELEGATIONS[agent_file.name]
                )
                if pair not in LEGACY_CROSS_AGENT_ALLOWLIST and not is_facade_delegation:
                    errors.append(
                        f"Disallowed cross-agent import in {agent_file.name}: imports '{mod}' "
                        f"(not in legacy allowlist: {sorted(LEGACY_CROSS_AGENT_ALLOWLIST)})"
                    )

    return errors


def check_downstream_editor_coupling(repo_root: Path) -> list[str]:
    """3. Downstream coupling check: fails if any downstream agent imports src.utils.editor_validator."""
    errors: list[str] = []
    agents_dir = repo_root / "src" / "agents"
    if not agents_dir.exists():
        return ["Directory src/agents not found"]

    for agent_file in sorted(agents_dir.glob("*.py")):
        if agent_file.name in ("__init__.py", "editor.py", "curator.py", "scriptwriter.py"):
            continue

        try:
            tree = ast.parse(agent_file.read_text(encoding="utf-8"), filename=str(agent_file))
        except Exception:
            continue

        for node in ast.walk(tree):
            imported_modules: list[str] = []
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imported_modules.append(alias.name)
            elif isinstance(node, ast.ImportFrom):
                if node.module:
                    imported_modules.append(node.module)

            for mod in imported_modules:
                if "editor_validator" in mod:
                    errors.append(
                        f"Disallowed coupling in {agent_file.name}: imports '{mod}'. "
                        f"Downstream stages must import approval/fingerprint helpers from 'src.utils.approval_gate'."
                    )

    return errors


def collect_agent_metrics(repo_root: Path) -> list[AgentMetrics]:
    """4. Metrics summary: collects LOC, max function length, and complexity for src/agents/."""
    metrics: list[AgentMetrics] = []
    agents_dir = repo_root / "src" / "agents"
    if not agents_dir.exists():
        return metrics

    for agent_file in sorted(agents_dir.glob("*.py")):
        if agent_file.name == "__init__.py":
            continue

        content = agent_file.read_text(encoding="utf-8")
        loc = len(content.splitlines())
        max_func_loc = 0
        max_complexity = 0
        max_func_name = "-"

        try:
            tree = ast.parse(content, filename=str(agent_file))
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    fn_end = node.end_lineno or node.lineno
                    fn_loc = fn_end - node.lineno + 1
                    comp = compute_cyclomatic_complexity(node)
                    if fn_loc > max_func_loc:
                        max_func_loc = fn_loc
                    if comp > max_complexity:
                        max_complexity = comp
                        max_func_name = node.name
        except Exception:
            pass

        metrics.append(AgentMetrics(
            filename=agent_file.name,
            loc=loc,
            max_func_loc=max_func_loc,
            max_complexity=max_complexity,
            max_func_name=max_func_name,
        ))

    return metrics


def print_metrics_table(metrics: list[AgentMetrics]) -> None:
    """Prints a compact ASCII table of agent metrics."""
    print("\n--- Agent Metrics Summary (src/agents/) ---")
    header = f"{'Agent File':<16} | {'LOC':>6} | {'Max Fn LOC':>10} | {'Max Comp':>8} | {'Highest Complexity Function'}"
    print(header)
    print("-" * len(header))
    for m in metrics:
        print(f"{m.filename:<16} | {m.loc:>6} | {m.max_func_loc:>10} | {m.max_complexity:>8} | {m.max_func_name}")
    print("-" * len(header))


def run_all_checks(repo_root: Path | None = None) -> bool:
    """Executes all architecture guardrail checks. Returns True if all pass, False otherwise."""
    if repo_root is None:
        repo_root = Path(__file__).resolve().parent.parent

    print(f"Running architecture guardrail checks in {repo_root}...")

    # Check 1: Syntax
    syntax_errors = check_syntax(repo_root)
    if syntax_errors:
        print(f"\n[FAIL] Found {len(syntax_errors)} SyntaxError(s):")
        for err in syntax_errors:
            print(f"  - {err}")
    else:
        print("[PASS] Syntax check passed across all packages.")

    # Check 2: Cross-agent imports
    cross_errors = check_cross_agent_imports(repo_root)
    if cross_errors:
        print(f"\n[FAIL] Found {len(cross_errors)} cross-agent import violation(s):")
        for err in cross_errors:
            print(f"  - {err}")
    else:
        print("[PASS] Cross-agent stage isolation check passed (legacy allowlist honored).")

    # Check 3: Downstream coupling on editor_validator
    coupling_errors = check_downstream_editor_coupling(repo_root)
    if coupling_errors:
        print(f"\n[FAIL] Found {len(coupling_errors)} downstream editor_validator coupling violation(s):")
        for err in coupling_errors:
            print(f"  - {err}")
    else:
        print("[PASS] Downstream editor_validator decoupling check passed.")

    # Check 4: Metrics summary
    metrics = collect_agent_metrics(repo_root)
    print_metrics_table(metrics)

    all_passed = not (syntax_errors or cross_errors or coupling_errors)
    if all_passed:
        print("\n[PASS] All architecture guardrail checks passed successfully!")
    else:
        print("\n[FAIL] Architecture guardrail checks FAILED.")

    return all_passed


def main() -> int:
    passed = run_all_checks()
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
