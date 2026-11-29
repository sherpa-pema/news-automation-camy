"""Approval gate and validator fingerprinting helpers.

Breaks coupling between downstream pipeline stages and editor_validator.py.
Pure utility module with zero imports from src.agents.*.
"""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path
from typing import Any

import yaml

__all__ = [
    "compute_downstream_contracts_hash",
    "compute_script_sha256",
    "compute_script_validation_fingerprint",
    "compute_validator_fingerprint",
    "extract_script_validation_fingerprint",
    "get_imported_src_files",
    "verify_script_approval_gate",
]


def compute_script_sha256(script_path: Path | str) -> str:
    """Computes SHA-256 hex digest of a script.json file."""
    p = Path(script_path)
    return hashlib.sha256(p.read_bytes()).hexdigest()


def get_imported_src_files(
    file_path: Path,
    repo_root: Path,
    visited: set[Path] | None = None,
) -> set[Path]:
    """Recursively finds all Python modules imported from src/ by the given file."""
    if visited is None:
        visited = set()
    file_path = file_path.resolve()
    if file_path in visited or not file_path.exists():
        return visited
    visited.add(file_path)

    try:
        tree = ast.parse(file_path.read_text(encoding="utf-8"))
    except Exception:
        return visited

    for node in ast.walk(tree):
        module_name = None
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.startswith("src."):
                    module_name = alias.name
        elif isinstance(node, ast.ImportFrom):
            if node.module and node.module.startswith("src."):
                module_name = node.module

        if module_name:
            rel_parts = module_name.split(".")
            target = repo_root.joinpath(*rel_parts).with_suffix(".py")
            if target.exists():
                get_imported_src_files(target, repo_root, visited)
            else:
                target_pkg = repo_root.joinpath(*rel_parts) / "__init__.py"
                if target_pkg.exists():
                    get_imported_src_files(target_pkg, repo_root, visited)
    return visited


def compute_script_validation_fingerprint(
    validator_path: Path | str | None = None,
    config_path: Path | str | None = None,
    whitelist_path: Path | str | None = None,
    pronunciations_path: Path | str | None = None,
    repo_root: Path | str | None = None,
) -> dict[str, Any]:
    """Computes SHA-256 digests covering everything that affects script validation:
    - editor_validator.py
    - every module it imports from src/
    - editor.yaml
    - editor_whitelist.yaml
    - the sensitive-trigger lists
    - contracts/script.schema.json
    - pronunciations.yaml
    """
    if repo_root:
        root = Path(repo_root).resolve()
    else:
        root = Path(__file__).resolve().parent.parent.parent
        if not (root / "contracts").exists() and Path("contracts").exists():
            root = Path(".").resolve()

    if validator_path:
        v_path = Path(validator_path).resolve()
    else:
        v_path = (root / "src" / "utils" / "editor_validator.py").resolve()
        if not v_path.exists():
            v_path = Path(__file__).resolve()

    if config_path:
        c_path = Path(config_path).resolve()
    else:
        c_path = root / "config" / "editor.yaml"
        if not c_path.exists():
            c_path = Path("config/editor.yaml").resolve()

    if whitelist_path:
        w_path = Path(whitelist_path).resolve()
    else:
        w_path = root / "config" / "editor_whitelist.yaml"
        if not w_path.exists():
            w_path = Path("config/editor_whitelist.yaml").resolve()

    if pronunciations_path:
        p_path = Path(pronunciations_path).resolve()
    else:
        p_path = root / "config" / "pronunciations.yaml"
        if not p_path.exists():
            p_path = Path("config/pronunciations.yaml").resolve()

    v_hash = hashlib.sha256(v_path.read_bytes()).hexdigest() if v_path.exists() else ""
    c_hash = hashlib.sha256(c_path.read_bytes()).hexdigest() if c_path.exists() else ""
    w_hash = hashlib.sha256(w_path.read_bytes()).hexdigest() if w_path.exists() else ""
    p_hash = hashlib.sha256(p_path.read_bytes()).hexdigest() if p_path.exists() else ""

    st_hash = ""
    if c_path.exists():
        try:
            with open(c_path, "r", encoding="utf-8") as f:
                c_data = yaml.safe_load(f) or {}
            triggers = c_data.get("sensitive_triggers", [])
            st_bytes = json.dumps(sorted(triggers), ensure_ascii=False).encode("utf-8")
            st_hash = hashlib.sha256(st_bytes).hexdigest()
        except Exception:
            pass

    all_imported = get_imported_src_files(v_path, root)
    imported_modules_sha256: dict[str, str] = {}
    for mod_path in sorted(all_imported):
        if mod_path.resolve() == v_path.resolve():
            continue
        try:
            rel_name = mod_path.relative_to(root).as_posix()
        except ValueError:
            rel_name = mod_path.name
        mod_hash = hashlib.sha256(mod_path.read_bytes()).hexdigest()
        imported_modules_sha256[rel_name] = mod_hash

    # ONLY script.schema.json affects script validation
    script_schema_path = root / "contracts" / "script.schema.json"
    if not script_schema_path.exists() and Path("contracts/script.schema.json").exists():
        script_schema_path = Path("contracts/script.schema.json").resolve()
    script_schema_hash = (
        hashlib.sha256(script_schema_path.read_bytes()).hexdigest()
        if script_schema_path.exists()
        else ""
    )

    return {
        "validator_sha256": v_hash,
        "editor_config_sha256": c_hash,
        "editor_whitelist_sha256": w_hash,
        "sensitive_triggers_sha256": st_hash,
        "pronunciations_sha256": p_hash,
        "imported_modules_sha256": imported_modules_sha256,
        "script_schema_sha256": script_schema_hash,
    }


def compute_downstream_contracts_hash(
    repo_root: Path | str | None = None,
) -> dict[str, str]:
    """Computes SHA-256 digests for downstream schemas (recorded for information only, never blocks)."""
    if repo_root:
        root = Path(repo_root).resolve()
    else:
        root = Path(__file__).resolve().parent.parent.parent
        if not (root / "contracts").exists() and Path("contracts").exists():
            root = Path(".").resolve()

    contracts_dir = root / "contracts"
    if not contracts_dir.exists() and Path("contracts").exists():
        contracts_dir = Path("contracts").resolve()

    contracts_hash: dict[str, str] = {}
    if contracts_dir.exists():
        for s_file in sorted(contracts_dir.glob("*.schema.json")):
            try:
                rel_name = s_file.relative_to(root).as_posix()
            except ValueError:
                rel_name = s_file.name
            s_hash = hashlib.sha256(s_file.read_bytes()).hexdigest()
            contracts_hash[rel_name] = s_hash
    return contracts_hash


def compute_validator_fingerprint(
    validator_path: Path | str | None = None,
    config_path: Path | str | None = None,
    whitelist_path: Path | str | None = None,
    pronunciations_path: Path | str | None = None,
    repo_root: Path | str | None = None,
) -> dict[str, Any]:
    """Computes SHA-256 digests split into:
    - script_validation_fingerprint: validator, imported src/ modules, editor configs,
      whitelist, sensitive triggers, script.schema.json, pronunciations.yaml (GATES APPROVAL)
    - contracts_hash: downstream schemas (INFORMATIONAL ONLY, NEVER BLOCKS)
    """
    script_validation_fp = compute_script_validation_fingerprint(
        validator_path=validator_path,
        config_path=config_path,
        whitelist_path=whitelist_path,
        pronunciations_path=pronunciations_path,
        repo_root=repo_root,
    )
    contracts_hash = compute_downstream_contracts_hash(repo_root=repo_root)

    return {
        "script_validation_fingerprint": script_validation_fp,
        "contracts_hash": contracts_hash,
    }


def extract_script_validation_fingerprint(fp: dict[str, Any] | None) -> dict[str, Any]:
    """Extracts the 7 script validation components that gate approval, regardless of whether
    fp is in the new split structure or legacy flat structure."""
    if not fp or not isinstance(fp, dict):
        return {}
    if "script_validation_fingerprint" in fp and isinstance(fp["script_validation_fingerprint"], dict):
        return fp["script_validation_fingerprint"]
    return {
        "validator_sha256": fp.get("validator_sha256", ""),
        "editor_config_sha256": fp.get("editor_config_sha256", ""),
        "editor_whitelist_sha256": fp.get("editor_whitelist_sha256", ""),
        "sensitive_triggers_sha256": fp.get("sensitive_triggers_sha256", ""),
        "pronunciations_sha256": fp.get("pronunciations_sha256", ""),
        "imported_modules_sha256": fp.get("imported_modules_sha256", {}),
        "script_schema_sha256": fp.get("script_schema_sha256") or fp.get("schemas_sha256", {}).get("contracts/script.schema.json", ""),
    }


def verify_script_approval_gate(
    app_data: dict[str, Any],
    current_fp: dict[str, Any] | None = None,
) -> tuple[bool, str | None]:
    """Verifies that the script approval gate passes.
    Only compares script_validation_fingerprint.
    Contracts hash for downstream schemas is recorded for information only and never blocks.
    """
    if current_fp is None:
        current_fp = compute_validator_fingerprint()
    app_fp = app_data.get("validator_fingerprint")
    if not app_fp:
        return False, "Missing validator_fingerprint in approval.json"

    req_fp = extract_script_validation_fingerprint(app_fp)
    cur_fp = extract_script_validation_fingerprint(current_fp)

    for key, cur_val in cur_fp.items():
        req_val = req_fp.get(key)
        if req_val != cur_val:
            return False, f"Fingerprint mismatch on {key}: approved {req_val} != current {cur_val}"
    return True, None
