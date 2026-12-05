"""Tests for Harness Phase 11 (local gates): Architecture vendor-neutrality and SQLite migration equivalence."""

from __future__ import annotations

import ast
import re
import sqlite3
from pathlib import Path
from typing import Dict, List, Tuple

from Relay.storage.database import Database

REPO_ROOT = Path(__file__).resolve().parents[2]

PROTECTED_DIRS = (
    REPO_ROOT / "Relay" / "agent",
    REPO_ROOT / "Relay" / "tools",
    REPO_ROOT / "Relay" / "context",
    REPO_ROOT / "Relay" / "security",
)

FORBIDDEN_IMPORT_PREFIXES = (
    "Relay.providers.openai_compatible",
    "Relay.providers.anthropic_adapter",
    "Relay.providers.gemini_adapter",
    "Relay.providers.openrouter_adapter",
    "Relay.providers.groq_adapter",
    "Relay.providers.ollama_adapter",
    "openai",
    "anthropic",
    "groq",
    "google.generativeai",
    "google.genai",
)


def find_vendor_leakage(directories: Tuple[Path, ...]) -> List[str]:
    """Parse AST imports in core architecture packages and report any vendor adapter or SDK imports."""
    violations: List[str] = []
    for base_dir in directories:
        if not base_dir.is_dir():
            continue
        for py_file in sorted(base_dir.rglob("*.py")):
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            rel = py_file.relative_to(base_dir.parent) if (base_dir.parent in py_file.parents) else py_file.name
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if any(
                            alias.name == prefix or alias.name.startswith(prefix + ".")
                            for prefix in FORBIDDEN_IMPORT_PREFIXES
                        ):
                            violations.append(f"{rel}:{node.lineno} imports '{alias.name}'")
                elif isinstance(node, ast.ImportFrom) and node.module:
                    mod = node.module
                    if any(
                        mod == prefix or mod.startswith(prefix + ".")
                        for prefix in FORBIDDEN_IMPORT_PREFIXES
                    ):
                        violations.append(f"{rel}:{node.lineno} imports from '{mod}'")
                    elif mod == "Relay.providers":
                        for alias in node.names:
                            if alias.name.endswith("Provider") and alias.name not in ("BaseProvider", "LLMProvider"):
                                violations.append(f"{rel}:{node.lineno} imports vendor '{alias.name}' from Relay.providers")
    return violations


def test_no_vendor_leakage_in_core_layers(tmp_path: Path):
    """Core layers (agent, tools, context, security) must never import vendor adapters or vendor SDKs."""
    violations = find_vendor_leakage(PROTECTED_DIRS)
    assert violations == [], "Vendor leakage detected:\n" + "\n".join(violations)

    # Confirm detector catches both adapter imports and SDK imports in a synthetic tree
    bad_dir = tmp_path / "Relay" / "agent"
    bad_dir.mkdir(parents=True)
    (bad_dir / "leak.py").write_text(
        "import openai\nfrom Relay.providers.anthropic_adapter import AnthropicProvider\n",
        encoding="utf-8",
    )
    caught = find_vendor_leakage((bad_dir,))
    assert len(caught) == 2


def _inspect_sqlite_schema(db_path: Path) -> Dict[str, object]:
    """Capture normalized sqlite_master DDL and PRAGMA metadata for every table and index."""
    conn = sqlite3.connect(str(db_path))
    try:
        objects: List[Tuple[str, str, str]] = []
        rows = conn.execute(
            "SELECT type, name, sql FROM sqlite_master "
            "WHERE type IN ('table', 'index') AND name NOT LIKE 'sqlite_%' "
            "ORDER BY type, name"
        ).fetchall()
        table_names: List[str] = []
        for obj_type, name, sql in rows:
            cleaned = re.sub(r"\s+", " ", (sql or "")).strip()
            norm_sql = re.sub(r"\s*([(),])\s*", r"\1", cleaned)
            objects.append((obj_type, name, norm_sql))
            if obj_type == "table":
                table_names.append(name)

        columns: Dict[str, List[Tuple[str, str, int, object, int]]] = {}
        indexes: Dict[str, List[Tuple[str, int, str]]] = {}
        foreign_keys: Dict[str, List[Tuple[str, str, str, str]]] = {}
        for tname in table_names:
            cols = conn.execute(f"PRAGMA table_info({tname})").fetchall()
            columns[tname] = [(c[1], c[2], c[3], c[4], c[5]) for c in cols]
            idxs = conn.execute(f"PRAGMA index_list({tname})").fetchall()
            indexes[tname] = sorted((i[1], i[2], i[3]) for i in idxs)
            fks = conn.execute(f"PRAGMA foreign_key_list({tname})").fetchall()
            foreign_keys[tname] = sorted((f[2], f[3], f[4], f[6]) for f in fks)
        return {
            "objects": objects,
            "columns": columns,
            "indexes": indexes,
            "foreign_keys": foreign_keys,
        }
    finally:
        conn.close()


def _apply_migrations_up_to(db_path: Path, max_version: int) -> None:
    migrations_dir = REPO_ROOT / "Relay" / "storage" / "migrations"
    db = Database(db_path)
    with db.transaction() as conn:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS schema_migrations (version INTEGER PRIMARY KEY, name TEXT NOT NULL, applied_at TEXT NOT NULL)"
        )
        for mf in sorted(migrations_dir.glob("*.sql")):
            ver_str, _, name = mf.stem.partition("_")
            if not ver_str.isdigit():
                continue
            ver = int(ver_str)
            if ver <= max_version:
                conn.executescript(mf.read_text(encoding="utf-8"))
                conn.execute(
                    "INSERT INTO schema_migrations (version, name, applied_at) VALUES (?, ?, '2026-01-01T00:00:00Z')",
                    (ver, name),
                )


def test_schema_migrations_equivalence_fresh_vs_incremental(tmp_path: Path):
    """Applying all migrations to an empty DB yields identical schema to migrating earlier releases forward."""
    fresh_db_path = tmp_path / "fresh.db"
    Database(fresh_db_path).run_migrations()
    fresh_schema = _inspect_sqlite_schema(fresh_db_path)

    for prev_ver in (1, 2, 3):
        inc_path = tmp_path / f"from_v{prev_ver}.db"
        _apply_migrations_up_to(inc_path, max_version=prev_ver)
        with Database(inc_path).transaction() as conn:
            conn.execute(
                "INSERT INTO sessions (id, workspace, provider, model, title, created_at, updated_at, status) "
                "VALUES ('s1', '/tmp/ws', 'openai', 'gpt-4o', 'Legacy', 't0', 't0', 'active')"
            )
            conn.execute(
                "INSERT INTO events (id, session_id, correlation_id, event_type, payload, created_at) "
                "VALUES ('e1', 's1', 'c1', 'legacy_event', '{}', 't0')"
            )

        Database(inc_path).run_migrations()
        inc_schema = _inspect_sqlite_schema(inc_path)
        assert inc_schema == fresh_schema, f"Schema mismatch after migrating from v{prev_ver}"

        with Database(inc_path).transaction() as conn:
            row = conn.execute("SELECT seq, parent_correlation_id FROM events WHERE id = 'e1'").fetchone()
            assert row["seq"] == 0
            assert row["parent_correlation_id"] is None
