"""Code search engine utilizing ripgrep with robust pure-Python fallback (Section 8.3 & Harness Phase 2)."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

from Relay.context.ignore import IgnoreRules
from Relay.security.permissions import is_path_denied


@dataclass
class SearchMatch:
    path: str
    line_number: int
    line_text: str
    context_before: list[str]
    context_after: list[str]


class CodeSearchEngine:
    """Searches codebases for keywords, regexes, and symbols."""

    def __init__(self, workspace_root: Path, deny_paths: Optional[Sequence[str]] = None):
        self.workspace_root = workspace_root.resolve()
        self.ignore_rules = IgnoreRules(self.workspace_root)
        self.deny_paths = deny_paths
        self.rg_path = shutil.which("rg")

    def search(
        self,
        query: str,
        is_regex: bool = False,
        file_glob: Optional[str] = None,
        max_results: int = 50,
        context_lines: int = 0,
        case_sensitive: Optional[bool] = None,
    ) -> list[SearchMatch]:
        """Perform search using ripgrep if available, otherwise pure Python."""
        if self.rg_path:
            try:
                return self._search_ripgrep(
                    query,
                    is_regex=is_regex,
                    file_glob=file_glob,
                    max_results=max_results,
                    context_lines=context_lines,
                    case_sensitive=case_sensitive,
                )
            except Exception:
                pass

        return self._search_python(
            query,
            is_regex=is_regex,
            file_glob=file_glob,
            max_results=max_results,
            context_lines=context_lines,
            case_sensitive=case_sensitive,
        )

    def _search_ripgrep(
        self,
        query: str,
        is_regex: bool,
        file_glob: Optional[str],
        max_results: int,
        context_lines: int,
        case_sensitive: Optional[bool],
    ) -> list[SearchMatch]:
        ctx = max(0, int(context_lines))
        cmd = [self.rg_path, "--json"]
        if ctx > 0:
            cmd.append(f"-C{ctx}")
        if not is_regex:
            cmd.append("-F")
        if case_sensitive is True:
            cmd.append("-s")
        elif case_sensitive is False:
            cmd.append("-i")
        elif not is_regex:
            # Match Python fallback default (case-insensitive for literal, case-sensitive for regex)
            cmd.append("-i")
        if file_glob:
            cmd.extend(["-g", file_glob])
        cmd.extend([query, str(self.workspace_root)])

        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
        matches: list[SearchMatch] = []
        pending_before: dict[str, list[tuple[int, str]]] = {}
        last_match_for_path: dict[str, SearchMatch] = {}

        for line in proc.stdout.splitlines():
            try:
                data = json.loads(line)
            except Exception:
                continue

            msg_type = data.get("type")
            if msg_type not in ("match", "context"):
                continue

            payload = data.get("data", {})
            path_data = payload.get("path", {}).get("text", "")
            p_obj = Path(path_data)
            full_p = p_obj if p_obj.is_absolute() else (self.workspace_root / p_obj)
            resolved_p = full_p.resolve()
            if not resolved_p.is_relative_to(self.workspace_root):
                continue
            if self.ignore_rules.is_ignored(full_p):
                continue
            if is_path_denied(full_p, self.workspace_root, self.deny_paths):
                continue

            rel_path = resolved_p.relative_to(self.workspace_root).as_posix()
            line_no = int(payload.get("line_number", 0))
            line_text = payload.get("lines", {}).get("text", "").rstrip("\r\n")

            if msg_type == "context":
                prev_match = last_match_for_path.get(rel_path)
                if prev_match is not None and 0 < line_no - prev_match.line_number <= ctx:
                    prev_match.context_after.append(line_text)
                else:
                    buf = pending_before.setdefault(rel_path, [])
                    buf.append((line_no, line_text))
                    if len(buf) > ctx:
                        buf.pop(0)
            elif msg_type == "match":
                if len(matches) >= max_results:
                    break
                before_pairs = pending_before.pop(rel_path, [])
                before_lines = [
                    txt for ln, txt in before_pairs
                    if 0 < line_no - ln <= ctx
                ]
                m = SearchMatch(
                    path=rel_path,
                    line_number=line_no,
                    line_text=line_text,
                    context_before=before_lines,
                    context_after=[],
                )
                matches.append(m)
                last_match_for_path[rel_path] = m

        return matches

    def _search_python(
        self,
        query: str,
        is_regex: bool,
        file_glob: Optional[str],
        max_results: int,
        context_lines: int,
        case_sensitive: Optional[bool],
    ) -> list[SearchMatch]:
        if case_sensitive is True:
            flags = 0
        elif case_sensitive is False:
            flags = re.IGNORECASE
        else:
            flags = 0 if is_regex else re.IGNORECASE

        try:
            pattern = re.compile(query if is_regex else re.escape(query), flags)
        except re.error:
            pattern = re.compile(re.escape(query), flags)

        ctx = max(0, int(context_lines))
        matches: list[SearchMatch] = []

        for p in sorted(self.workspace_root.rglob("*")):
            if len(matches) >= max_results:
                break
            try:
                if not p.resolve().is_relative_to(self.workspace_root):
                    continue
            except OSError:
                continue
            if not p.is_file() or self.ignore_rules.is_ignored(p):
                continue
            if is_path_denied(p, self.workspace_root, self.deny_paths):
                continue
            if file_glob and not p.match(file_glob):
                continue
            if p.stat().st_size > 1_000_000:  # Skip files > 1MB
                continue

            try:
                raw_bytes = p.read_bytes()
                if b"\x00" in raw_bytes:  # Binary file check
                    continue
                lines = raw_bytes.decode("utf-8", errors="replace").splitlines()
            except Exception:
                continue

            rel_path = p.relative_to(self.workspace_root).as_posix()
            for idx, line in enumerate(lines):
                if pattern.search(line):
                    before = lines[max(0, idx - ctx) : idx] if ctx > 0 else []
                    after = lines[idx + 1 : min(len(lines), idx + 1 + ctx)] if ctx > 0 else []
                    matches.append(
                        SearchMatch(
                            path=rel_path,
                            line_number=idx + 1,
                            line_text=line,
                            context_before=before,
                            context_after=after,
                        )
                    )
                    if len(matches) >= max_results:
                        break

        return matches
