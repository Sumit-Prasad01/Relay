"""Relevance ranking and quality-gated snippet retrieval (Section 10.4 & Token Plan Phase 5)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from Relay.context.ignore import IgnoreRules
from Relay.context.tokenizer import estimate_tokens
from Relay.context.treesitter import CodeStructureExtractor


@dataclass
class RankedFile:
    path: str
    score: float
    reasons: list[str]


@dataclass
class RetrievedSnippet:
    path: str
    score: float
    start_line: int
    end_line: int
    content: str
    summarized: bool = False


def merge_overlapping_ranges(ranges: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Sort and merge overlapping or adjacent 1-indexed inclusive [start, end] line ranges."""
    if not ranges:
        return []
    ordered = sorted((min(a, b), max(a, b)) for a, b in ranges)
    merged: list[tuple[int, int]] = [ordered[0]]
    for start, end in ordered[1:]:
        prev_start, prev_end = merged[-1]
        if start <= prev_end + 1:
            merged[-1] = (prev_start, max(prev_end, end))
        else:
            merged.append((start, end))
    return merged


class RelevanceRanker:
    """Ranks workspace files and extracts quality-gated, deduplicated code snippets."""

    def __init__(self, workspace_root: Path):
        self.workspace_root = workspace_root.resolve()
        self.ignore_rules = IgnoreRules(self.workspace_root)

    def rank(
        self,
        user_query: str,
        recent_files: Optional[list[str]] = None,
        git_dirty_files: Optional[list[str]] = None,
        max_files: int = 10,
        min_score: float = 0.0,
    ) -> list[RankedFile]:
        scores: dict[str, float] = {}
        reasons: dict[str, list[str]] = {}

        # 1. Explicit file paths mentioned in user query
        tokens = set(re.findall(r"[\w\./\-]+\.[a-zA-Z0-9]+", user_query))
        for token in tokens:
            candidate = self.workspace_root / token
            try:
                resolved = candidate.resolve()
            except OSError:
                continue
            if resolved.is_relative_to(self.workspace_root) and candidate.is_file() and not self.ignore_rules.is_ignored(candidate):
                rel = candidate.relative_to(self.workspace_root).as_posix()
                scores[rel] = scores.get(rel, 0.0) + 10.0
                reasons.setdefault(rel, []).append("explicitly mentioned in query")

        # 2. Files referenced in recent tool calls
        for rf in recent_files or []:
            candidate = self.workspace_root / rf
            try:
                resolved = candidate.resolve()
            except OSError:
                continue
            if resolved.is_relative_to(self.workspace_root) and candidate.is_file() and not self.ignore_rules.is_ignored(candidate):
                rel = candidate.relative_to(self.workspace_root).as_posix()
                scores[rel] = scores.get(rel, 0.0) + 5.0
                reasons.setdefault(rel, []).append("recently touched in turn")

        # 3. Active git changes
        for gf in git_dirty_files or []:
            candidate = self.workspace_root / gf
            try:
                resolved = candidate.resolve()
            except OSError:
                continue
            if resolved.is_relative_to(self.workspace_root) and candidate.is_file() and not self.ignore_rules.is_ignored(candidate):
                rel = candidate.relative_to(self.workspace_root).as_posix()
                scores[rel] = scores.get(rel, 0.0) + 3.0
                reasons.setdefault(rel, []).append("modified in working tree")

        # 4. Keyword matching against file names
        query_words = {w.lower() for w in re.findall(r"[a-zA-Z0-9_]{3,}", user_query)}
        for p in sorted(self.workspace_root.rglob("*")):
            try:
                if not p.resolve().is_relative_to(self.workspace_root):
                    continue
            except OSError:
                continue
            if not p.is_file() or self.ignore_rules.is_ignored(p):
                continue
            name_lower = p.name.lower()
            rel = p.relative_to(self.workspace_root).as_posix()
            matched_words = [w for w in query_words if w in name_lower]
            if matched_words:
                scores[rel] = scores.get(rel, 0.0) + 2.0 * len(matched_words)
                reasons.setdefault(rel, []).append(f"name matches {', '.join(sorted(matched_words))}")

        ranked = [
            RankedFile(path=path, score=score, reasons=reasons.get(path, []))
            for path, score in sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
            if score >= min_score
        ]
        return ranked[:max_files]

    def retrieve_snippets(
        self,
        user_query: str,
        *,
        recent_files: Optional[list[str]] = None,
        git_dirty_files: Optional[list[str]] = None,
        max_tokens: int = 8000,
        min_score: float = 2.5,
        max_snippet_lines: int = 40,
        max_files: int = 6,
    ) -> list[RetrievedSnippet]:
        """Extract quality-gated, deduplicated, budget-bounded snippets for high-scoring files."""
        if max_tokens <= 0:
            return []

        ranked = self.rank(
            user_query,
            recent_files=recent_files,
            git_dirty_files=git_dirty_files,
            max_files=max_files,
            min_score=min_score,
        )
        if not ranked:
            return []

        query_words = [w.lower() for w in re.findall(r"[a-zA-Z0-9_]{3,}", user_query)]
        snippets: list[RetrievedSnippet] = []
        used_tokens = 0

        for rf in ranked:
            file_path = self.workspace_root / rf.path
            try:
                raw = file_path.read_bytes()
                if len(raw) > 500_000 or b"\x00" in raw[:1024]:
                    continue
                lines = raw.decode("utf-8", errors="replace").splitlines()
            except OSError:
                continue

            if not lines:
                continue

            # Find line windows matching query keywords
            raw_ranges: list[tuple[int, int]] = []
            if query_words:
                for idx, line in enumerate(lines, start=1):
                    low = line.lower()
                    if any(w in low for w in query_words):
                        raw_ranges.append((max(1, idx - 3), min(len(lines), idx + 5)))

            if not raw_ranges:
                raw_ranges = [(1, min(len(lines), max_snippet_lines))]

            merged = merge_overlapping_ranges(raw_ranges)
            total_span = sum(end - start + 1 for start, end in merged)

            if total_span > max_snippet_lines:
                summary_text = self._summarize_large_file(file_path, lines, max_snippet_lines)
                start_l, end_l = 1, len(lines)
                summarized = True
                snippet_body = summary_text
            else:
                chunks: list[str] = []
                for start, end in merged:
                    numbered = [f"{ln:>5} | {lines[ln - 1]}" for ln in range(start, end + 1)]
                    chunks.append("\n".join(numbered))
                start_l, end_l = merged[0][0], merged[-1][1]
                summarized = False
                snippet_body = "\n...\n".join(chunks)

            formatted = f"### {rf.path} (score={rf.score:.1f})\n{snippet_body}"
            cost = estimate_tokens(formatted) + 8
            if used_tokens + cost > max_tokens:
                if not snippets:
                    # Trim first snippet cleanly if even one exceeds tight cap
                    allowed_chars = max(120, (max_tokens - 16) * 4)
                    formatted = formatted[:allowed_chars].rstrip() + "\n... [truncated to retrieval cap]"
                    cost = estimate_tokens(formatted)
                    if cost <= max_tokens:
                        snippets.append(
                            RetrievedSnippet(
                                path=rf.path,
                                score=rf.score,
                                start_line=start_l,
                                end_line=end_l,
                                content=formatted,
                                summarized=True,
                            )
                        )
                break

            used_tokens += cost
            snippets.append(
                RetrievedSnippet(
                    path=rf.path,
                    score=rf.score,
                    start_line=start_l,
                    end_line=end_l,
                    content=formatted,
                    summarized=summarized,
                )
            )

        return snippets

    def _summarize_large_file(
        self,
        file_path: Path,
        lines: list[str],
        max_lines: int,
    ) -> str:
        """Emit AST symbol signatures/bodies for large Python files or bounded head lines."""
        if file_path.suffix.lower() == ".py":
            structure = CodeStructureExtractor.extract_python(file_path, relative_to=self.workspace_root)
            if structure is not None and (structure.classes or structure.functions):
                out: list[str] = ["[AST symbol summary]"]
                for cls_sym in structure.classes:
                    ln = cls_sym.line_number
                    sig = lines[ln - 1].strip() if 1 <= ln <= len(lines) else f"class {cls_sym.name}:"
                    out.append(f"{ln:>5} | {sig}")
                for fn_sym in structure.functions:
                    ln = fn_sym.line_number
                    sig = lines[ln - 1].strip() if 1 <= ln <= len(lines) else f"def {fn_sym.name}(...):"
                    out.append(f"{ln:>5} | {sig}")
                if len(out) > max_lines:
                    out = out[:max_lines] + [f"... ({len(out) - max_lines} more symbols)"]
                return "\n".join(out)

        clipped = [f"{i:>5} | {lines[i - 1]}" for i in range(1, min(len(lines), max_lines) + 1)]
        if len(lines) > max_lines:
            clipped.append(f"... [{len(lines) - max_lines} more lines omitted]")
        return "\n".join(clipped)
