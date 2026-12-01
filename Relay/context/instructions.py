"""Instruction loader enforcing precedence hierarchy, token caps, and data fencing (Section 10.2 & Token Plan 5.4)."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from Relay.context.tokenizer import estimate_tokens


class InstructionLoader:
    """Discovers and formats workspace project instructions (AGENTS.md)."""

    def __init__(self, workspace_root: Path, filename: str = "AGENTS.md"):
        self.workspace_root = workspace_root.resolve()
        self.filename = filename

    def load_instructions(self, max_tokens: Optional[int] = None) -> Optional[str]:
        """Load root instructions with untrusted data fencing and optional token cap."""
        candidate = self.workspace_root / self.filename
        if not candidate.is_file():
            return None

        try:
            content = candidate.read_text(encoding="utf-8", errors="replace").strip()
            if not content:
                return None

            open_tag = f'<project-instructions path="{self.filename}">\n'
            close_tag = "\n</project-instructions>"
            wrapped = f"{open_tag}{content}{close_tag}"

            if max_tokens is not None:
                if max_tokens <= 0:
                    return None
                if estimate_tokens(wrapped) > max_tokens:
                    note = (
                        f"\n... [{self.filename} truncated to {max_tokens} token budget; "
                        "keep project instructions concise.]"
                    )
                    overhead = estimate_tokens(open_tag + close_tag + note)
                    allowed_tokens = max(0, max_tokens - overhead)
                    if allowed_tokens <= 0:
                        return None
                    allowed_chars = allowed_tokens * 4
                    kept_lines: list[str] = []
                    used_chars = 0
                    for line in content.splitlines():
                        step = len(line) + (1 if kept_lines else 0)
                        if used_chars + step > allowed_chars:
                            break
                        kept_lines.append(line)
                        used_chars += step
                    if not kept_lines:
                        kept_lines.append(content[:allowed_chars].rstrip())
                    content = "\n".join(kept_lines).rstrip() + note
                    wrapped = f"{open_tag}{content}{close_tag}"

            return wrapped
        except Exception:
            return None
