"""Skill discovery and loading from project .agents/skills/ (Section 14.2)."""

import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional
import yaml


@dataclass
class Skill:
    """Represents a discovered skill instruction module."""

    name: str
    description: str
    instructions: str
    path: Path


class SkillManager:
    """Discovers, parses, and formats project skills for injection into model prompt."""

    def __init__(self, workspace_root: Path):
        self.workspace_root = workspace_root.resolve()

    def discover_skills(self) -> List[Skill]:
        """Discover skills in .agents/skills/ and .relay/skills/."""
        skill_dirs = [
            self.workspace_root / ".agents" / "skills",
            self.workspace_root / ".relay" / "skills",
        ]
        skills: List[Skill] = []

        for base_dir in skill_dirs:
            if not base_dir.is_dir():
                continue

            for skill_folder in sorted(base_dir.iterdir()):
                if not skill_folder.is_dir():
                    continue

                skill_md = skill_folder / "SKILL.md"
                if not skill_md.is_file():
                    continue

                parsed = self._parse_skill_file(skill_md, skill_folder.name)
                if parsed:
                    skills.append(parsed)

        return skills

    def _parse_skill_file(self, path: Path, folder_name: str) -> Optional[Skill]:
        """Extract metadata and instructions from SKILL.md with optional YAML frontmatter."""
        try:
            content = path.read_text(encoding="utf-8")
        except Exception:
            return None

        name = folder_name
        description = ""
        instructions = content

        if content.startswith("---"):
            parts = content.split("---", 2)
            if len(parts) >= 3:
                frontmatter = parts[1].strip()
                instructions = parts[2].strip()
                try:
                    meta = yaml.safe_load(frontmatter)
                    if isinstance(meta, dict):
                        name = meta.get("name", name)
                        description = meta.get("description", "")
                except Exception:
                    pass

        return Skill(
            name=name,
            description=description,
            instructions=instructions,
            path=path,
        )

    def get_skill(self, name: str) -> Optional[Skill]:
        """Look up a discovered skill by exact or case-insensitive name."""
        target = (name or "").strip().lower()
        if not target:
            return None
        for skill in self.discover_skills():
            if skill.name.lower() == target:
                return skill
        return None

    @staticmethod
    def _one_line_description(skill: Skill, max_chars: int = 160) -> str:
        raw = " ".join((skill.description or "").split())
        if len(raw) > max_chars:
            return raw[: max_chars - 3].rstrip() + "..."
        return raw

    @staticmethod
    def format_skill_body(skill: Skill) -> str:
        """Render the full body of a single skill when loaded on demand."""
        header = f'<skill name="{skill.name}">'
        desc = f"Description: {skill.description}\n\n" if skill.description else ""
        return f"{header}\n{desc}{skill.instructions.strip()}\n</skill>"

    def detect_explicit_mentions(self, user_prompt: str) -> List[Skill]:
        """Return skills explicitly referenced in the user prompt (@name, /name, $name, or skill: name)."""
        if not user_prompt or not user_prompt.strip():
            return []
        skills = self.discover_skills()
        matched: List[Skill] = []
        for skill in skills:
            escaped = re.escape(skill.name)
            pat = re.compile(
                rf"(?:^|[\s,(])(?:@|/|\$|skill\s*[:=]?\s*){escaped}(?=$|[\s.,;:)!?])",
                re.IGNORECASE,
            )
            if pat.search(user_prompt):
                matched.append(skill)
        return matched

    def format_skills_for_prompt(
        self,
        max_tokens: Optional[int] = None,
        max_chars: Optional[int] = None,
    ) -> str:
        """Format discovered skills using ONLY name + one-line description, bounded by cap."""
        skills = self.discover_skills()
        if not skills:
            return ""

        from Relay.context.tokenizer import estimate_tokens

        header_lines = [
            "<skills>",
            "Available skills (call load_skill(name) to load full instructions when relevant):",
        ]
        closing = "</skills>"
        entry_lines: List[str] = []

        def _within_cap(candidate_entries: List[str], suffix: Optional[str] = None) -> bool:
            block_lines = [*header_lines, *candidate_entries]
            if suffix:
                block_lines.append(suffix)
            block_lines.append(closing)
            rendered = "\n".join(block_lines)
            if max_chars is not None and len(rendered) > max_chars:
                return False
            if max_tokens is not None and estimate_tokens(rendered) > max_tokens:
                return False
            return True

        omitted = 0
        for idx, s in enumerate(skills):
            one_line = self._one_line_description(s)
            line = f"- {s.name}: {one_line}" if one_line else f"- {s.name}"
            remaining_after = len(skills) - idx - 1
            reserve_suffix = f"- ... [{remaining_after + 1} more skills omitted]" if remaining_after > 0 else None
            if _within_cap([*entry_lines, line]):
                # Also verify if adding this line wouldn't break budget even if a trailing omitted note is later needed
                entry_lines.append(line)
            else:
                omitted = len(skills) - len(entry_lines)
                break
            _ = reserve_suffix  # readability placeholder

        if omitted > 0:
            omitted_note = f"- ... [{omitted} more skills omitted]"
            while entry_lines and not _within_cap(entry_lines, omitted_note):
                entry_lines.pop()
                omitted += 1
                omitted_note = f"- ... [{omitted} more skills omitted]"
            if _within_cap(entry_lines, omitted_note):
                entry_lines.append(omitted_note)

        if not entry_lines and (max_tokens is not None or max_chars is not None):
            # Strict fallback if cap is extremely small: emit minimal compact tag
            minimal = "\n".join(["<skills>", f"- ... [{len(skills)} skills omitted]", "</skills>"])
            if max_chars is not None and len(minimal) > max_chars:
                return minimal[:max_chars]
            return minimal

        return "\n".join([*header_lines, *entry_lines, closing])
