"""Skill discovery, frontmatter/mode validation, and trusted progressive loading (Harness Phase 10.2 & Token Phase 8.4)."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, List, Optional, Tuple
import yaml

from Relay.integrations.trust import TrustStore, compute_sha256_bytes


@dataclass
class Skill:
    """Represents a discovered skill instruction module."""

    name: str
    description: str
    instructions: str
    path: Path
    allowed_tools: List[str] = field(default_factory=list)
    validation_errors: List[str] = field(default_factory=list)


class SkillManager:
    """Discovers, validates, and progressively loads workspace skills with user trust checks."""

    def __init__(
        self,
        workspace_root: Path,
        trust_store: Optional[TrustStore] = None,
        trust_prompter: Optional[Callable[[str, str], Any]] = None,
    ):
        self.workspace_root = workspace_root.resolve()
        self.trust_store = trust_store or TrustStore()
        self.trust_prompter = trust_prompter

    def _skill_files(self) -> List[Tuple[Path, str]]:
        skill_dirs = [
            self.workspace_root / ".agents" / "skills",
            self.workspace_root / ".relay" / "skills",
        ]
        found: List[Tuple[Path, str]] = []
        for base_dir in skill_dirs:
            if not base_dir.is_dir():
                continue
            for skill_folder in sorted(base_dir.iterdir()):
                if not skill_folder.is_dir():
                    continue
                skill_md = skill_folder / "SKILL.md"
                if skill_md.is_file():
                    found.append((skill_md, skill_folder.name))
        return found

    def compute_skills_hash(self) -> Optional[str]:
        """Compute canonical SHA-256 across all workspace SKILL.md files."""
        files = self._skill_files()
        if not files:
            return None
        chunks: List[bytes] = []
        for path, _ in files:
            rel = path.relative_to(self.workspace_root).as_posix().encode("utf-8")
            chunks.append(rel + b":" + path.read_bytes())
        return compute_sha256_bytes(chunks)

    def ensure_trusted(self, prompter: Optional[Callable[[str, str], Any]] = None) -> bool:
        """Require user confirmation for workspace-provided skills until trusted or changed."""
        skills_hash = self.compute_skills_hash()
        if not skills_hash:
            return True
        names = ", ".join(s.name for s in self.discover_skills()[:5]) or "workspace skills"
        return self.trust_store.ensure_trusted(
            kind="skills",
            workspace_root=self.workspace_root,
            content_hash=skills_hash,
            summary=f"Workspace skills: {names}",
            prompter=prompter or self.trust_prompter,
        )

    def discover_skills(self) -> List[Skill]:
        """Discover skills in .agents/skills/ and .relay/skills/."""
        skills: List[Skill] = []
        for skill_md, folder_name in self._skill_files():
            parsed = self._parse_skill_file(skill_md, folder_name)
            if parsed:
                skills.append(parsed)
        return skills

    def _parse_skill_file(self, path: Path, folder_name: str) -> Optional[Skill]:
        """Extract metadata, allowed_tools, and instructions from SKILL.md with frontmatter validation."""
        try:
            content = path.read_text(encoding="utf-8")
        except Exception:
            return None

        name = folder_name
        description = ""
        instructions = content
        allowed_tools: List[str] = []
        validation_errors: List[str] = []

        if content.startswith("---"):
            parts = content.split("---", 2)
            if len(parts) >= 3:
                frontmatter = parts[1].strip()
                instructions = parts[2].strip()
                try:
                    meta = yaml.safe_load(frontmatter)
                    if meta is not None and not isinstance(meta, dict):
                        validation_errors.append("YAML frontmatter must be a mapping.")
                    elif isinstance(meta, dict):
                        raw_name = meta.get("name", name)
                        if not isinstance(raw_name, str) or not raw_name.strip():
                            validation_errors.append("Frontmatter 'name' must be a non-empty string.")
                        else:
                            name = raw_name.strip()

                        if "description" in meta:
                            raw_desc = meta["description"]
                            if not isinstance(raw_desc, str):
                                validation_errors.append("Frontmatter 'description' must be a string.")
                            else:
                                description = raw_desc

                        raw_tools = meta.get("allowed_tools") if "allowed_tools" in meta else meta.get("allowed-tools")
                        if raw_tools is not None:
                            if isinstance(raw_tools, list) and all(isinstance(t, str) and t.strip() for t in raw_tools):
                                allowed_tools = [t.strip() for t in raw_tools]
                            elif isinstance(raw_tools, str) and raw_tools.strip():
                                allowed_tools = [t.strip() for t in raw_tools.split(",") if t.strip()]
                            else:
                                validation_errors.append("Frontmatter 'allowed_tools' must be a list of tool names.")
                except Exception as e:
                    validation_errors.append(f"Invalid YAML frontmatter: {e}")

        return Skill(
            name=name,
            description=description,
            instructions=instructions,
            path=path,
            allowed_tools=allowed_tools,
            validation_errors=validation_errors,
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

    def validate_skill_for_mode(
        self,
        skill: Skill,
        permission_mode: str = "ask",
        tool_registry: Optional[Any] = None,
    ) -> Optional[str]:
        """Validate frontmatter and reject skills requesting tools disallowed by current permission_mode."""
        if skill.validation_errors:
            return f"Skill '{skill.name}' has invalid frontmatter: {'; '.join(skill.validation_errors)}"

        if not skill.allowed_tools:
            return None

        from Relay.security.permissions import PermissionAction, PermissionManager

        pm = PermissionManager(self.workspace_root, mode=permission_mode, load_persisted_rules=False)
        read_fallback = {
            "read_file",
            "list_files",
            "find_files",
            "search_code",
            "git_status",
            "git_diff",
            "git_log",
            "diagnose_project",
            "get_diagnostics",
            "get_environment",
            "load_skill",
        }
        disallowed: List[str] = []
        for tname in skill.allowed_tools:
            cat = "read" if tname in read_fallback else "write"
            if tname in ("run_command", "run_tests"):
                cat = "exec"
            if tool_registry is not None:
                tool_obj = tool_registry.get_tool(tname)
                if tool_obj is not None:
                    cat = tool_obj.category
            action, _ = pm.evaluate_tool(tname, cat, {}, tainted=False)
            if action == PermissionAction.DENY:
                disallowed.append(tname)

        if disallowed:
            return (
                f"Skill '{skill.name}' requests tools not permitted in '{permission_mode}' mode: "
                f"{', '.join(disallowed)}"
            )
        return None

    def load_skill_checked(
        self,
        name: str,
        permission_mode: str = "ask",
        tool_registry: Optional[Any] = None,
        prompter: Optional[Callable[[str, str], Any]] = None,
        require_trust: bool = True,
    ) -> Tuple[Optional[Skill], Optional[str]]:
        """Validate frontmatter, permission mode ceiling, and workspace trust before loading skill body."""
        skill = self.get_skill(name)
        if skill is None:
            available = ", ".join(s.name for s in self.discover_skills()) or "none"
            return None, f"Skill '{name}' not found. Available skills: {available}."

        err = self.validate_skill_for_mode(skill, permission_mode=permission_mode, tool_registry=tool_registry)
        if err:
            return None, err

        if require_trust and not self.ensure_trusted(prompter=prompter):
            return None, (
                f"Workspace skill '{skill.name}' is untrusted or unconfirmed by user. "
                "Repo skills require confirmation before loading instructions."
            )
        return skill, None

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
        for s in skills:
            one_line = self._one_line_description(s)
            line = f"- {s.name}: {one_line}" if one_line else f"- {s.name}"
            if _within_cap([*entry_lines, line]):
                entry_lines.append(line)
            else:
                omitted = len(skills) - len(entry_lines)
                break

        if omitted > 0:
            omitted_note = f"- ... [{omitted} more skills omitted]"
            while entry_lines and not _within_cap(entry_lines, omitted_note):
                entry_lines.pop()
                omitted += 1
                omitted_note = f"- ... [{omitted} more skills omitted]"
            if _within_cap(entry_lines, omitted_note):
                entry_lines.append(omitted_note)

        if not entry_lines and (max_tokens is not None or max_chars is not None):
            minimal = "\n".join(["<skills>", f"- ... [{len(skills)} skills omitted]", "</skills>"])
            if max_chars is not None and len(minimal) > max_chars:
                return minimal[:max_chars]
            return minimal

        return "\n".join([*header_lines, *entry_lines, closing])


# Alias matching Harness Phase 10 specification
SkillLoader = SkillManager
