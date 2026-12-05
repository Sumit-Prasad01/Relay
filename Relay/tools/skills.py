"""On-demand skill loader tool with validation and trust checks (Harness Phase 10.2 & Token Phase 8.4)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from Relay.integrations.skills import SkillManager
from Relay.tools.base import BaseTool, ToolResult


class LoadSkillTool(BaseTool):
    name = "load_skill"
    description = "Load full instructions for a discovered project skill."
    category = "read"
    parameters = {
        "type": "object",
        "properties": {
            "name": {"type": "string", "description": "Skill name"},
        },
        "required": ["name"],
    }

    def run(self, arguments: dict[str, Any], context: Any) -> ToolResult:
        workspace_root = Path(getattr(context, "workspace_root", Path.cwd())).resolve()
        skill_name = str(arguments.get("name", "")).strip()
        if not skill_name:
            return ToolResult.failure(
                code="invalid_arguments",
                message="Skill name must be a non-empty string.",
                hint="Pass the name of a skill listed in <skills>.",
            )

        perm_mode = str(getattr(context, "permission_mode", "ask") or "ask")
        trust_store = getattr(context, "skill_trust_store", None)
        mgr = SkillManager(workspace_root, trust_store=trust_store)
        skill, err = mgr.load_skill_checked(
            skill_name,
            permission_mode=perm_mode,
            require_trust=True,
        )
        if err or skill is None:
            available = ", ".join(s.name for s in mgr.discover_skills()) or "none"
            code = "permission_denied" if ("not permitted" in (err or "") or "untrusted" in (err or "")) else "not_found"
            return ToolResult.failure(
                code=code,
                message=err or f"Skill '{skill_name}' not found.",
                hint=f"Available skills: {available}.",
            )

        return ToolResult(content=mgr.format_skill_body(skill), success=True)
