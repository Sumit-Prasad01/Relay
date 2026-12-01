"""Structured in-session todo planning tool (Harness Phase 3.1)."""

from __future__ import annotations

from typing import Any

from Relay.tools.base import BaseTool, ToolResult

_VALID_STATUSES = ("pending", "in_progress", "completed")


class TodoWriteTool(BaseTool):
    name = "todo_write"
    description = (
        "Replace the session planning checklist with an ordered list of {id, content, status} items "
        "(use for tasks with 3+ steps; keep at most one item 'in_progress')."
    )
    category = "read"
    parameters = {
        "type": "object",
        "properties": {
            "todos": {
                "type": "array",
                "description": "Full replacement list of todo items",
                "items": {
                    "type": "object",
                    "properties": {
                        "id": {"type": "string", "description": "Short unique step identifier"},
                        "content": {"type": "string", "description": "Actionable step description"},
                        "status": {
                            "type": "string",
                            "enum": ["pending", "in_progress", "completed"],
                            "description": "Current step status",
                        },
                    },
                    "required": ["id", "content", "status"],
                },
            }
        },
        "required": ["todos"],
    }

    def run(self, arguments: dict[str, Any], context: Any) -> ToolResult:
        raw_todos = arguments.get("todos")
        if not isinstance(raw_todos, list):
            return ToolResult.failure(
                code="invalid_arguments",
                message="todos must be a list of {id, content, status} objects.",
                hint="Pass a JSON array of todo items.",
            )

        normalized: list[dict[str, str]] = []
        seen_ids: set[str] = set()
        in_progress_count = 0

        for idx, item in enumerate(raw_todos, start=1):
            item_id = str(item.get("id", "")).strip()
            content = str(item.get("content", "")).strip()
            status = str(item.get("status", "")).strip()

            if not item_id or not content:
                return ToolResult.failure(
                    code="invalid_arguments",
                    message=f"Todo item #{idx} must have non-empty 'id' and 'content'.",
                    hint="Provide short unique id and clear description for every todo item.",
                )
            if item_id in seen_ids:
                return ToolResult.failure(
                    code="invalid_arguments",
                    message=f"Duplicate todo id '{item_id}'.",
                    hint="Ensure every todo item has a unique id.",
                )
            if status not in _VALID_STATUSES:
                return ToolResult.failure(
                    code="invalid_arguments",
                    message=f"Invalid todo status '{status}' for item '{item_id}'.",
                    hint="Use one of: pending, in_progress, completed.",
                )
            if status == "in_progress":
                in_progress_count += 1
            seen_ids.add(item_id)
            normalized.append({"id": item_id, "content": content, "status": status})

        if in_progress_count > 1:
            return ToolResult.failure(
                code="invalid_arguments",
                message=f"Found {in_progress_count} 'in_progress' todo items; at most 1 is allowed.",
                hint="Mark only the current active step as 'in_progress'.",
            )

        target_todos = getattr(context, "todos", None)
        if isinstance(target_todos, list):
            target_todos[:] = normalized

        counts = {s: sum(1 for t in normalized if t["status"] == s) for s in _VALID_STATUSES}
        summary = (
            f"Updated checklist ({len(normalized)} item(s): "
            f"{counts['completed']} completed, {counts['in_progress']} in_progress, {counts['pending']} pending)."
        )
        return ToolResult(
            content=summary,
            success=True,
            metadata={"todos": normalized, "counts": counts},
        )
