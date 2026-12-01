"""Interactive user clarification tool with safe headless fallback (Harness Phase 2.5)."""

from __future__ import annotations

import sys
from typing import Any

from Relay.cli.display import console, pause_active_status
from Relay.tools.base import BaseTool, ToolResult


class AskUserTool(BaseTool):
    name = "ask_user"
    description = (
        "Ask the user a clarifying question mid-task (interactive mode only; in headless mode make a reasonable assumption)."
    )
    category = "read"
    parameters = {
        "type": "object",
        "properties": {
            "question": {"type": "string", "description": "Clear, concise question for the user"},
            "options": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Optional suggested answer choices",
            },
        },
        "required": ["question"],
    }

    def run(self, arguments: dict[str, Any], context: Any) -> ToolResult:
        question = str(arguments["question"]).strip()
        if not question:
            return ToolResult.failure(
                code="invalid_arguments",
                message="question must be a non-empty string.",
                hint="Provide a specific clarifying question.",
            )

        headless = bool(getattr(context, "headless", False))
        is_tty = bool(sys.stdin and sys.stdin.isatty() and sys.stdout and sys.stdout.isatty())
        prompt_cb = getattr(context, "ask_user_callback", None)

        if callable(prompt_cb) and not headless:
            answer = str(prompt_cb(question, arguments.get("options"))).strip()
            return ToolResult(content=answer or "(user provided empty response)", success=True)

        if headless or not is_tty:
            return ToolResult(
                content="ask_user is not available in non-interactive mode; make a reasonable assumption and proceed.",
                success=True,
                metadata={"headless_fallback": True},
            )

        options = arguments.get("options") or []
        with pause_active_status():
            console.print(f"\n[bold cyan]? {question}[/bold cyan]")
            for idx, opt in enumerate(options, start=1):
                console.print(f"  [dim]{idx}.[/dim] {opt}")
            try:
                answer = input("Answer: ").strip()
            except (EOFError, KeyboardInterrupt):
                return ToolResult(
                    content="User did not answer; make a reasonable assumption and proceed.",
                    success=True,
                )

        if options and answer.isdigit():
            choice_idx = int(answer) - 1
            if 0 <= choice_idx < len(options):
                answer = str(options[choice_idx])

        return ToolResult(content=answer or "(user provided empty response)", success=True)
