"""Unified context builder with token budgeting and precedence ordering (Section 10.3)."""

from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional

from Relay.config.schemas import ElisionConfig
from Relay.context.elision import ElisionState, build_model_view_with_stats
from Relay.context.instructions import InstructionLoader
from Relay.context.project import ProjectDiscovery
from Relay.context.tokenizer import TokenBudget, TokenEstimator
from Relay.providers.base import ModelMessage


class ContextBuilder:
    """Assembles the final context payload for a turn adhering to token budgets."""

    def __init__(
        self,
        workspace_root: Path,
        budget: Optional[TokenBudget] = None,
        elision_config: Optional[ElisionConfig] = None,
    ):
        self.workspace_root = workspace_root.resolve()
        self.budget = budget or TokenBudget()
        self.elision_config = elision_config or ElisionConfig()
        self.last_elided_count: int = 0
        self.discovery = ProjectDiscovery(self.workspace_root)
        self.instruction_loader = InstructionLoader(self.workspace_root)

    def build_system_prompt(self, base_system_prompt: str) -> str:
        """Compose stable system prompt with project instructions and static environment details.

        Volatile per-turn data (timestamps, dirty files, modified files) is excluded here so
        positions 1-3 of every ModelRequest stay byte-identical for prompt prefix caching.
        """
        parts = [base_system_prompt.strip()]

        # 1. Project instructions (AGENTS.md)
        instructions = self.instruction_loader.load_instructions()
        if instructions:
            parts.append(instructions)

        # 2. Static environment metadata (no timestamps or dirty working-tree lists)
        info = self.discovery.discover()
        env_lines = [
            "<environment>",
            f"workspace: {self.workspace_root.as_posix()}",
            "shell: bash (use forward slashes '/' for all file paths, even on Windows; commands already run inside workspace root)",
        ]
        for venv_name in (".venv", "venv"):
            if (self.workspace_root / venv_name).is_dir():
                env_lines.append(
                    f"virtualenv: {venv_name} (prioritized on PATH; invoke python directly or via {venv_name}/Scripts/python.exe on Windows / {venv_name}/bin/python on POSIX)"
                )
                break
        if info.git_branch:
            env_lines.append(f"git_branch: {info.git_branch}")
        if info.languages:
            env_lines.append(f"languages: {', '.join(info.languages)}")
        if info.test_commands:
            env_lines.append(f"test_commands: {', '.join(info.test_commands)}")
        env_lines.append("</environment>")

        parts.append("\n".join(env_lines))
        return "\n\n".join(parts)

    def build_volatile_context(
        self,
        changed_files: Optional[List[str]] = None,
        extra_blocks: Optional[List[str]] = None,
    ) -> str:
        """Build volatile trailing context (timestamp, modified files, retrieved snippets)."""
        lines = [
            "<runtime-context>",
            f"time: {datetime.now(timezone.utc):%Y-%m-%d %H:%M UTC}",
        ]
        if changed_files:
            lines.append(f"modified_files: {', '.join(changed_files)}")
        lines.append("</runtime-context>")
        blocks = ["\n".join(lines)]
        for blk in extra_blocks or []:
            if blk and blk.strip():
                blocks.append(blk.strip())
        return "\n\n".join(blocks)

    def fit_messages(
        self,
        system_prompt: str,
        messages: List[ModelMessage],
        max_prompt_tokens: Optional[int] = None,
        elision_state: Optional[ElisionState] = None,
        force_elision: bool = False,
        volatile_context: Optional[str] = None,
    ) -> List[ModelMessage]:
        """Apply non-mutating stale-content elision and trim messages to fit token budget."""
        elision_res = build_model_view_with_stats(
            messages,
            state=elision_state,
            cfg=self.elision_config,
            force_pass=force_elision,
        )
        self.last_elided_count = elision_res.elided_count
        source_messages = elision_res.messages

        if volatile_context and volatile_context.strip():
            # Attach volatile context only onto a trailing user message (position 5) so
            # mid-turn tool loops stay strictly append-only and never split tool_result turns.
            if source_messages and source_messages[-1].role == "user":
                last_msg = source_messages[-1]
                sep = "\n\n" if last_msg.content else ""
                source_messages[-1] = last_msg.model_copy(
                    update={"content": f"{last_msg.content}{sep}{volatile_context.strip()}"}
                )

        budget = max_prompt_tokens or self.budget.max_prompt_budget
        system_tokens = TokenEstimator.estimate_text(system_prompt)
        available = budget - system_tokens

        # Always keep system prompt
        fit: List[ModelMessage] = [ModelMessage(role="system", content=system_prompt)]

        # Walk backwards from most recent message
        accumulated: List[ModelMessage] = []
        tokens_spent = 0

        for m in reversed(source_messages):
            cost = TokenEstimator.estimate_messages([m])
            if tokens_spent + cost > available and accumulated:
                break
            accumulated.append(m)
            tokens_spent += cost

        trimmed = list(reversed(accumulated))
        # Never start trimmed history with an orphaned tool result whose assistant call was cut off
        while trimmed and trimmed[0].role == "tool":
            trimmed.pop(0)

        fit.extend(trimmed)
        return fit
