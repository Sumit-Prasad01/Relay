"""Unified context builder with capped discovery/retrieval budgets and precedence ordering (Section 10.3 & Token Plan Phase 5)."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional

from Relay.config.schemas import ContextConfig, ElisionConfig
from Relay.context.elision import ElisionState, build_model_view_with_stats
from Relay.context.instructions import InstructionLoader
from Relay.context.project import ProjectDiscovery
from Relay.context.ranking import RelevanceRanker
from Relay.context.tokenizer import TokenBudget, TokenEstimator
from Relay.integrations.skills import SkillManager
from Relay.providers.base import ModelMessage


class ContextBuilder:
    """Assembles the final context payload for a turn adhering to token budgets."""

    def __init__(
        self,
        workspace_root: Path,
        budget: Optional[TokenBudget] = None,
        elision_config: Optional[ElisionConfig] = None,
        context_config: Optional[ContextConfig] = None,
    ):
        self.workspace_root = workspace_root.resolve()
        self.context_config = context_config or ContextConfig(elision=elision_config or ElisionConfig())
        self.elision_config = elision_config or self.context_config.elision
        self.budget = budget or TokenBudget(
            discovery_max_pct=self.context_config.discovery_max_pct,
            discovery_max_tokens=self.context_config.discovery_max_tokens,
            retrieval_max_pct=self.context_config.retrieval_max_pct,
            retrieval_max_tokens=self.context_config.retrieval_max_tokens,
        )
        self.last_elided_count: int = 0
        self.discovery = ProjectDiscovery(self.workspace_root)
        self.instruction_loader = InstructionLoader(self.workspace_root)
        self.ranker = RelevanceRanker(self.workspace_root)
        self.skill_manager = SkillManager(self.workspace_root)

    def build_system_prompt(self, base_system_prompt: str) -> str:
        """Compose stable system prompt with capped project instructions and static environment details.

        Volatile per-turn data (timestamps, dirty files, modified files) is excluded here so
        positions 1-3 of every ModelRequest stay byte-identical for prompt prefix caching.
        """
        parts = [base_system_prompt.strip()]

        # 1. Static environment metadata (no timestamps or dirty working-tree lists)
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
        env_block = "\n".join(env_lines)

        # 2. Project instructions (AGENTS.md) & metadata-only skills, bounded by discovery_cap
        discovery_cap = self.context_config.effective_discovery_cap(self.budget.max_context_tokens)
        env_tokens = TokenEstimator.estimate_text(env_block)
        remaining_budget = max(0, discovery_cap - env_tokens)

        skills_budget = min(getattr(self.context_config, "max_skills_tokens", 300), remaining_budget)
        skills_block = self.skill_manager.format_skills_for_prompt(max_tokens=skills_budget) if skills_budget >= 20 else ""
        if skills_block:
            remaining_budget = max(0, remaining_budget - TokenEstimator.estimate_text(skills_block))

        instructions = self.instruction_loader.load_instructions(max_tokens=remaining_budget)
        if instructions:
            parts.append(instructions)
        if skills_block:
            parts.append(skills_block)

        parts.append(env_block)
        return "\n\n".join(parts)

    def build_retrieved_context(
        self,
        user_query: str,
        recent_files: Optional[List[str]] = None,
    ) -> Optional[str]:
        """Run quality-gated snippet retrieval bounded by retrieval_cap."""
        if not user_query or not user_query.strip():
            return None
        retrieval_cap = self.context_config.effective_retrieval_cap(self.budget.max_context_tokens)
        snippets = self.ranker.retrieve_snippets(
            user_query,
            recent_files=recent_files,
            max_tokens=retrieval_cap,
            min_score=self.context_config.retrieval_min_score,
            max_snippet_lines=self.context_config.retrieval_max_snippet_lines,
        )
        if not snippets:
            return None
        body = "\n\n".join(s.content for s in snippets)
        return f"<retrieved-context>\n{body}\n</retrieved-context>"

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
        elision_config: Optional[ElisionConfig] = None,
    ) -> List[ModelMessage]:
        """Apply non-mutating stale-content elision and trim messages to fit token budget."""
        elision_res = build_model_view_with_stats(
            messages,
            state=elision_state,
            cfg=elision_config or self.elision_config,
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
