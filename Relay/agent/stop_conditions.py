"""Stop conditions and safety limit evaluators for agent execution (Section 7.3)."""

from typing import Optional, Tuple
from Relay.agent.state import AgentState
from Relay.config.schemas import AgentConfig


class StopConditionEvaluator:
    """Evaluates whether an active agent loop should terminate."""

    @staticmethod
    def evaluate(
        state: AgentState,
        turn_tool_calls: int,
        elapsed_seconds: float,
        config: AgentConfig,
        max_context_tokens_override: Optional[int] = None,
    ) -> Optional[Tuple[str, str]]:
        """
        Evaluate stop conditions.
        Returns (reason_code, human_message) if execution must stop, else None.
        """
        # 1. User cancellation
        if state.is_cancelled:
            return ("cancelled", "Execution cancelled by user.")

        # 2. Maximum iterations
        if state.iteration_count >= config.max_iterations:
            return (
                "max_iterations",
                f"Reached maximum allowed iterations ({config.max_iterations}).",
            )

        # 3. Maximum tool calls in current turn
        if turn_tool_calls >= config.max_tool_calls:
            return (
                "max_tool_calls",
                f"Exceeded maximum tool calls for this turn ({config.max_tool_calls}).",
            )

        # 4. Task wall-clock timeout
        if elapsed_seconds >= config.task_timeout_seconds:
            return (
                "task_timeout",
                f"Task exceeded execution timeout ({config.task_timeout_seconds}s).",
            )

        # 5. Context window limit (latest request prompt size, not cumulative spend)
        effective_ctx_limit = (
            min(config.max_context_tokens, max_context_tokens_override)
            if (max_context_tokens_override is not None and max_context_tokens_override > 0)
            else config.max_context_tokens
        )
        if state.context_tokens >= effective_ctx_limit:
            return (
                "token_limit",
                f"Context size ({state.context_tokens}) exceeded max_context_tokens ({effective_ctx_limit}).",
            )

        # 6. Cumulative turn spend budget (0 disables)
        if config.max_turn_spend_tokens > 0 and state.turn_spend_tokens >= config.max_turn_spend_tokens:
            return (
                "turn_token_budget",
                f"Turn token spend ({state.turn_spend_tokens}) exceeded max_turn_spend_tokens ({config.max_turn_spend_tokens}).",
            )

        return None
