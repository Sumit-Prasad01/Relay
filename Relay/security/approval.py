"""Interactive human approval handler with dropdown and custom agent feedback (Section 7.2 & 9.1)."""

import asyncio
import contextvars
import sys
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Iterator, Literal, Optional

from rich import box
from rich.markup import escape
from rich.panel import Panel
from rich.text import Text

from Relay.cli.display import ACCENT, DIM, WARNING, console, pause_active_status

ApprovalActionChoice = Literal["allow", "allow_session", "allow_workspace", "deny", "instruct"]

_HEADLESS_CTX: contextvars.ContextVar[Optional[bool]] = contextvars.ContextVar("relay_approval_headless", default=None)
_SUPPRESS_CONSOLE_CTX: contextvars.ContextVar[bool] = contextvars.ContextVar("relay_approval_suppress_console", default=False)
_SCOPE_POLICY_CTX: contextvars.ContextVar[tuple[bool, Optional[str]]] = contextvars.ContextVar(
    "relay_approval_scope_policy", default=(True, None)
)


@dataclass
class ApprovalResult:
    """Structured result from an interactive user approval prompt."""

    approved: bool
    action: ApprovalActionChoice = "deny"
    instruction: Optional[str] = None
    scope: Optional[Literal["session", "workspace"]] = None


def _has_running_loop() -> bool:
    try:
        asyncio.get_running_loop()
        return True
    except RuntimeError:
        return False


class ApprovalHandler:
    """Interactively prompts user via a dropdown (Allow / Don't Allow / Tell agent)."""

    @staticmethod
    @contextmanager
    def headless_mode(enabled: bool = True, suppress_console: bool = False) -> Iterator[None]:
        """Temporarily force non-interactive auto-deny (and optional console suppression)."""
        t1 = _HEADLESS_CTX.set(enabled)
        t2 = _SUPPRESS_CONSOLE_CTX.set(suppress_console)
        try:
            yield
        finally:
            _HEADLESS_CTX.reset(t1)
            _SUPPRESS_CONSOLE_CTX.reset(t2)

    @staticmethod
    @contextmanager
    def scope_policy(allow_persist: bool = True, suggested_rule: Optional[str] = None) -> Iterator[None]:
        """Configure whether session/workspace allow choices may be offered for the current prompt."""
        tok = _SCOPE_POLICY_CTX.set((allow_persist, suggested_rule))
        try:
            yield
        finally:
            _SCOPE_POLICY_CTX.reset(tok)

    @staticmethod
    def _prompt_dropdown_tty(
        allow_persist: bool = True,
        suggested_rule: Optional[str] = None,
    ) -> ApprovalActionChoice:
        from prompt_toolkit.formatted_text import HTML
        from prompt_toolkit.shortcuts.choice_input import ChoiceInput
        from Relay.cli.prompts import RELAY_PROMPT_STYLE

        options = [("allow", "Allow once              · Execute this operation")]
        if allow_persist:
            rule_hint = suggested_rule or "matching signature"
            options.append(("allow_session", f"Allow for this session  · {rule_hint}"))
            options.append(("allow_workspace", "Always allow in workspace · Save to .relay/permissions.toml"))
        options.append(("deny", "Don't Allow             · Reject and skip this action"))
        options.append(("instruct", "Tell agent explicitly   · Guide Relay and continue chat"))

        in_thread = _has_running_loop()
        selector = ChoiceInput(
            message=HTML("<prompt-label>Action</prompt-label> <prompt-hint>(↑/↓ navigate · Enter select)</prompt-hint>"),
            options=options,
            default="allow",
            symbol="❯",
            show_frame=True,
            mouse_support=True,
            bottom_toolbar=HTML(" <b>↑/↓</b> Move   <b>Enter</b> Confirm   <b>Ctrl+C</b> Deny "),
            style=RELAY_PROMPT_STYLE,
        )
        return selector._create_application().run(in_thread=in_thread)

    @staticmethod
    def _prompt_instruction_tty() -> str:
        from prompt_toolkit import PromptSession
        from prompt_toolkit.formatted_text import HTML
        from Relay.cli.prompts import RELAY_PROMPT_STYLE

        in_thread = _has_running_loop()
        session = PromptSession()
        text = session.prompt(
            HTML("<prompt-label>Tell Relay what to do</prompt-label> ❯ "),
            show_frame=True,
            placeholder=HTML("<placeholder>Describe how you want Relay to proceed...</placeholder>"),
            bottom_toolbar=HTML(" <b>Enter</b> Send guidance to agent   <b>Ctrl+C</b> Cancel "),
            style=RELAY_PROMPT_STYLE,
            in_thread=in_thread,
        )
        return text.strip()

    @staticmethod
    def request_approval(reason: str, command_or_path: Optional[str] = None) -> ApprovalResult:
        """Display approval panel and prompt user, or auto-deny immediately when non-interactive/no TTY."""
        forced_headless = _HEADLESS_CTX.get()
        suppress_console = _SUPPRESS_CONSOLE_CTX.get()
        stdin_ok = bool(sys.stdin and not getattr(sys.stdin, "closed", False) and sys.stdin.isatty())
        stdout_ok = bool(sys.stdout and not getattr(sys.stdout, "closed", False) and sys.stdout.isatty())
        is_tty = stdin_ok and stdout_ok

        if forced_headless is True or not is_tty:
            if not suppress_console:
                with pause_active_status():
                    console.print(
                        f"[{WARNING}]✖ Auto-denied (non-interactive / no TTY):[/{WARNING}] "
                        f"{escape(reason)}"
                        + (f" [{DIM}]({escape(command_or_path)})[/{DIM}]" if command_or_path else "")
                    )
            return ApprovalResult(approved=False, action="deny")

        with pause_active_status():
            console.print()
            title = Text(" ⚠ Approval Required ", style=f"bold {WARNING}")
            body = Text(f"{reason}", style="bold #f8fafc")
            if command_or_path:
                body.append(f"\nTarget: {command_or_path}", style=DIM)

            console.print(
                Panel(
                    body,
                    title=title,
                    box=box.ROUNDED,
                    border_style=WARNING,
                    padding=(0, 2),
                    expand=False,
                )
            )

            allow_persist, suggested_rule = _SCOPE_POLICY_CTX.get()
            try:
                action = ApprovalHandler._prompt_dropdown_tty(
                    allow_persist=allow_persist,
                    suggested_rule=suggested_rule,
                )
            except (EOFError, KeyboardInterrupt):
                action = "deny"

            if action == "allow":
                console.print(f"[{DIM}]✓ Approved once: {escape(command_or_path or reason)}[/{DIM}]")
                return ApprovalResult(approved=True, action="allow")

            if action == "allow_session" and allow_persist:
                console.print(f"[{DIM}]✓ Approved for session: {escape(suggested_rule or command_or_path or reason)}[/{DIM}]")
                return ApprovalResult(approved=True, action="allow_session", scope="session")

            if action == "allow_workspace" and allow_persist:
                console.print(f"[{DIM}]✓ Approved in workspace: {escape(suggested_rule or command_or_path or reason)}[/{DIM}]")
                return ApprovalResult(approved=True, action="allow_workspace", scope="workspace")

            if action == "instruct":
                try:
                    instruction = ApprovalHandler._prompt_instruction_tty()
                except (EOFError, KeyboardInterrupt):
                    instruction = ""
                if instruction:
                    console.print(f"[{ACCENT}]↪ Guidance captured for agent.[/{ACCENT}]")
                    return ApprovalResult(approved=False, action="instruct", instruction=instruction)
                return ApprovalResult(approved=False, action="deny")

            return ApprovalResult(approved=False, action="deny")
