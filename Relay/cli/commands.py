"""Core CLI commands implementation for Relay."""

import asyncio
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import typer
from Relay.app import create_app_context
from Relay.cli.display import (
    ACCENT,
    ACCENT_ALT,
    BORDER,
    DIM,
    ERROR,
    MUTED,
    SUCCESS,
    WARNING,
    console,
    extract_complete_markdown_blocks,
    print_banner,
    print_doctor_report,
    print_session_card,
    pulse_status,
    render_todo_panel,
    render_tool_call,
    render_tool_denied,
    render_tool_error,
    render_tool_result,
    set_active_status,
)
from Relay.cli.prompts import (
    RELAY_PROMPT_STYLE,
    prompt_api_key,
    prompt_credentials_interactive,
    save_provider_credential,
)
from Relay.config.loader import load_config
from Relay.config.secrets import SecretManager
from Relay.providers.factory import create_provider
from Relay.utils.paths import get_default_config_path
from Relay.utils.platform import get_platform_name

config_app = typer.Typer(help="Manage configuration")
provider_app = typer.Typer(help="Manage providers and credentials")
models_app = typer.Typer(help="Manage models")
sessions_app = typer.Typer(help="Manage conversation sessions")
eval_app = typer.Typer(help="Run and compare evaluation scenarios")


def init_command(
    workspace: Optional[Path] = typer.Option(None, "--workspace", "-w", help="Workspace path"),
) -> None:
    """Initialize a workspace with .relay/ and AGENTS.md."""
    target_dir = (workspace or Path.cwd()).resolve()
    relay_dir = target_dir / ".relay"
    relay_dir.mkdir(parents=True, exist_ok=True)

    agents_md = target_dir / "AGENTS.md"
    if not agents_md.is_file():
        agents_md.write_text(
            "# Project Instructions\n\n"
            "<!-- Keep this file concise: AGENTS.md is injected into every iteration (capped at 4% / 4,000 tokens). -->\n\n"
            "This file contains instructions for AI coding assistants working in this repository.\n\n"
            "## Architecture\n\n"
            "## Development Workflow\n",
            encoding="utf-8",
        )
        console.print(f"[green]Created {agents_md}[/green]")
    else:
        console.print(f"[dim]{agents_md} already exists.[/dim]")

    console.print(f"[bold green]Workspace initialized at {target_dir}[/bold green]")


def doctor_command(
    workspace: Optional[Path] = typer.Option(None, "--workspace", "-w", help="Workspace path"),
) -> None:
    """Check system compatibility, database, keyring, git, and configuration."""
    checks = []

    # 1. Python version
    py_ver = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    if sys.version_info >= (3, 11):
        checks.append({"name": "Python Version", "status": "ok", "details": py_ver})
    else:
        checks.append({"name": "Python Version", "status": "fail", "details": f"{py_ver} (>= 3.11 required)"})

    # 2. Platform
    checks.append({"name": "Operating System", "status": "ok", "details": get_platform_name()})

    # 3. Keyring
    if SecretManager.is_keyring_available():
        checks.append({"name": "Keyring Secure Storage", "status": "ok", "details": "Available"})
    else:
        checks.append({
            "name": "Keyring Secure Storage",
            "status": "warn",
            "details": "Unavailable; environment variables required for secrets",
        })

    # 4. Git
    git_bin = shutil.which("git")
    if git_bin:
        checks.append({"name": "Git Executable", "status": "ok", "details": git_bin})
    else:
        checks.append({"name": "Git Executable", "status": "warn", "details": "Not found in PATH"})

    # 5. Ripgrep
    rg_bin = shutil.which("rg")
    if rg_bin:
        checks.append({"name": "Ripgrep (rg)", "status": "ok", "details": rg_bin})
    else:
        checks.append({"name": "Ripgrep (rg)", "status": "warn", "details": "Not found; fallback python search used"})

    # 6. Sandbox isolation check
    from Relay.security.sandbox import get_sandbox_status

    tmp_cfg = None
    try:
        tmp_cfg = load_config(workspace_root=workspace)
        sbx_mode = tmp_cfg.terminal.sandbox
    except Exception:
        sbx_mode = "restricted"
    sbx = get_sandbox_status(sbx_mode)
    checks.append({
        "name": "Sandbox Isolation",
        "status": "ok" if sbx["sandboxed"] else "warn",
        "details": sbx["summary"],
    })

    # 7. Database and migrations
    app_ctx = None
    try:
        app_ctx = create_app_context(workspace_root=workspace)
        checks.append({
            "name": "SQLite Database",
            "status": "ok",
            "details": f"{app_ctx.config.storage.database_path} (migrations up to date)",
        })
    except Exception as e:
        checks.append({"name": "SQLite Database", "status": "fail", "details": str(e)})

    # 8. Model capability & config safety checks
    cfg_chk = tmp_cfg or (app_ctx.config if app_ctx is not None else None)
    if cfg_chk is not None:
        from Relay.providers.base import ModelCapabilities
        from Relay.providers.capabilities import CapabilityRegistry

        parsed_overrides = {
            k: (v if isinstance(v, ModelCapabilities) else ModelCapabilities.model_validate(v))
            for k, v in (cfg_chk.capabilities or {}).items()
        }
        cap_reg = CapabilityRegistry(user_overrides=parsed_overrides)
        p_cfg = cfg_chk.providers.get(cfg_chk.default_provider)
        active_model = p_cfg.model if p_cfg and p_cfg.model else cfg_chk.default_model
        caps = cap_reg.get_capabilities(active_model, provider=cfg_chk.default_provider)
        if caps.tool_calling is not None and caps.max_context_tokens:
            checks.append({
                "name": "Model Capabilities",
                "status": "ok",
                "details": f"{cfg_chk.default_provider}/{active_model} (ctx={caps.max_context_tokens:,}, tool_calling={caps.tool_calling})",
            })
        else:
            checks.append({
                "name": "Model Capabilities",
                "status": "warn",
                "details": f"Partial/unknown capability data for {cfg_chk.default_provider}/{active_model}; add [capabilities] override if needed",
            })

        warnings_found: list[str] = []
        if cfg_chk.permission_mode == "full-auto" and cfg_chk.agent.max_turn_spend_tokens == 0:
            warnings_found.append("full-auto mode enabled with max_turn_spend_tokens=0 (unbounded spend)")
        if not cfg_chk.security.prompt_injection_hardening:
            warnings_found.append("prompt_injection_hardening is disabled")
        if not cfg_chk.security.redact_tool_secrets:
            warnings_found.append("redact_tool_secrets is disabled")
        if warnings_found:
            checks.append({"name": "Config Safety", "status": "warn", "details": "; ".join(warnings_found)})
        else:
            checks.append({"name": "Config Safety", "status": "ok", "details": "No suspicious security overrides detected"})

    print_doctor_report(checks)


def _flatten_leaves(data: Any, prefix: str = "") -> List[tuple[str, Any]]:
    rows: List[tuple[str, Any]] = []
    if isinstance(data, dict):
        if not data:
            rows.append((prefix, {}))
        for k, v in data.items():
            key = f"{prefix}.{k}" if prefix else str(k)
            if isinstance(v, dict) and v:
                rows.extend(_flatten_leaves(v, key))
            else:
                rows.append((key, v))
    return rows


@config_app.command("show")
def config_show(
    workspace: Optional[Path] = typer.Option(None, "--workspace", "-w", help="Workspace path"),
    json_output: bool = typer.Option(False, "--json", help="Print effective config and source map as JSON"),
) -> None:
    """Display active configuration with credentials redacted and provenance per setting."""
    from Relay.config.loader import load_config_with_sources

    cfg, sources = load_config_with_sources(workspace_root=workspace)
    data = cfg.model_dump()
    for p_name, p in data.get("providers", {}).items():
        if isinstance(p, dict) and p.get("credential_ref"):
            p["credential_ref"] = "***REDACTED***"

    if json_output:
        console.print_json(data={"config": data, "sources": sources})
        return

    from rich import box
    from rich.table import Table

    table = Table(
        title="Effective Relay Configuration",
        title_style="bold #f8fafc",
        box=box.ROUNDED,
        border_style=BORDER,
        header_style=f"bold {ACCENT}",
    )
    table.add_column("Key", style="bold #f8fafc")
    table.add_column("Value", style=MUTED)
    table.add_column("Source", style=ACCENT_ALT, no_wrap=True)

    for key, val in _flatten_leaves(data):
        table.add_row(key, str(val), sources.get(key, "default"))

    console.print(table)


@config_app.command("validate")
def config_validate(
    workspace: Optional[Path] = typer.Option(None, "--workspace", "-w", help="Workspace path"),
) -> None:
    """Validate global and workspace config.toml syntax and schema."""
    from Relay.config.loader import validate_config_files

    ok, errors, _ = validate_config_files(workspace_root=workspace)
    if ok:
        console.print(f"[{SUCCESS}]Configuration valid.[/{SUCCESS}]")
        return
    for err in errors:
        console.print(f"[{ERROR}]{err}[/{ERROR}]")
    raise typer.Exit(1)


@config_app.command("schema")
def config_schema(
    out: Optional[Path] = typer.Option(None, "--out", "-o", help="Write JSON Schema to file"),
) -> None:
    """Emit JSON Schema for Relay config.toml editor integration."""
    import json
    from Relay.config.schemas import export_config_json_schema

    schema = export_config_json_schema()
    rendered = json.dumps(schema, indent=2)
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(rendered + "\n", encoding="utf-8")
        console.print(f"[{SUCCESS}]Wrote config JSON Schema to {out}[/{SUCCESS}]")
    else:
        sys.stdout.write(rendered + "\n")
        sys.stdout.flush()


@provider_app.command("list")
def provider_list(
    workspace: Optional[Path] = typer.Option(None, "--workspace", "-w", help="Workspace path"),
) -> None:
    """List configured providers and their status."""
    cfg = load_config(workspace_root=workspace)
    from rich import box
    from rich.table import Table

    table = Table(
        title="Configured Providers",
        title_style="bold #f8fafc",
        box=box.ROUNDED,
        border_style=BORDER,
        header_style=f"bold {ACCENT}",
    )
    table.add_column("Provider", style="bold #f8fafc")
    table.add_column("Enabled", justify="center")
    table.add_column("Default Model", style=MUTED)
    table.add_column("Base URL", style=DIM)

    for name, p in cfg.providers.items():
        is_default = f" [{ACCENT}](default)[/{ACCENT}]" if name == cfg.default_provider else ""
        enabled_str = f"[{SUCCESS}]● Yes[/{SUCCESS}]" if p.enabled else f"[{DIM}]○ No[/{DIM}]"
        table.add_row(f"{name}{is_default}", enabled_str, p.model or "(none)", p.base_url or "(default)")

    console.print(table)


@provider_app.command("add")
def provider_add(
    name: str = typer.Argument(..., help="Provider name (groq, openai, anthropic, gemini, openrouter, ollama)"),
    model: Optional[str] = typer.Option(None, "--model", "-m", help="Default model for this provider"),
    api_key: Optional[str] = typer.Option(None, "--api-key", "-k", help="API key for this provider"),
) -> None:
    """Configure or update a provider and save credentials securely."""
    provider_name = name.strip().lower()
    selected_provider, selected_model, selected_key = prompt_credentials_interactive(
        provider=provider_name,
        model=model,
        api_key=api_key,
    )

    if selected_key:
        ref = f"relay/{selected_provider}"
        try:
            SecretManager.set_credential(ref, selected_key)
            console.print(f"[green]API key for {selected_provider} saved securely to keyring ({ref}).[/green]")
        except Exception as e:
            console.print(f"[yellow]Could not store in keyring ({e}). You can set {selected_provider.upper()}_API_KEY as an environment variable.[/yellow]")

    console.print(f"[bold green]Provider '{selected_provider}' configured with model '{selected_model}'.[/bold green]")


@provider_app.command("test")
def provider_test(
    name: str = typer.Argument(..., help="Provider name to test (groq, openai, anthropic, gemini, openrouter, ollama)"),
    workspace: Optional[Path] = typer.Option(None, "--workspace", "-w", help="Workspace path"),
) -> None:
    """Validate credentials and test connectivity to a provider."""
    cfg = load_config(workspace_root=workspace)
    provider_name = name.strip().lower()
    if provider_name not in cfg.providers:
        console.print(f"[red]Error: Provider '{provider_name}' is not configured.[/red]")
        raise typer.Exit(1)

    provider = create_provider(provider_name, cfg.providers[provider_name])
    console.print(f"Testing connectivity to [bold]{provider_name}[/bold]...")

    async def _run_validate():
        try:
            return await provider.validate()
        finally:
            if hasattr(provider, "aclose"):
                await provider.aclose()

    health = asyncio.run(_run_validate())
    if health.healthy:
        console.print(f"[bold green]PASS:[/bold green] {health.message}")
        if health.models:
            console.print(f"[dim]Available models: {', '.join(health.models[:8])}[/dim]")
    else:
        console.print(f"[bold red]FAIL:[/bold red] {health.message}")
        raise typer.Exit(1)


@models_app.command("list")
def models_list(
    provider: Optional[str] = typer.Option(None, "--provider", "-p", help="Filter models by provider"),
    workspace: Optional[Path] = typer.Option(None, "--workspace", "-w", help="Workspace path"),
) -> None:
    """List models configured across providers."""
    cfg = load_config(workspace_root=workspace)
    from rich import box
    from rich.table import Table

    if provider:
        p_name = provider.strip().lower()
        if p_name not in cfg.providers:
            console.print(f"[{ERROR}]Unknown provider: {p_name}[/{ERROR}]")
            raise typer.Exit(1)
        p_instance = create_provider(p_name, cfg.providers[p_name])

        async def _fetch_models():
            try:
                return await p_instance.list_models()
            finally:
                if hasattr(p_instance, "aclose"):
                    await p_instance.aclose()

        with pulse_status(f"Fetching models from {p_name}..."):
            models = asyncio.run(_fetch_models())

        table = Table(
            title=f"Models for {p_name}",
            title_style="bold #f8fafc",
            box=box.ROUNDED,
            border_style=BORDER,
            header_style=f"bold {ACCENT}",
        )
        table.add_column("Model ID", style="bold #f8fafc")
        table.add_column("Tool Calling", justify="center")
        table.add_column("Context Window", style=MUTED, justify="right")

        for m in models:
            caps = m.capabilities or p_instance.get_capabilities(m.id)
            tc_status = caps.status_of("tool_calling")
            if tc_status == "supported":
                tools_str = f"[{SUCCESS}]✓ Yes[/{SUCCESS}]"
            elif tc_status == "unsupported":
                tools_str = f"[{DIM}]— No[/{DIM}]"
            else:
                tools_str = f"[{WARNING}]? Unknown[/{WARNING}]"
            ctx_val = m.context_length or caps.max_context_tokens
            ctx_str = f"{ctx_val:,}" if ctx_val else "(unknown)"
            table.add_row(m.id, tools_str, ctx_str)

        if not models:
            fallback_model = cfg.providers[p_name].model
            if fallback_model:
                caps = p_instance.get_capabilities(fallback_model)
                tc_status = caps.status_of("tool_calling")
                tools_str = (
                    f"[{SUCCESS}]✓ Yes[/{SUCCESS}]"
                    if tc_status == "supported"
                    else f"[{DIM}]— No[/{DIM}]"
                    if tc_status == "unsupported"
                    else f"[{WARNING}]? Unknown[/{WARNING}]"
                )
                ctx_str = f"{caps.max_context_tokens:,}" if caps.max_context_tokens else "(unknown)"
                table.add_row(fallback_model, tools_str, ctx_str)

        console.print(table)
        return

    table = Table(
        title="Available Default Models",
        title_style="bold #f8fafc",
        box=box.ROUNDED,
        border_style=BORDER,
        header_style=f"bold {ACCENT}",
    )
    table.add_column("Provider", style="bold #f8fafc")
    table.add_column("Default Model", style=MUTED)

    for name, p in cfg.providers.items():
        table.add_row(name, p.model or "(none)")

    console.print(table)


@models_app.command("use")
def models_use(
    target: str = typer.Argument(..., help="Provider and model in format 'provider/model' (e.g. 'groq/llama-3.3-70b-versatile')"),
    workspace: Optional[Path] = typer.Option(None, "--workspace", "-w", help="Workspace path"),
) -> None:
    """Set the active default provider and model."""
    if "/" not in target:
        console.print("[red]Target must be formatted as 'provider/model', e.g. 'groq/llama-3.3-70b-versatile'[/red]")
        raise typer.Exit(1)

    provider_part, model_part = target.split("/", 1)
    provider_name = provider_part.strip().lower()
    model_name = model_part.strip()

    cfg = load_config(workspace_root=workspace)
    if provider_name not in cfg.providers:
        console.print(f"[red]Error: Unknown provider '{provider_name}'.[/red]")
        raise typer.Exit(1)

    # Save to user config.toml
    config_path = get_default_config_path()
    try:
        content = config_path.read_text(encoding="utf-8") if config_path.is_file() else ""
    except Exception:
        content = ""

    # Append or rewrite default_provider and default_model
    lines = [line for line in content.splitlines() if not line.startswith("default_provider") and not line.startswith("default_model")]
    lines.insert(0, f'default_provider = "{provider_name}"')
    lines.insert(1, f'default_model = "{model_name}"')
    config_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    console.print(f"[bold green]Switched active provider to '{provider_name}' and model to '{model_name}'.[/bold green]")


@sessions_app.command("list")
def sessions_list(
    workspace: Optional[Path] = typer.Option(None, "--workspace", "-w", help="Workspace path"),
) -> None:
    """List conversation sessions for workspace."""
    app_ctx = create_app_context(workspace_root=workspace)
    sessions = app_ctx.session_store.list_sessions(workspace=app_ctx.workspace_root)
    if not sessions:
        console.print("[dim]No sessions found for this workspace.[/dim]")
        return

    from rich import box
    from rich.table import Table
    table = Table(
        title=f"Sessions ({app_ctx.workspace_root})",
        title_style="bold #f8fafc",
        box=box.ROUNDED,
        border_style=BORDER,
        header_style=f"bold {ACCENT}",
    )
    table.add_column("ID", style=DIM)
    table.add_column("Title", style="bold #f8fafc")
    table.add_column("Provider/Model", style=ACCENT_ALT)
    table.add_column("Updated At", style=MUTED)

    for s in sessions:
        table.add_row(s["id"][:8], s["title"], f"{s['provider']}/{s['model']}", s["updated_at"][:19])

    console.print(table)


@sessions_app.command("show")
def sessions_show(
    session_id: str = typer.Argument(..., help="Session ID (full or prefix)"),
    workspace: Optional[Path] = typer.Option(None, "--workspace", "-w", help="Workspace path"),
) -> None:
    """Display session details and message transcript."""
    app_ctx = create_app_context(workspace_root=workspace)
    # Match by ID or prefix
    target_id = session_id
    sessions = app_ctx.session_store.list_sessions(workspace=app_ctx.workspace_root)
    matching = [s for s in sessions if s["id"].startswith(session_id)]
    if matching:
        target_id = matching[0]["id"]

    session = app_ctx.session_store.get_session(target_id)
    if not session:
        console.print(f"[red]Error: Session '{session_id}' not found.[/red]")
        raise typer.Exit(1)

    console.print(f"[bold cyan]Session:[/bold cyan] {session['title']}")
    console.print(f"[dim]ID: {session['id']} | Provider: {session['provider']}/{session['model']}[/dim]")
    console.print(f"[dim]Created: {session['created_at']} | Updated: {session['updated_at']}[/dim]\n")

    messages = app_ctx.session_store.get_messages(target_id)
    for m in messages:
        role_color = {"user": "bold yellow", "assistant": "bold green", "system": "dim cyan", "tool": "dim magenta"}.get(m["role"], "bold")
        console.print(f"[{role_color}][{m['role'].upper()}][/{role_color}]")
        console.print(m["content"] or "*(no content)*")
        console.print()


@sessions_app.command("export")
def sessions_export(
    session_id: str = typer.Argument(..., help="Session ID (full or prefix)"),
    format: str = typer.Option("markdown", "--format", "-f", help="Export format: markdown or json"),
    output: Optional[Path] = typer.Option(None, "--output", "-o", help="File to save exported transcript to"),
    workspace: Optional[Path] = typer.Option(None, "--workspace", "-w", help="Workspace path"),
) -> None:
    """Export session transcript with secrets redacted."""
    app_ctx = create_app_context(workspace_root=workspace)
    sessions = app_ctx.session_store.list_sessions(workspace=app_ctx.workspace_root)
    matching = [s for s in sessions if s["id"].startswith(session_id)]
    target_id = matching[0]["id"] if matching else session_id

    try:
        exported = app_ctx.session_store.export_session(target_id, export_format=format)
    except Exception as e:
        console.print(f"[red]Export failed: {e}[/red]")
        raise typer.Exit(1)

    if output:
        output.write_text(exported, encoding="utf-8")
        console.print(f"[green]Transcript saved to {output.resolve()}[/green]")
    else:
        console.print(exported)


@sessions_app.command("delete")
def sessions_delete(
    session_id: str = typer.Argument(..., help="Session ID (full or prefix)"),
    workspace: Optional[Path] = typer.Option(None, "--workspace", "-w", help="Workspace path"),
) -> None:
    """Delete a conversation session."""
    app_ctx = create_app_context(workspace_root=workspace)
    sessions = app_ctx.session_store.list_sessions(workspace=app_ctx.workspace_root)
    matching = [s for s in sessions if s["id"].startswith(session_id)]
    target_id = matching[0]["id"] if matching else session_id

    if app_ctx.session_store.delete_session(target_id):
        console.print(f"[green]Deleted session '{target_id}'.[/green]")
    else:
        console.print(f"[red]Error: Session '{session_id}' not found.[/red]")
        raise typer.Exit(1)


@sessions_app.command("resume")
def sessions_resume(
    session_id: str = typer.Argument(..., help="Session ID (full or prefix)"),
    workspace: Optional[Path] = typer.Option(None, "--workspace", "-w", help="Workspace path"),
) -> None:
    """Resume an existing session in interactive mode."""
    app_ctx = create_app_context(workspace_root=workspace)
    sessions = app_ctx.session_store.list_sessions(workspace=app_ctx.workspace_root)
    matching = [s for s in sessions if s["id"].startswith(session_id)]
    target_id = matching[0]["id"] if matching else session_id

    interactive_session(workspace=workspace, session_id=target_id)


def interactive_session(
    workspace: Optional[Path] = None,
    provider: Optional[str] = None,
    model: Optional[str] = None,
    api_key: Optional[str] = None,
    session_id: Optional[str] = None,
    debug: bool = False,
) -> None:
    """Run interactive terminal session with startup provider/key/model prompts and slash commands (Section 13.2)."""
    from prompt_toolkit import PromptSession
    from prompt_toolkit.formatted_text import HTML
    from Relay.agent.runtime import AgentRuntime
    from Relay.security.permissions import PermissionManager

    print_banner(animate=True)

    selected_provider = provider
    selected_model = model
    selected_key = api_key

    if session_id is None and selected_provider is None:
        base_cfg = load_config(workspace_root=workspace)
        try:
            selected_provider, selected_model, selected_key = prompt_credentials_interactive(
                provider=selected_provider,
                model=selected_model,
                api_key=selected_key,
                default_provider=base_cfg.default_provider,
            )
        except (KeyboardInterrupt, EOFError):
            console.print(f"\n[{DIM}]Setup cancelled. Goodbye![/{DIM}]")
            return

        if selected_key:
            save_provider_credential(selected_provider, selected_key)

    with pulse_status("Initializing workspace & agent runtime...", min_duration=0.25):
        app_ctx = create_app_context(
            workspace_root=workspace,
            provider=selected_provider,
            model=selected_model,
            api_key=selected_key,
            debug=debug,
        )
        perm_manager = PermissionManager(
            mode=app_ctx.config.permission_mode,
            workspace_root=app_ctx.workspace_root,
            security_config=app_ctx.config.security,
        )
        runtime = AgentRuntime(app_context=app_ctx, permission_manager=perm_manager)

        if session_id:
            try:
                state = runtime.resume_session(session_id)
                resumed_note = f"Resumed session {state.session_id[:8]} ({len(state.messages)} prior messages)"
            except Exception as e:
                resumed_note = f"Could not resume session ({e}). Started new session."
                state = runtime.create_session(provider=selected_provider, model=selected_model)
        else:
            resumed_note = None
            state = runtime.create_session(provider=selected_provider, model=selected_model)

    if resumed_note:
        console.print(f"[{MUTED}]{resumed_note}[/{MUTED}]")

    print_session_card(
        provider=state.provider_name,
        model=state.model_name,
        mode=perm_manager.mode,
        workspace=str(state.workspace_root),
        session_id=state.session_id,
    )
    if debug and getattr(getattr(runtime, "mcp_manager", None), "last_schema_warning", None):
        console.print(f"[{WARNING}]⚠ {runtime.mcp_manager.last_schema_warning}[/{WARNING}]")

    prompt_session = PromptSession()

    while True:
        try:
            toolbar = HTML(
                f" <b>{state.provider_name}</b>/{state.model_name}  ·  "
                f"mode: <b>{perm_manager.mode}</b>  ·  "
                "<b>/help</b> commands  ·  <b>/quit</b> exit "
            )
            user_input = prompt_session.prompt(
                HTML("<prompt-label>relay</prompt-label> <ansibrightcyan>❯</ansibrightcyan> "),
                bottom_toolbar=toolbar,
                style=RELAY_PROMPT_STYLE,
            ).strip()
        except (KeyboardInterrupt, EOFError):
            runtime.shutdown()
            console.print(f"\n[{DIM}]Goodbye![/{DIM}]")
            break

        if not user_input:
            continue

        # Slash command handling (Section 13.2)
        if user_input.startswith("/"):
            parts = user_input.split()
            cmd = parts[0].lower()

            if cmd in ("/quit", "/exit"):
                runtime.shutdown()
                console.print(f"[{DIM}]Goodbye![/{DIM}]")
                break
            elif cmd == "/help":
                from rich import box
                from rich.panel import Panel
                help_text = (
                    f"[{ACCENT}]/help[/{ACCENT}]              Show this command reference\n"
                    f"[{ACCENT}]/model[/{ACCENT}]             Switch provider, API key, or model mid-session\n"
                    f"[{ACCENT}]/diff[/{ACCENT}]              Show working tree git diff\n"
                    f"[{ACCENT}]/status[/{ACCENT}]            Show active provider, model, permissions, and stats\n"
                    f"[{ACCENT}]/permissions [..][/{ACCENT}]  Switch mode, list rules (`/permissions list`), or revoke (`/permissions revoke <id>`)\n"
                    f"[{ACCENT}]/mcp [..][/{ACCENT}]          List or toggle MCP servers (`/mcp list`, `/mcp enable|disable <name>`)\n"
                    f"[{ACCENT}]/trace [--json][/{ACCENT}]    Show execution trace timeline for current session\n"
                    f"[{ACCENT}]/why[/{ACCENT}]               Explain the most recent permission decision\n"
                    f"[{ACCENT}]/execute [file][/{ACCENT}]    Approve and execute a saved plan artifact\n"
                    f"[{ACCENT}]/undo [--force][/{ACCENT}]    Revert the most recent turn's file changes\n"
                    f"[{ACCENT}]/rewind <n>[/{ACCENT}]        Revert file changes and history to before turn n\n"
                    f"[{ACCENT}]/sessions[/{ACCENT}]          List recent workspace sessions\n"
                    f"[{ACCENT}]/export [format][/{ACCENT}]   Export session transcript (markdown or json)\n"
                    f"[{ACCENT}]/clear[/{ACCENT}]             Clear the terminal screen\n"
                    f"[{ACCENT}]/quit[/{ACCENT}]              Exit interactive session"
                )
                console.print(Panel(help_text, title="Interactive Commands", box=box.ROUNDED, border_style=BORDER, expand=False))
                continue
            elif cmd in ("/model", "/models"):
                from Relay.providers.registry import ProviderRegistry

                try:
                    new_provider = state.provider_name
                    new_model = state.model_name
                    new_key: Optional[str] = None

                    if len(parts) == 1:
                        # Full interactive switcher: Provider dropdown -> API key box -> Model box
                        new_provider, new_model, new_key = prompt_credentials_interactive(
                            default_provider=state.provider_name,
                        )
                    elif len(parts) == 2:
                        arg = parts[1].strip()
                        arg_lower = arg.lower()
                        if ProviderRegistry.is_registered(arg_lower):
                            # Switch to selected registered provider, prompting for key & model
                            _, new_model, new_key = prompt_credentials_interactive(
                                provider=arg_lower,
                            )
                            new_provider = arg_lower
                        elif "/" in arg and state.provider_name != "openrouter":
                            cand_provider, cand_model = arg.split("/", 1)
                            if ProviderRegistry.is_registered(cand_provider.lower()):
                                new_provider = cand_provider.lower()
                                new_model = cand_model.strip()
                                if new_provider != "ollama" and not SecretManager.get_credential(f"relay/{new_provider}"):
                                    new_key = prompt_api_key(new_provider)
                            else:
                                new_model = arg
                        else:
                            new_model = arg
                    else:
                        # /model <provider> <model>
                        cand_provider = parts[1].strip().lower()
                        if not ProviderRegistry.is_registered(cand_provider):
                            console.print(
                                f"[{ERROR}]Unknown provider '{cand_provider}'. Available: {', '.join(ProviderRegistry.list_providers())}[/{ERROR}]"
                            )
                            continue
                        new_provider = cand_provider
                        new_model = " ".join(parts[2:]).strip()
                        if new_provider != "ollama" and not SecretManager.get_credential(f"relay/{new_provider}"):
                            new_key = prompt_api_key(new_provider)
                except (KeyboardInterrupt, EOFError):
                    console.print(f"\n[{DIM}]Model switch cancelled. Keeping {state.provider_name}/{state.model_name}.[/{DIM}]")
                    continue

                if new_key:
                    save_provider_credential(new_provider, new_key)

                state.provider_name = new_provider
                state.model_name = new_model
                if new_provider in app_ctx.config.providers:
                    app_ctx.config.providers[new_provider].model = new_model
                app_ctx.session_store.update_session_model(state.session_id, new_provider, new_model)
                app_ctx.event_store.record_event(
                    event_type="model_switched",
                    payload={"provider": new_provider, "model": new_model},
                    session_id=state.session_id,
                )
                console.print(
                    f"[{SUCCESS}]● Switched active model to [bold {ACCENT}]{new_provider}[/bold {ACCENT}]/[bold {ACCENT_ALT}]{new_model}[/bold {ACCENT_ALT}].[/{SUCCESS}]"
                )
                continue
            elif cmd == "/diff":
                diff = runtime.get_diff()
                if diff:
                    from rich import box
                    from rich.panel import Panel
                    from rich.syntax import Syntax
                    console.print(Panel(Syntax(diff, "diff", theme="monokai", line_numbers=True), title="Git Diff", box=box.ROUNDED, border_style=BORDER))
                else:
                    console.print(f"[{DIM}]No working tree modifications.[/{DIM}]")
                continue
            elif cmd == "/status":
                from rich import box
                from rich.panel import Panel
                ratio_pct = (
                    (state.cached_tokens_used / state.prompt_tokens_used) * 100
                    if state.prompt_tokens_used > 0
                    else 0.0
                )
                status_body = (
                    f"[{DIM}]Session:[/{DIM}]         {state.session_id}\n"
                    f"[{DIM}]Provider:[/{DIM}]        [{ACCENT}]{state.provider_name}[/{ACCENT}]\n"
                    f"[{DIM}]Model:[/{DIM}]           [{ACCENT_ALT}]{state.model_name}[/{ACCENT_ALT}]\n"
                    f"[{DIM}]Permission Mode:[/{DIM}] [{WARNING}]{perm_manager.mode}[/{WARNING}]\n"
                    f"[{DIM}]Turn Count:[/{DIM}]      {state.turn_count}\n"
                    f"[{DIM}]Context Size:[/{DIM}]    {state.context_tokens:,}\n"
                    f"[{DIM}]Turn Spend:[/{DIM}]      {state.turn_spend_tokens:,}\n"
                    f"[{DIM}]Session Tokens:[/{DIM}]  {state.total_tokens_used:,}\n"
                    f"[{DIM}]Subagent Spend:[/{DIM}]  {state.subagent_total_tokens_used:,} tokens ({state.subagent_runs_count} runs)\n"
                    f"[{DIM}]Cached Tokens:[/{DIM}]   {state.cached_tokens_used:,} ({ratio_pct:.1f}% hit ratio)\n"
                    f"[{DIM}]Files Modified:[/{DIM}]  {', '.join(state.changed_files) if state.changed_files else 'None'}"
                )
                from Relay.security.sandbox import get_sandbox_status

                sbx_stat = get_sandbox_status(app_ctx.config.terminal.sandbox)
                status_body += f"\n[{DIM}]Sandbox:[/{DIM}]         {sbx_stat['summary']}"
                if state.last_permission_decision:
                    status_body += (
                        f"\n[{DIM}]Last Permission:[/{DIM}] "
                        f"{state.last_permission_decision.get('explanation', '')}"
                    )
                bg_procs = runtime.background_manager.list_processes() if hasattr(runtime, "background_manager") else []
                if bg_procs:
                    bg_lines = []
                    for p in bg_procs:
                        st_lbl = "running" if p["running"] else f"exit={p['exit_code']}"
                        bg_lines.append(f"{p['id']} ({st_lbl}): {p['command'][:50]}")
                    status_body += f"\n[{DIM}]Background Procs:[/{DIM}] {'; '.join(bg_lines)}"
                console.print(Panel(status_body, title="Session Status", box=box.ROUNDED, border_style=BORDER, expand=False))
                continue
            elif cmd == "/trace":
                import json as _json
                from Relay.cli.trace import build_trace_report, render_trace_timeline

                events = app_ctx.event_store.list_events_for_session(state.session_id)
                sess_row = app_ctx.session_store.get_session(state.session_id) or {
                    "id": state.session_id,
                    "provider": state.provider_name,
                    "model": state.model_name,
                }
                report = build_trace_report(sess_row, events)
                if "--json" in parts[1:]:
                    console.print(_json.dumps(report, indent=2))
                else:
                    render_trace_timeline(report, target_console=console)
                continue
            elif cmd == "/why":
                from Relay.cli.trace import render_permission_explanation

                render_permission_explanation(state.last_permission_decision, target_console=console)
                continue
            elif cmd == "/permissions":
                sub = parts[1].lower() if len(parts) > 1 else ""
                if sub == "list":
                    rules = perm_manager.list_rules()
                    console.print(f"Mode: [bold {ACCENT}]{perm_manager.mode}[/bold {ACCENT}]")
                    if rules:
                        console.print(f"[{DIM}]Active allow rules:[/{DIM}]")
                        for r in rules:
                            risk_str = f" (risk<={r.baseline_risk})" if r.baseline_risk else ""
                            console.print(f"  [{ACCENT}]{r.id}[/{ACCENT}] [{r.scope}] {r.pattern}{risk_str}")
                    else:
                        console.print(f"[{DIM}]Active allow rules: none[/{DIM}]")
                    if perm_manager.trusted_mcp_servers:
                        console.print(f"[{DIM}]Trusted MCP servers: {', '.join(sorted(perm_manager.trusted_mcp_servers))}[/{DIM}]")
                    else:
                        console.print(f"[{DIM}]Trusted MCP servers: none (all MCP tools ask by default)[/{DIM}]")
                elif sub == "revoke":
                    if len(parts) < 3:
                        console.print(f"[{WARNING}]Usage: /permissions revoke <rule_id>[/{WARNING}]")
                        continue
                    revoked = perm_manager.revoke_rule(parts[2])
                    if revoked is None:
                        console.print(f"[{WARNING}]No permission rule found matching '{parts[2]}'.[/{WARNING}]")
                    else:
                        app_ctx.session_store.record_approval(
                            session_id=state.session_id,
                            action=f"revoke:{revoked.pattern}",
                            risk=revoked.baseline_risk or "rule",
                            decision="revoke",
                            reason=f"User revoked {revoked.scope} rule {revoked.id} via /permissions revoke",
                            user_scope=revoked.scope,
                        )
                        app_ctx.event_store.record_event(
                            event_type="permission_rule_revoked",
                            payload={"id": revoked.id, "pattern": revoked.pattern, "scope": revoked.scope},
                            session_id=state.session_id,
                        )
                        console.print(f"[{SUCCESS}]Revoked rule '{revoked.id}' ({revoked.pattern}).[/{SUCCESS}]")
                elif len(parts) > 1 and parts[1] in ("plan", "ask", "auto-edit", "full-auto"):
                    old_mode = perm_manager.mode
                    new_mode = parts[1]
                    perm_manager.mode = new_mode
                    app_ctx.session_store.record_approval(
                        session_id=state.session_id,
                        action=f"mode_switch:{old_mode}->{new_mode}",
                        risk="mode",
                        decision="allow",
                        reason="User switched permission mode via /permissions",
                    )
                    app_ctx.event_store.record_event(
                        event_type="mode_changed",
                        payload={"from": old_mode, "to": new_mode, "via": "/permissions"},
                        session_id=state.session_id,
                    )
                    console.print(f"[{SUCCESS}]● Permission mode switched to '{new_mode}'.[/{SUCCESS}]")
                else:
                    console.print(
                        f"Current mode: [bold {WARNING}]{perm_manager.mode}[/bold {WARNING}]. "
                        "Use '/permissions [plan|ask|auto-edit|full-auto]', '/permissions list', or '/permissions revoke <id>'."
                    )
                continue
            elif cmd == "/mcp":
                sub = parts[1].lower() if len(parts) > 1 else "list"
                mcp_mgr = getattr(runtime, "mcp_manager", None)
                known_servers = sorted(
                    set(app_ctx.config.mcp.servers.keys())
                    | (set(mcp_mgr.servers.keys()) if mcp_mgr is not None else set())
                    | {
                        s
                        for t in runtime.tool_registry.list_tools()
                        for s in [runtime.tool_registry._mcp_server_for_tool(t.name)]
                        if s
                    }
                )
                if sub in ("list", ""):
                    if not known_servers:
                        console.print(f"[{DIM}]No MCP servers configured or attached.[/{DIM}]")
                    else:
                        from Relay.tools.mcp.manager import MCPManager

                        mcp_tok = MCPManager.estimate_mcp_schema_tokens(runtime.tool_registry)
                        console.print(f"[{DIM}]MCP servers (~{mcp_tok:,} exposed schema tokens):[/{DIM}]")
                        for srv in known_servers:
                            enabled = runtime.tool_registry.is_mcp_server_enabled(srv)
                            trusted = srv in perm_manager.trusted_mcp_servers
                            tcount = sum(
                                1
                                for t in runtime.tool_registry.list_tools()
                                if runtime.tool_registry._mcp_server_for_tool(t.name) == srv
                            )
                            status_lbl = f"[{SUCCESS}]enabled[/{SUCCESS}]" if enabled else f"[{WARNING}]disabled[/{WARNING}]"
                            trust_lbl = "trusted" if trusted else "untrusted (asks)"
                            console.print(f"  [{ACCENT}]{srv}[/{ACCENT}] ({status_lbl}, {trust_lbl}, {tcount} tools)")
                elif sub in ("enable", "disable"):
                    if len(parts) < 3:
                        console.print(f"[{WARNING}]Usage: /mcp {sub} <server_name>[/{WARNING}]")
                        continue
                    srv_name = parts[2].strip()
                    if sub == "enable":
                        runtime.tool_registry.enable_mcp_server(srv_name)
                        console.print(f"[{SUCCESS}]Enabled MCP server '{srv_name}' for this session.[/{SUCCESS}]")
                    else:
                        runtime.tool_registry.disable_mcp_server(srv_name)
                        console.print(f"[{WARNING}]Disabled MCP server '{srv_name}' for this session.[/{WARNING}]")
                    app_ctx.event_store.record_event(
                        event_type=f"mcp_server_{sub}d",
                        payload={"server": srv_name},
                        session_id=state.session_id,
                    )
                else:
                    console.print(
                        f"[{WARNING}]Usage: /mcp [list | enable <server> | disable <server>][/{WARNING}]"
                    )
                continue
            elif cmd == "/execute":
                from Relay.security.permissions import resolve_workspace_path

                raw_plan_arg = parts[1] if len(parts) > 1 else f".relay/plans/{state.session_id}.md"
                ok, plan_path, path_err = resolve_workspace_path(app_ctx.workspace_root, raw_plan_arg)
                if not ok or plan_path is None or not plan_path.is_file():
                    console.print(f"[{ERROR}]Plan file not found or invalid: {path_err or raw_plan_arg}[/{ERROR}]")
                    continue

                if perm_manager.mode == "plan":
                    try:
                        ans = prompt_session.prompt(
                            f"Approve switching from 'plan' to 'auto-edit' to execute '{raw_plan_arg}'? [y/N/ask]: "
                        ).strip().lower()
                    except (KeyboardInterrupt, EOFError):
                        console.print(f"[{DIM}]Execution cancelled.[/{DIM}]")
                        continue
                    if ans in ("y", "yes", "auto-edit"):
                        target_mode = "auto-edit"
                    elif ans == "ask":
                        target_mode = "ask"
                    else:
                        console.print(f"[{DIM}]Plan execution cancelled; staying in 'plan' mode.[/{DIM}]")
                        continue

                    app_ctx.session_store.record_approval(
                        session_id=state.session_id,
                        action=f"execute_plan:{raw_plan_arg}",
                        risk="mode",
                        decision="allow",
                        reason=f"User approved switching mode from 'plan' to '{target_mode}'",
                    )
                    app_ctx.event_store.record_event(
                        event_type="mode_changed",
                        payload={"from": "plan", "to": target_mode, "via": "/execute", "plan": raw_plan_arg},
                        session_id=state.session_id,
                    )
                    perm_manager.mode = target_mode
                    console.print(f"[{SUCCESS}]● Approved mode switch to '{target_mode}'.[/{SUCCESS}]")

                plan_text = plan_path.read_text(encoding="utf-8", errors="replace")
                exec_prompt = f"Execute the approved implementation plan below:\n\n{plan_text}"
                try:
                    asyncio.run(_run_turn_stream(runtime, state, exec_prompt))
                except KeyboardInterrupt:
                    console.print(f"\n[{WARNING}]Turn cancelled by user.[/{WARNING}]")
                    runtime.cancel(state)
                continue
            elif cmd == "/sessions":
                sessions_list(workspace=app_ctx.workspace_root)
                continue
            elif cmd == "/export":
                fmt = parts[1] if len(parts) > 1 else "markdown"
                console.print(app_ctx.session_store.export_session(state.session_id, export_format=fmt))
                continue
            elif cmd == "/undo":
                force_flag = "--force" in parts[1:] or "-f" in parts[1:]
                _handle_interactive_undo(runtime, state, prompt_session, target_turn=None, force=force_flag)
                continue
            elif cmd == "/rewind":
                if len(parts) < 2 or not parts[1].isdigit():
                    console.print(f"[{WARNING}]Usage: /rewind <turn_number> [--force][/{WARNING}]")
                    continue
                target_t = int(parts[1])
                force_flag = "--force" in parts[2:] or "-f" in parts[2:]
                _handle_interactive_undo(runtime, state, prompt_session, target_turn=target_t, force=force_flag)
                continue
            elif cmd == "/clear":
                console.clear()
                print_banner(animate=False)
                continue
            else:
                console.print(f"[{WARNING}]Unknown command '{cmd}'. Type /help for available commands.[/{WARNING}]")
                continue

        # Normal prompt turn
        try:
            asyncio.run(_run_turn_stream(runtime, state, user_input))
        except KeyboardInterrupt:
            console.print(f"\n[{WARNING}]Turn cancelled by user.[/{WARNING}]")
            runtime.cancel(state)

        # Resume affordance after hitting iteration/tool/loop limits
        limit_reasons = {
            "max_iterations",
            "max_tool_calls",
            "task_timeout",
            "turn_token_budget",
            "repetitive_tool_loop",
            "no_progress_loop",
        }
        while state.is_finished and state.finish_reason in limit_reasons and sys.stdin and sys.stdin.isatty():
            try:
                cont = prompt_session.prompt(
                    f"Stopped due to {state.finish_reason}. Continue with reset iteration counter? [y/N]: "
                ).strip().lower()
            except (KeyboardInterrupt, EOFError):
                break
            if cont not in ("y", "yes"):
                break
            state.iteration_count = 0
            state.is_finished = False
            state.finish_reason = None
            try:
                asyncio.run(_run_turn_stream(runtime, state, "Continue completing the task from where you left off."))
            except KeyboardInterrupt:
                console.print(f"\n[{WARNING}]Turn cancelled by user.[/{WARNING}]")
                runtime.cancel(state)
                break


async def _run_turn_stream(runtime, state, prompt: str) -> None:
    """Stream agent execution turn events to terminal with live status and non-repeating Markdown blocks."""
    import sys
    from rich import box
    from rich.markdown import Markdown
    from rich.panel import Panel
    from rich.syntax import Syntax

    console.print(
        f"\n[bold {ACCENT}]◆ Relay[/bold {ACCENT}] [{DIM}]·[/{DIM}] [{ACCENT_ALT}]{state.provider_name}/{state.model_name}[/{ACCENT_ALT}]"
    )
    console.print(f"[{DIM}]{state.workspace_root}[/{DIM}]\n")

    is_tty = bool(sys.stdout and sys.stdout.isatty())
    active_status = None
    active_label = ""
    md_buffer = ""
    last_render_valid = True
    last_turn_summary: Optional[Dict[str, Any]] = None

    def _start_spinner(label: str) -> None:
        nonlocal active_status, active_label
        if not is_tty:
            return
        if active_status is not None and active_label == label:
            return
        _stop_spinner()
        active_label = label
        active_status = console.status(f"[{MUTED}]{label}[/{MUTED}]", spinner="dots2", spinner_style=ACCENT)
        set_active_status(active_status)
        active_status.start()

    def _stop_spinner() -> None:
        nonlocal active_status, active_label
        if active_status is not None:
            set_active_status(None)
            active_status.stop()
            active_status = None
            active_label = ""

    def _emit_markdown_chunk(delta: str) -> None:
        nonlocal md_buffer
        md_buffer += delta
        completed, md_buffer = extract_complete_markdown_blocks(md_buffer)
        if completed:
            _stop_spinner()
            for block in completed:
                console.print(Markdown(block, code_theme="monokai", inline_code_theme="monokai"))
            if md_buffer.strip():
                _start_spinner("Streaming response...")
        elif md_buffer.strip():
            _start_spinner("Streaming response...")

    def _flush_markdown() -> None:
        nonlocal md_buffer
        if not md_buffer.strip():
            md_buffer = ""
            return
        console.print(Markdown(md_buffer.strip(), code_theme="monokai", inline_code_theme="monokai"))
        md_buffer = ""

    _start_spinner("Thinking...")
    try:
        async for event in runtime.run_turn(state, prompt):
            if event.event_type == "text_delta" and event.text_delta:
                _emit_markdown_chunk(event.text_delta)
            elif event.event_type == "tool_call_requested" and event.tool_call:
                _stop_spinner()
                _flush_markdown()
                last_render_valid = render_tool_call(event.tool_call, target_console=console)
            elif event.event_type == "subagent_started" and event.message:
                _start_spinner(f"{event.message}...")
            elif event.event_type == "subagent_completed" and event.message:
                from rich.markup import escape

                _stop_spinner()
                _flush_markdown()
                console.print(f"[{ACCENT_ALT}]◆ {escape(event.message)}[/{ACCENT_ALT}]")
                _start_spinner("Thinking...")
            elif event.event_type == "tool_call_started" and event.tool_call:
                _start_spinner(f"Executing {event.tool_call.name}...")
            elif event.event_type == "tool_call_completed" and event.tool_result:
                _stop_spinner()
                tool_name = event.tool_call.name if event.tool_call else "tool"
                render_tool_result(tool_name, event.tool_result, target_console=console)
                _start_spinner("Thinking...")
            elif event.event_type == "tool_call_failed" and event.tool_result:
                _stop_spinner()
                tool_name = event.tool_call.name if event.tool_call else "tool"
                err_code = event.tool_result.error or ""
                if err_code == "user_instructed":
                    render_tool_denied(
                        tool_name,
                        reason=event.tool_result.content,
                        is_instruct=True,
                        target_console=console,
                    )
                elif err_code == "user_denied":
                    render_tool_denied(tool_name, is_policy=False, target_console=console)
                elif err_code == "permission_denied":
                    render_tool_denied(
                        tool_name,
                        reason=event.tool_result.content,
                        is_policy=True,
                        target_console=console,
                    )
                elif err_code == "invalid_arguments" and not last_render_valid:
                    # Validation error already rendered cleanly on tool_call_requested
                    pass
                else:
                    render_tool_error(
                        tool_name,
                        event.tool_result.content or event.error or "Execution failed",
                        target_console=console,
                    )
                _start_spinner("Thinking...")
            elif event.event_type == "file_changed" and event.file_path:
                _stop_spinner()
                _flush_markdown()
                console.print(f"[{WARNING}]◆ Modified:[/{WARNING}] [bold #f8fafc]{event.file_path}[/bold #f8fafc]")
            elif event.event_type == "security_warning":
                from rich.markup import escape
                _stop_spinner()
                _flush_markdown()
                console.print(
                    f"[bold {WARNING}]⚠ Security warning:[/bold {WARNING}] "
                    f"[{WARNING}]{escape(event.message or 'Suspicious untrusted tool output detected.')}[/{WARNING}]"
                )
                _start_spinner("Thinking...")
            elif event.event_type == "todo_updated":
                _stop_spinner()
                _flush_markdown()
                render_todo_panel(event.metadata.get("todos") or state.todos, target_console=console)
                _start_spinner("Thinking...")
            elif event.event_type == "compaction":
                from rich.markup import escape
                _stop_spinner()
                _flush_markdown()
                console.print(f"[{DIM}]◈ {escape(event.message or 'Compacted context history')}[/{DIM}]")
                _start_spinner("Thinking...")
            elif event.event_type == "nudge":
                from rich.markup import escape
                _stop_spinner()
                _flush_markdown()
                console.print(f"[{DIM}]↻ Verification check: {escape(event.message or '')}[/{DIM}]")
                _start_spinner("Thinking...")
            elif event.event_type == "plan_saved" and event.file_path:
                from rich.markup import escape
                _stop_spinner()
                _flush_markdown()
                console.print(
                    f"[{SUCCESS}]◆ Plan saved:[/{SUCCESS}] [bold #f8fafc]{escape(event.file_path)}[/bold #f8fafc] "
                    f"[{DIM}](run '/execute' or 'relay ask --from-plan {escape(event.file_path)}')[/{DIM}]"
                )
            elif event.event_type == "error":
                _stop_spinner()
                _flush_markdown()
                render_tool_error("runtime", str(event.error or "Unknown error"), target_console=console)
            elif event.event_type == "stop_condition_met":
                _stop_spinner()
                _flush_markdown()
                console.print(f"\n[{MUTED}]⏹ {event.message}[/{MUTED}]")
            elif event.event_type == "turn_completed":
                maybe_sum = (event.metadata or {}).get("summary")
                if isinstance(maybe_sum, dict):
                    last_turn_summary = maybe_sum
    finally:
        _stop_spinner()
        _flush_markdown()

    console.print()
    summary = runtime.summarize_changes(state)
    if summary["changed_files"]:
        console.print(f"[bold {SUCCESS}]Files Changed:[/bold {SUCCESS}]")
        for f in summary["changed_files"]:
            console.print(f"  [{ACCENT}]•[/{ACCENT}] [bold #f8fafc]{f}[/bold #f8fafc]")
        if summary.get("diff"):
            console.print(
                Panel(
                    Syntax(summary["diff"], "diff", theme="monokai", line_numbers=True),
                    title="Diff",
                    box=box.ROUNDED,
                    border_style=BORDER,
                )
            )

    tok = summary["tokens"]
    ctx_val = tok.get("context", tok.get("prompt", 0))
    spend_val = tok.get("turn_spend", tok.get("total", 0))
    cached_val = tok.get("cached", 0)
    ratio_pct = (cached_val / tok["prompt"] * 100.0) if tok.get("prompt", 0) > 0 else 0.0
    if last_turn_summary is not None:
        elapsed_s = last_turn_summary.get("elapsed_ms", 0) / 1000.0
        console.print(
            f"[{DIM}]Summary: iterations={last_turn_summary.get('iterations', 0)} · "
            f"tools={last_turn_summary.get('tool_calls', 0)} · "
            f"files={len(last_turn_summary.get('files_changed', []))} · "
            f"commands={len(last_turn_summary.get('commands_run', []))} · "
            f"denied={len(last_turn_summary.get('denied_actions', []))} · "
            f"elapsed={elapsed_s:.2f}s[/{DIM}]"
        )
    console.print(
        f"[{DIM}]Tokens: session={tok['total']:,} "
        f"(prompt {tok['prompt']:,} · completion {tok['completion']:,} · "
        f"context {ctx_val:,} · turn_spend {spend_val:,} · cached {cached_val:,} [{ratio_pct:.1f}%])[/{DIM}]"
    )
    if summary.get("git_safety_ref"):
        ref = summary["git_safety_ref"]
        console.print(f"[{DIM}]Git safety ref: {ref} (restore via `git reset --hard {ref}`)[/{DIM}]")


def _handle_interactive_undo(
    runtime,
    state,
    prompt_session,
    target_turn: Optional[int],
    force: bool = False,
) -> None:
    """Preview diffs/conflicts and confirm before reverting files via /undo or /rewind."""
    from rich import box
    from rich.panel import Panel
    from rich.syntax import Syntax

    preview = runtime.preview_undo(state.session_id, target_turn=target_turn)
    if not preview.diffs and not preview.conflicts and target_turn is None:
        console.print(f"[{MUTED}]{preview.message}[/{MUTED}]")
        return

    for path_key, diff_txt in preview.diffs.items():
        if diff_txt.strip():
            console.print(
                Panel(
                    Syntax(diff_txt, "diff", theme="monokai", line_numbers=True),
                    title=f"Rollback Preview: {path_key}",
                    box=box.ROUNDED,
                    border_style=BORDER,
                )
            )

    effective_force = force
    if preview.conflicts and not force:
        console.print(f"[{WARNING}]⚠ External modifications detected:[/{WARNING}]")
        for c in preview.conflicts:
            console.print(f"  - [bold]{c['path']}[/bold]: {c['reason']}")
            if c.get("diff"):
                console.print(Syntax(c["diff"], "diff", theme="monokai"))
        try:
            ans = prompt_session.prompt("Overwrite externally modified files? [y/N]: ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            ans = ""
        if ans not in ("y", "yes"):
            console.print(f"[{MUTED}]Rollback cancelled.[/{MUTED}]")
            return
        effective_force = True
    elif not force:
        action_label = f"rewind to before turn {target_turn}" if target_turn is not None else "undo last turn changes"
        try:
            ans = prompt_session.prompt(f"Apply {action_label}? [y/N]: ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            ans = ""
        if ans not in ("y", "yes"):
            console.print(f"[{MUTED}]Rollback cancelled.[/{MUTED}]")
            return

    if target_turn is not None:
        report = runtime.rewind_to_turn(state.session_id, target_turn, state=state, force=effective_force)
    else:
        report = runtime.undo_last_turn(state.session_id, force=effective_force)
    style = SUCCESS if report.ok else ERROR
    console.print(f"[{style}]{report.message}[/{style}]")


def undo_command(
    session: str = typer.Option(..., "--session", "-s", help="Session ID to undo last turn changes for"),
    force: bool = typer.Option(False, "--force", "-f", help="Overwrite files modified externally since Relay wrote them"),
    workspace: Optional[Path] = typer.Option(None, "--workspace", "-w", help="Workspace path"),
) -> None:
    """Non-interactively revert the latest turn's file changes for a session."""
    from Relay.agent.runtime import AgentRuntime

    app_ctx = create_app_context(workspace_root=workspace)
    runtime = AgentRuntime(app_context=app_ctx)
    report = runtime.undo_last_turn(session, force=force)
    if not report.ok:
        console.print(f"[{ERROR}]{report.message}[/{ERROR}]")
        for c in report.conflicts:
            console.print(f"  [{WARNING}]{c['path']}: {c['reason']}[/{WARNING}]")
        raise typer.Exit(1)
    console.print(f"[{SUCCESS}]{report.message}[/{SUCCESS}]")


def _compute_ask_exit_code(state, cancelled: bool = False) -> int:
    """Map final agent state to documented headless exit codes (0, 1, 2, 3, 130)."""
    if cancelled or state.is_cancelled or state.finish_reason == "cancelled":
        return 130
    limit_reasons = {
        "max_iterations",
        "max_tool_calls",
        "task_timeout",
        "token_limit",
        "turn_token_budget",
        "repetitive_tool_loop",
        "no_progress_loop",
    }
    if state.finish_reason in limit_reasons:
        return 2
    if state.last_error:
        return 1
    if state.denied_actions and (not state.changed_files or state.finish_reason == "permission_denied"):
        return 3
    return 0


async def _run_turn_structured(runtime, state, prompt: str, stream_json: bool) -> str:
    """Execute a headless turn emitting stream-json lines or buffering final message for json."""
    import json
    import sys

    text_parts: list[str] = []
    async for event in runtime.run_turn(state, prompt):
        if event.event_type == "text_delta" and event.text_delta:
            text_parts.append(event.text_delta)
        if stream_json:
            sys.stdout.write(json.dumps(event.to_dict()) + "\n")
            sys.stdout.flush()
    return "".join(text_parts).strip()


def ask_command(
    prompt: Optional[str] = typer.Argument(None, help="Prompt or task instructions for Relay agent"),
    provider: Optional[str] = typer.Option(None, "--provider", "-p", help="Provider override"),
    model: Optional[str] = typer.Option(None, "--model", "-m", help="Model override"),
    workspace: Optional[Path] = typer.Option(None, "--workspace", "-w", help="Workspace path"),
    permission_mode: Optional[str] = typer.Option(None, "--mode", "--permission-mode", help="Permission mode (plan, ask, auto-edit, full-auto)"),
    from_plan: Optional[Path] = typer.Option(None, "--from-plan", help="Execute a previously saved plan markdown file"),
    allow: Optional[List[str]] = typer.Option(None, "--allow", help="Explicit allow rule (repeatable)"),
    deny: Optional[List[str]] = typer.Option(None, "--deny", help="Explicit deny rule applied across all modes (repeatable)"),
    output_format: str = typer.Option("text", "--output-format", help="Output format: text, json, or stream-json"),
    max_turn_spend_tokens: Optional[int] = typer.Option(None, "--max-turn-spend-tokens", help="Override max turn token spend budget"),
    max_iterations: Optional[int] = typer.Option(None, "--max-iterations", help="Override max iterations"),
) -> None:
    """Execute a task autonomously (interactive or headless CI) using the agent runtime."""
    import json
    import sys
    from Relay.agent.runtime import AgentRuntime
    from Relay.security.approval import ApprovalHandler
    from Relay.security.permissions import PermissionManager

    fmt = output_format if isinstance(output_format, str) else "text"
    if fmt not in ("text", "json", "stream-json"):
        console.print(f"[red]Error: Unsupported --output-format '{fmt}'. Expected text, json, or stream-json.[/red]")
        raise typer.Exit(1)

    plan_arg = from_plan if isinstance(from_plan, (str, Path)) else None
    prompt_text = prompt if isinstance(prompt, str) else ""
    perm_arg = permission_mode if isinstance(permission_mode, str) else None
    allow_rules = list(allow) if isinstance(allow, (list, tuple)) else []
    deny_rules = list(deny) if isinstance(deny, (list, tuple)) else []

    app_ctx = create_app_context(
        workspace_root=workspace,
        provider=provider,
        model=model,
    )
    if isinstance(max_iterations, int) and max_iterations >= 1:
        app_ctx.config.agent.max_iterations = max_iterations
    if isinstance(max_turn_spend_tokens, int) and max_turn_spend_tokens >= 0:
        app_ctx.config.agent.max_turn_spend_tokens = max_turn_spend_tokens

    if plan_arg is not None:
        plan_path = Path(plan_arg)
        if not plan_path.is_absolute():
            plan_path = (app_ctx.workspace_root / plan_path).resolve()
        if not plan_path.is_file():
            console.print(f"[red]Error: Plan file not found: {plan_arg}[/red]")
            raise typer.Exit(1)
        plan_body = plan_path.read_text(encoding="utf-8", errors="replace")
        effective_prompt = (
            f"{prompt_text}\n\nExecute the approved plan below:\n\n{plan_body}".strip()
            if prompt_text
            else f"Execute the approved implementation plan below:\n\n{plan_body}"
        )
        p_mode = perm_arg or ("auto-edit" if app_ctx.config.permission_mode == "plan" else app_ctx.config.permission_mode)
    else:
        if not prompt_text.strip():
            console.print("[red]Error: Provide a prompt or pass --from-plan <file>.[/red]")
            raise typer.Exit(1)
        effective_prompt = prompt_text
        p_mode = perm_arg or app_ctx.config.permission_mode

    perm_manager = PermissionManager(
        mode=p_mode,  # type: ignore[arg-type]
        workspace_root=app_ctx.workspace_root,
        allow_rules=allow_rules,
        deny_rules=deny_rules,
        security_config=app_ctx.config.security,
    )
    runtime = AgentRuntime(app_context=app_ctx, permission_manager=perm_manager)

    state = runtime.create_session(
        title=effective_prompt[:50],
        provider=provider or app_ctx.config.default_provider,
        model=model,
    )

    if plan_arg is not None:
        app_ctx.session_store.record_approval(
            session_id=state.session_id,
            action=f"execute_plan:{plan_arg}",
            risk="mode",
            decision="allow",
            reason=f"Explicit --from-plan execution in '{p_mode}' mode",
        )
        app_ctx.event_store.record_event(
            event_type="mode_changed",
            payload={"from": "plan", "to": p_mode, "via": "--from-plan", "plan": str(plan_arg)},
            session_id=state.session_id,
        )

    is_tty = bool(sys.stdin and not getattr(sys.stdin, "closed", False) and sys.stdin.isatty() and sys.stdout and sys.stdout.isatty())
    headless = (not is_tty) or fmt != "text"
    suppress = fmt != "text"
    final_message = ""
    cancelled = False

    try:
        with ApprovalHandler.headless_mode(enabled=headless, suppress_console=suppress):
            if fmt == "text":
                asyncio.run(_run_turn_stream(runtime, state, effective_prompt))
            else:
                final_message = asyncio.run(
                    _run_turn_structured(runtime, state, effective_prompt, stream_json=(fmt == "stream-json"))
                )
    except KeyboardInterrupt:
        cancelled = True
        runtime.cancel(state)
        if fmt == "text":
            console.print("\n[yellow]Task cancelled by user (Ctrl+C).[/yellow]")
    finally:
        runtime.shutdown()

    if fmt == "json":
        summary = runtime.summarize_changes(state)
        json_out = {
            "session_id": state.session_id,
            "stop_reason": state.finish_reason or ("cancelled" if cancelled else ("error" if state.last_error else "completed")),
            "final_message": final_message,
            "files_changed": summary["changed_files"],
            "usage": summary["tokens"],
            "denied_actions": summary["denied_actions"],
            "git_safety_ref": summary.get("git_safety_ref"),
        }
        sys.stdout.write(json.dumps(json_out, indent=2) + "\n")
        sys.stdout.flush()

    exit_code = _compute_ask_exit_code(state, cancelled=cancelled)
    if exit_code != 0:
        raise typer.Exit(exit_code)


def plan_command(
    prompt: str = typer.Argument(..., help="Task to analyze and plan without executing mutations"),
    provider: Optional[str] = typer.Option(None, "--provider", "-p", help="Provider override"),
    model: Optional[str] = typer.Option(None, "--model", "-m", help="Model override"),
    workspace: Optional[Path] = typer.Option(None, "--workspace", "-w", help="Workspace path"),
) -> None:
    """Analyze the repository and create an execution plan in read-only mode."""
    ask_command(
        prompt=f"Please inspect the codebase and create a detailed implementation plan for: {prompt}. Do not modify any files.",
        provider=provider,
        model=model,
        workspace=workspace,
        permission_mode="plan",
        from_plan=None,
        allow=None,
        deny=None,
        output_format="text",
        max_turn_spend_tokens=None,
        max_iterations=None,
    )


@eval_app.command("run")
def eval_run(
    scenario: Optional[str] = typer.Option(None, "--scenario", "-s", help="Filter to a specific scenario name"),
    provider: Optional[str] = typer.Option(None, "--provider", "-p", help="Live provider override"),
    model: Optional[str] = typer.Option(None, "--model", "-m", help="Live model override"),
    live: bool = typer.Option(False, "--live", help="Include live scenarios"),
    out: Optional[Path] = typer.Option(None, "--out", "-o", help="Write JSON evaluation report to path"),
) -> None:
    """Execute evaluation scenarios and report metrics."""
    from rich import box
    from rich.table import Table
    from Relay.evals.runner import run_eval_suite

    report = asyncio.run(
        run_eval_suite(
            include_live=live,
            name_filter=scenario,
            live_provider=provider,
            live_model=model,
        )
    )

    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(report.model_dump_json(indent=2), encoding="utf-8")
        console.print(f"[{SUCCESS}]Evaluation report written to {out}[/{SUCCESS}]")

    table = Table(
        title=f"Relay Evaluation Report ({report.summary.passed}/{report.summary.total} passed)",
        title_style="bold #f8fafc",
        box=box.ROUNDED,
        border_style=BORDER,
        header_style=f"bold {ACCENT}",
    )
    table.add_column("Scenario", style="bold #f8fafc")
    table.add_column("Status", justify="center")
    table.add_column("Iter", justify="right")
    table.add_column("Tools", justify="right")
    table.add_column("In/Out Tok", justify="right")
    table.add_column("EditFail", justify="right")
    table.add_column("Time(s)", justify="right")

    for r in report.scenarios:
        status_cell = f"[{SUCCESS}]PASS[/{SUCCESS}]" if r.success else f"[{ERROR}]FAIL[/{ERROR}]"
        table.add_row(
            r.name,
            status_cell,
            str(r.iterations),
            str(r.tool_calls),
            f"{r.tokens.input}/{r.tokens.output}",
            str(r.edit_failures),
            f"{r.wall_time_s:.2f}",
        )
        if not r.success and r.failure_reasons:
            console.print(f"[{ERROR}]  {r.name}: {'; '.join(r.failure_reasons)}[/{ERROR}]")

    console.print(table)
    if report.summary.failed > 0 or report.summary.total == 0:
        raise typer.Exit(1)


@eval_app.command("compare")
def eval_compare(
    baseline: Path = typer.Argument(..., help="Baseline evaluation report JSON"),
    current: Path = typer.Argument(..., help="New evaluation report JSON"),
) -> None:
    """Compare two evaluation reports and flag regressions."""
    from Relay.evals.compare import compare_reports, format_comparison, load_report

    base_report = load_report(baseline)
    curr_report = load_report(current)
    cmp = compare_reports(base_report, curr_report)
    console.print(format_comparison(cmp))
    if cmp.has_regressions:
        raise typer.Exit(1)


def trace_command(
    session_id: str = typer.Argument(..., help="Session ID (or prefix) to inspect trace timeline"),
    json_output: bool = typer.Option(False, "--json", help="Print normalized trace as JSON"),
    workspace: Optional[Path] = typer.Option(None, "--workspace", "-w", help="Workspace path"),
) -> None:
    """Display the structured execution trace timeline for a recorded session."""
    import json
    import sys
    from Relay.cli.trace import build_trace_report, render_trace_timeline

    app_ctx = create_app_context(workspace_root=workspace)
    sess = app_ctx.session_store.get_session(session_id)
    if not sess:
        matches = [s for s in app_ctx.session_store.list_sessions() if s["id"].startswith(session_id)]
        if len(matches) == 1:
            sess = matches[0]
            session_id = sess["id"]
        else:
            console.print(f"[red]Session '{session_id}' not found.[/red]")
            raise typer.Exit(1)

    events = app_ctx.event_store.list_events_for_session(session_id)
    report = build_trace_report(sess, events)
    if json_output:
        sys.stdout.write(json.dumps(report, indent=2) + "\n")
        sys.stdout.flush()
    else:
        render_trace_timeline(report, target_console=console)
