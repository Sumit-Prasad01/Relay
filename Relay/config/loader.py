"""Configuration loader implementing precedence hierarchy (Section 15)."""

import os
import sys
from pathlib import Path
from typing import Any, Dict, Optional

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib

from Relay.config.defaults import get_default_config
from Relay.config.schemas import RootConfig
from Relay.utils.errors import ConfigurationError
from Relay.utils.paths import get_default_config_path


def _deep_update(source: Dict[str, Any], overrides: Dict[str, Any]) -> Dict[str, Any]:
    for key, value in overrides.items():
        if isinstance(value, dict) and key in source and isinstance(source[key], dict):
            _deep_update(source[key], value)
        else:
            source[key] = value
    return source


def _read_toml_file(path: Path) -> Dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        with open(path, "rb") as f:
            return tomllib.load(f)
    except Exception as e:
        raise ConfigurationError(f"Failed to parse configuration file {path}: {e}")


def _record_sources(
    sources: Dict[str, str],
    data: Any,
    source_name: str,
    prefix: str = "",
) -> None:
    if isinstance(data, dict):
        for key, value in data.items():
            full_key = f"{prefix}.{key}" if prefix else str(key)
            if isinstance(value, dict) and value:
                _record_sources(sources, value, source_name, full_key)
            else:
                sources[full_key] = source_name


def _collect_leaf_sources(
    sources: Dict[str, str],
    data: Any,
    prefix: str = "",
) -> Dict[str, str]:
    out: Dict[str, str] = {}
    if isinstance(data, dict):
        for key, value in data.items():
            full_key = f"{prefix}.{key}" if prefix else str(key)
            if isinstance(value, dict) and value:
                out.update(_collect_leaf_sources(sources, value, full_key))
            else:
                out[full_key] = sources.get(full_key, "default")
    return out


def find_workspace_config_file(workspace_root: Optional[Path]) -> Optional[Path]:
    """Return active workspace config file (.relay/config.toml or relay.toml) if present."""
    if not workspace_root:
        return None
    for ws_file in (workspace_root / ".relay" / "config.toml", workspace_root / "relay.toml"):
        if ws_file.is_file():
            return ws_file
    return None


def load_config_with_sources(
    workspace_root: Optional[Path] = None,
    config_path: Optional[Path] = None,
    cli_provider: Optional[str] = None,
    cli_model: Optional[str] = None,
    cli_api_key: Optional[str] = None,
) -> tuple[RootConfig, Dict[str, str]]:
    """Load configuration and return (RootConfig, dotted_key -> source) provenance map."""
    base = get_default_config()
    raw = base.model_dump()
    raw_sources: Dict[str, str] = {}
    _record_sources(raw_sources, raw, "default")

    # 4. User configuration
    user_cfg_path = config_path or get_default_config_path()
    user_data = _read_toml_file(user_cfg_path)
    _deep_update(raw, user_data)
    _record_sources(raw_sources, user_data, "global")

    # 3. Workspace configuration
    ws_file = find_workspace_config_file(workspace_root)
    if ws_file is not None:
        ws_data = _read_toml_file(ws_file)
        if "providers" in ws_data and isinstance(ws_data["providers"], dict):
            for p in ws_data["providers"].values():
                if isinstance(p, dict):
                    p.pop("credential_ref", None)
        _deep_update(raw, ws_data)
        _record_sources(raw_sources, ws_data, "workspace")

    # 2. Environment variables
    if os.environ.get("RELAY_DEFAULT_PROVIDER"):
        raw["default_provider"] = os.environ["RELAY_DEFAULT_PROVIDER"]
        raw_sources["default_provider"] = "env"
    if os.environ.get("RELAY_DEFAULT_MODEL"):
        raw["default_model"] = os.environ["RELAY_DEFAULT_MODEL"]
        raw_sources["default_model"] = "env"
    if os.environ.get("RELAY_PERMISSION_MODE"):
        raw["permission_mode"] = os.environ["RELAY_PERMISSION_MODE"]
        raw_sources["permission_mode"] = "env"

    # 1. CLI flags (highest priority)
    if cli_provider:
        raw["default_provider"] = cli_provider.lower().strip()
        raw_sources["default_provider"] = "cli"
    if cli_model:
        raw["default_model"] = cli_model.strip()
        raw_sources["default_model"] = "cli"
        curr_provider = raw["default_provider"]
        if curr_provider in raw.get("providers", {}):
            raw["providers"][curr_provider]["model"] = cli_model.strip()
            raw_sources[f"providers.{curr_provider}.model"] = "cli"

    if cli_api_key:
        curr_provider = raw["default_provider"]
        env_var_name = f"{curr_provider.upper()}_API_KEY"
        os.environ[env_var_name] = cli_api_key.strip()

    try:
        validated = RootConfig.model_validate(raw)
    except Exception as e:
        raise ConfigurationError(f"Configuration validation failed: {e}")

    leaf_sources = _collect_leaf_sources(raw_sources, validated.model_dump())
    return validated, leaf_sources


def validate_config_files(
    workspace_root: Optional[Path] = None,
    config_path: Optional[Path] = None,
) -> tuple[bool, list[str], Optional[RootConfig]]:
    """Validate TOML syntax and RootConfig schema for global and workspace config files."""
    errors: list[str] = []
    user_cfg_path = config_path or get_default_config_path()
    for label, path in (
        ("global", user_cfg_path),
        ("workspace", find_workspace_config_file(workspace_root)),
    ):
        if path is not None and path.is_file():
            try:
                _read_toml_file(path)
            except ConfigurationError as e:
                errors.append(f"[{label}] {e}")

    if errors:
        return False, errors, None

    try:
        cfg, _ = load_config_with_sources(workspace_root=workspace_root, config_path=config_path)
        return True, [], cfg
    except ConfigurationError as e:
        return False, [str(e)], None


def load_config(
    workspace_root: Optional[Path] = None,
    config_path: Optional[Path] = None,
    cli_provider: Optional[str] = None,
    cli_model: Optional[str] = None,
    cli_api_key: Optional[str] = None,
) -> RootConfig:
    """Load configuration following precedence:
    1. CLI flags (provider, model, api_key)
    2. Environment variables
    3. Workspace configuration (.relay/config.toml or relay.toml)
    4. User configuration (~/.config/relay/config.toml)
    5. Application defaults
    """
    cfg, _ = load_config_with_sources(
        workspace_root=workspace_root,
        config_path=config_path,
        cli_provider=cli_provider,
        cli_model=cli_model,
        cli_api_key=cli_api_key,
    )
    return cfg
