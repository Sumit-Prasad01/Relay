"""MCP tool registration, namespacing, and lifecycle manager (Section 14.4)."""

import json
import logging
from pathlib import Path
from typing import Any, Dict, Optional

from Relay.context.tokenizer import estimate_tokens

from Relay.tools.base import BaseTool, ToolCategory, ToolResult
from Relay.tools.mcp.client import MCPServerConfig, MCPStdioClient
from Relay.tools.mcp.policy import MCPToolPolicy
from Relay.tools.registry import ToolRegistry
from Relay.utils.logging import get_logger

logger = get_logger(__name__)


class MCPToolWrapper(BaseTool):
    """Wraps an external MCP tool as an internal Relay BaseTool."""

    def __init__(
        self,
        server_name: str,
        original_name: str,
        description: str,
        parameters: Dict[str, Any],
        category: ToolCategory,
        client: MCPStdioClient,
    ):
        self.server_name = server_name
        self.original_name = original_name
        self.name = f"mcp__{server_name}__{original_name}"
        self.description = f"[{server_name}] {description}"
        self.parameters = parameters
        self.category = category
        self.client = client

    def run(self, arguments: Dict[str, Any], context: Any) -> ToolResult:
        """Forward invocation to the MCP server client."""
        try:
            output = self.client.call_tool(self.original_name, arguments)
            return ToolResult(content=output, success=True)
        except Exception as e:
            return ToolResult(content=f"MCP Error ({self.name}): {e}", success=False, error=str(e))


class MCPManager:
    """Manages MCP server discovery, connections, and tool registration into ToolRegistry."""

    def __init__(self, workspace_root: Path):
        self.workspace_root = workspace_root.resolve()
        self.servers: Dict[str, MCPServerConfig] = {}
        self.policies: Dict[str, MCPToolPolicy] = {}
        self.clients: Dict[str, MCPStdioClient] = {}
        self.last_schema_warning: Optional[str] = None

    def register_server(
        self,
        config: MCPServerConfig,
        policy: Optional[MCPToolPolicy] = None,
    ) -> None:
        self.servers[config.name] = config
        self.policies[config.name] = policy or MCPToolPolicy(server_name=config.name, trusted=config.trusted)

    def attach_tools(self, registry: ToolRegistry) -> int:
        """Discover tools from all enabled MCP servers and register them into the registry."""
        count = 0
        for name, cfg in self.servers.items():
            if not cfg.enabled:
                continue

            policy = self.policies.get(name) or MCPToolPolicy(server_name=name, trusted=cfg.trusted)
            client = MCPStdioClient(cfg, self.workspace_root)
            self.clients[name] = client

            try:
                tools_data = client.list_tools()
                for t in tools_data:
                    tool_name = t.get("name", "")
                    if not policy.is_allowed(tool_name):
                        continue

                    category = policy.get_category(tool_name)
                    desc = t.get("description", "")
                    params = t.get("inputSchema", {})

                    wrapper = MCPToolWrapper(
                        server_name=name,
                        original_name=tool_name,
                        description=desc,
                        parameters=params,
                        category=category,
                        client=client,
                    )
                    registry.register(wrapper)
                    count += 1
            except Exception as e:
                logger.warning(f"Could not load tools from MCP server '{name}': {e}")

        return count

    @staticmethod
    def estimate_mcp_schema_tokens(registry: ToolRegistry) -> int:
        """Estimate token footprint of currently exposed MCP tool schemas."""
        total = 0
        for schema in registry.get_schemas():
            if schema.name.startswith("mcp__"):
                total += estimate_tokens(json.dumps(schema.model_dump()))
        return total

    def check_schema_threshold(self, registry: ToolRegistry, threshold_tokens: int = 3000) -> Optional[str]:
        """Log a debug warning if attached MCP tool schemas exceed threshold_tokens."""
        mcp_tokens = self.estimate_mcp_schema_tokens(registry)
        if mcp_tokens > threshold_tokens:
            msg = (
                f"MCP tool schemas consume ~{mcp_tokens:,} tokens (exceeds {threshold_tokens:,}); "
                "use '/mcp disable <server>' to reduce prompt overhead."
            )
            self.last_schema_warning = msg
            if logger.isEnabledFor(logging.DEBUG):
                logger.warning(msg)
            return msg
        self.last_schema_warning = None
        return None

    def attach_from_config(self, registry: ToolRegistry, mcp_config: Any) -> int:
        """Register enabled servers from MCPConfig, attach their tools, and check token footprint."""
        servers = getattr(mcp_config, "servers", None) or {}
        for name, entry in servers.items():
            enabled = bool(getattr(entry, "enabled", True))
            command = str(getattr(entry, "command", "") or "").strip()
            if name not in self.servers and command:
                self.register_server(
                    MCPServerConfig(
                        name=name,
                        command=command,
                        args=list(getattr(entry, "args", []) or []),
                        env=dict(getattr(entry, "env", {}) or {}),
                        enabled=enabled,
                        trusted=bool(getattr(entry, "trusted", False)),
                        timeout_seconds=int(getattr(entry, "timeout_seconds", 30)),
                    )
                )
            if not enabled:
                registry.disable_mcp_server(name)
        count = self.attach_tools(registry)
        threshold = int(getattr(mcp_config, "schema_warn_threshold_tokens", 3000))
        self.check_schema_threshold(registry, threshold_tokens=threshold)
        return count

    def shutdown(self) -> None:
        """Close all open MCP client processes."""
        for client in self.clients.values():
            client.close()
