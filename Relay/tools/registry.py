"""Tool registry and dispatcher with permission gates and audit logging (Section 7.5 & 8)."""

import time
from typing import Any, Dict, List, Optional

from Relay.providers.base import ToolDefinition
from Relay.security.approval import ApprovalHandler
from Relay.security.permissions import PermissionAction, PermissionManager
from Relay.tools.base import BaseTool, ToolResult
from Relay.utils.logging import redact_secrets


_MAX_ARG_STRING_CHARS = 2_000_000
_MAX_ARG_ARRAY_ITEMS = 500


def validate_tool_arguments(schema: Dict[str, Any], arguments: Any) -> Optional[str]:
    """Validate tool arguments against a JSON schema subset; return error message or None."""
    if not isinstance(arguments, dict):
        return f"Tool arguments must be a JSON object, got {type(arguments).__name__}."

    if not schema:
        return None

    properties = schema.get("properties") or {}
    required = schema.get("required") or []

    for req_key in required:
        if req_key not in arguments or arguments[req_key] is None:
            return f"Missing required argument '{req_key}'."

    for key, val in arguments.items():
        if len(key) > 128:
            return f"Argument name '{key[:32]}...' exceeds maximum length."
        if properties and key not in properties and schema.get("additionalProperties") is not True:
            allowed = ", ".join(sorted(properties.keys()))
            return f"Unexpected argument '{key}'. Allowed parameters: {allowed}."
        if not properties and schema.get("type") == "object" and schema.get("additionalProperties") is not True:
            return f"Unexpected argument '{key}'. This tool takes no parameters."
        if val is None:
            continue
        prop_schema = properties.get(key)
        if not isinstance(prop_schema, dict):
            continue
        err = _validate_value_type(key, val, prop_schema)
        if err:
            return err
    return None


def _validate_value_type(name: str, val: Any, prop_schema: Dict[str, Any]) -> Optional[str]:
    expected_type = prop_schema.get("type")
    if expected_type == "string":
        if not isinstance(val, str):
            return f"Argument '{name}' must be a string, got {type(val).__name__}."
        if len(val) > _MAX_ARG_STRING_CHARS:
            return f"Argument '{name}' exceeds maximum string length ({_MAX_ARG_STRING_CHARS:,} chars)."
    elif expected_type == "integer":
        if isinstance(val, bool) or not isinstance(val, int):
            return f"Argument '{name}' must be an integer, got {type(val).__name__}."
    elif expected_type == "number":
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            return f"Argument '{name}' must be a number, got {type(val).__name__}."
    elif expected_type == "boolean":
        if not isinstance(val, bool):
            return f"Argument '{name}' must be a boolean, got {type(val).__name__}."
    elif expected_type == "array":
        if not isinstance(val, list):
            return f"Argument '{name}' must be an array, got {type(val).__name__}."
        if len(val) > _MAX_ARG_ARRAY_ITEMS:
            return f"Argument '{name}' exceeds maximum array length ({_MAX_ARG_ARRAY_ITEMS})."
        item_schema = prop_schema.get("items")
        if isinstance(item_schema, dict):
            for idx, item in enumerate(val):
                err = _validate_value_type(f"{name}[{idx}]", item, item_schema)
                if err:
                    return err
    elif expected_type == "object":
        if not isinstance(val, dict):
            return f"Argument '{name}' must be an object, got {type(val).__name__}."
        sub_props = prop_schema.get("properties") or {}
        for req_sub in prop_schema.get("required") or []:
            if req_sub not in val or val[req_sub] is None:
                return f"Missing required field '{name}.{req_sub}'."
        for sub_k, sub_v in val.items():
            if sub_v is not None and sub_k in sub_props and isinstance(sub_props[sub_k], dict):
                err = _validate_value_type(f"{name}.{sub_k}", sub_v, sub_props[sub_k])
                if err:
                    return err

    enum_vals = prop_schema.get("enum")
    if enum_vals is not None and val not in enum_vals:
        return f"Argument '{name}' must be one of {enum_vals}, got {val!r}."
    return None


class ToolRegistry:
    """Manages tool registration, schema export, and execution with security controls."""

    def __init__(self, permission_manager: Optional[PermissionManager] = None):
        self._tools: Dict[str, BaseTool] = {}
        self.permission_manager = permission_manager

    def register(self, tool: BaseTool) -> None:
        self._tools[tool.name] = tool

    def get_tool(self, name: str) -> Optional[BaseTool]:
        return self._tools.get(name)

    def list_tools(self) -> List[BaseTool]:
        return sorted(self._tools.values(), key=lambda t: t.name)

    def get_schemas(self) -> List[ToolDefinition]:
        """Convert registered tools to provider ToolDefinitions in deterministic name order."""
        return [
            ToolDefinition(
                name=t.name,
                description=t.description,
                parameters=t.parameters,
            )
            for t in self.list_tools()
        ]

    def execute(self, name: str, arguments: Dict[str, Any], context: Any) -> ToolResult:
        """Execute a tool call passing through permission policy and validation."""
        start_time = time.time()
        tool = self._tools.get(name)
        if not tool:
            return ToolResult.failure(
                code="tool_not_found",
                message=f"Unknown tool '{name}'. Available: {', '.join(sorted(self._tools.keys()))}.",
                hint="Call only tools declared in your active tool schemas.",
            )

        # 0. Strict argument schema validation
        if getattr(context, "strict_argument_validation", True):
            arg_err = validate_tool_arguments(tool.parameters, arguments)
            if arg_err:
                return ToolResult.failure(
                    code="invalid_arguments",
                    message=f"Invalid tool arguments for '{name}': {arg_err}",
                    hint=f"Check the JSON schema for '{name}' and retry with valid argument types.",
                )

        # 1. Permission evaluation
        if self.permission_manager:
            tainted = bool(getattr(context, "tainted", False))
            action, reason = self.permission_manager.evaluate_tool(
                tool_name=name,
                category=tool.category,
                arguments=arguments,
                tainted=tainted,
            )
            if action == PermissionAction.DENY:
                return ToolResult.failure(
                    code="permission_denied",
                    message=reason or f"Action '{name}' is blocked by permission policy.",
                    hint="Stay within workspace boundaries or switch permission mode if appropriate.",
                    content=f"Blocked by policy: {reason}",
                )
            if action == PermissionAction.ASK:
                target = arguments.get("command") or arguments.get("path")
                decision = ApprovalHandler.request_approval(reason or f"Approve {name}", target)
                if isinstance(decision, bool):
                    approved = decision
                    decision_action = "allow" if approved else "deny"
                    instruction = None
                else:
                    approved = decision.approved
                    decision_action = decision.action
                    instruction = decision.instruction

                if not approved:
                    if decision_action == "instruct" and instruction:
                        msg = (
                            f"User declined '{name}' and gave explicit instructions to follow instead: "
                            f"{instruction}"
                        )
                        return ToolResult.failure(
                            code="user_instructed",
                            message=msg,
                            hint="Follow the user's explicit instruction instead.",
                            content=msg,
                        )
                    return ToolResult.failure(
                        code="user_denied",
                        message="User rejected this tool execution.",
                        hint="Choose a safer alternative or ask the user how to proceed.",
                        content="User rejected this tool execution.",
                    )

        # 2. Tool execution with exception bounding
        try:
            result = tool.run(arguments, context)
            duration_ms = int((time.time() - start_time) * 1000)
            result.duration_ms = duration_ms
            result.content = redact_secrets(result.content)
            if result.raw_content is not None:
                result.raw_content = redact_secrets(result.raw_content)
            return result
        except Exception as e:
            duration_ms = int((time.time() - start_time) * 1000)
            return ToolResult.failure(
                code="execution_error",
                message=f"Error executing {name}: {type(e).__name__}: {e}",
                hint="Inspect the error and tool arguments, then retry or choose another approach.",
                duration_ms=duration_ms,
            )


def create_default_registry(
    permission_manager: Optional[PermissionManager] = None,
) -> ToolRegistry:
    """Create and populate registry with initial tool catalog (Section 8.1)."""
    from Relay.tools.ask_user import AskUserTool
    from Relay.tools.diagnostics import DiagnoseProjectTool, GetDiagnosticsTool, GetEnvironmentTool
    from Relay.tools.filesystem import FindFilesTool, ListFilesTool, ReadFileTool, WriteFileTool
    from Relay.tools.git import GitBranchTool, GitCommitTool, GitDiffTool, GitLogTool, GitStatusTool
    from Relay.tools.patch import ApplyPatchTool, EditFileTool, MultiEditTool
    from Relay.tools.search import SearchCodeTool
    from Relay.tools.terminal import RunCommandTool
    from Relay.tools.tests import RunTestsTool
    from Relay.tools.todo import TodoWriteTool

    registry = ToolRegistry(permission_manager=permission_manager)
    for tool_cls in [
        ListFilesTool,
        FindFilesTool,
        ReadFileTool,
        WriteFileTool,
        EditFileTool,
        MultiEditTool,
        ApplyPatchTool,
        SearchCodeTool,
        RunCommandTool,
        RunTestsTool,
        GitStatusTool,
        GitDiffTool,
        GitLogTool,
        GitBranchTool,
        GitCommitTool,
        DiagnoseProjectTool,
        GetDiagnosticsTool,
        GetEnvironmentTool,
        AskUserTool,
        TodoWriteTool,
    ]:
        registry.register(tool_cls())

    return registry
