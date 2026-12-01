"""Schema validation and fuzz tests for all built-in Relay tools (Harness Phase 2.4)."""

from __future__ import annotations

from pathlib import Path

import pytest

from Relay.providers.base import ToolCall
from Relay.security.permissions import PermissionManager
from Relay.tools.registry import create_default_registry


class _FuzzContext:
    def __init__(self, workspace_root: Path):
        self.workspace_root = workspace_root
        self.headless = True
        self.strict_argument_validation = True


def _wrong_type_value(prop_schema: dict):
    expected = prop_schema.get("type")
    if expected == "string":
        return 12345
    if expected == "integer":
        return True  # bool must never pass integer validation
    if expected == "number":
        return "not-a-number"
    if expected == "boolean":
        return "yes"
    if expected == "array":
        return {"not": "a list"}
    if expected == "object":
        return ["not", "an", "object"]
    return object()


def test_parse_arguments_strict_rejects_malformed_payloads():
    for raw in ("", "   ", "[1, 2, 3]", '"just a string"', "{bad json", '{"a": 1,}'):
        tc = ToolCall(id="fuzz", name="read_file", arguments=raw)
        with pytest.raises(ValueError):
            tc.parse_arguments_strict()


def test_fuzz_all_registered_tools_never_crash(tmp_path: Path):
    (tmp_path / "sample.py").write_text("x = 1\n", encoding="utf-8")
    perm_mgr = PermissionManager(tmp_path, mode="full-auto")
    registry = create_default_registry(permission_manager=perm_mgr)
    ctx = _FuzzContext(tmp_path)

    for tool in registry.list_tools():
        schema = tool.parameters or {}
        required = schema.get("required") or []
        props = schema.get("properties") or {}

        # 1. Non-object payload
        res_non_dict = registry.execute(tool.name, ["not", "a", "dict"], ctx)  # type: ignore[arg-type]
        assert res_non_dict.success is False
        assert res_non_dict.error == "invalid_arguments"

        # 2. Missing required arguments
        if required:
            res_empty = registry.execute(tool.name, {}, ctx)
            assert res_empty.success is False
            assert res_empty.error == "invalid_arguments"
            assert res_empty.tool_error is not None

        # 3. Extra unexpected argument
        res_extra = registry.execute(tool.name, {"__unexpected_fuzz__": "x"}, ctx)
        assert res_extra.success is False
        assert res_extra.error == "invalid_arguments"

        # 4. Wrong type per property (with required fields stubbed validly)
        base_valid = {}
        for rk in required:
            rp = props.get(rk, {})
            rtype = rp.get("type")
            if rtype == "string":
                base_valid[rk] = "sample.py"
            elif rtype == "array":
                base_valid[rk] = [{"old_str": "x = 1", "new_str": "x = 2"}]
            elif rtype == "integer":
                base_valid[rk] = 1
            elif rtype == "boolean":
                base_valid[rk] = False

        for prop_name, prop_schema in props.items():
            bad_args = dict(base_valid)
            bad_args[prop_name] = _wrong_type_value(prop_schema)
            res_bad = registry.execute(tool.name, bad_args, ctx)
            assert res_bad.success is False
            assert res_bad.error == "invalid_arguments"

            if prop_schema.get("type") == "string":
                huge_args = dict(base_valid)
                huge_args[prop_name] = "a" * 2_000_050
                res_huge = registry.execute(tool.name, huge_args, ctx)
                assert res_huge.success is False
                assert res_huge.error == "invalid_arguments"
            elif prop_schema.get("type") == "array":
                huge_arr_args = dict(base_valid)
                huge_arr_args[prop_name] = [{"old_str": "a", "new_str": "b"}] * 550
                res_huge_arr = registry.execute(tool.name, huge_arr_args, ctx)
                assert res_huge_arr.success is False
                assert res_huge_arr.error == "invalid_arguments"
