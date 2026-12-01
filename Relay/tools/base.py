"""Base classes and execution contract for Relay tools (Section 8)."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, Literal, Optional

ToolCategory = Literal["read", "write", "execute", "git"]


@dataclass
class ToolError:
    """Structured, actionable error returned to the model and telemetry."""

    code: str
    message: str
    hint: Optional[str] = None

    def format_for_model(self) -> str:
        if self.hint:
            return f"Error: {self.message} Hint: {self.hint}"
        return f"Error: {self.message}"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "code": self.code,
            "message": self.message,
            "hint": self.hint,
        }


@dataclass
class ToolResult:
    content: str
    success: bool = True
    exit_code: Optional[int] = None
    duration_ms: int = 0
    error: Optional[str] = None
    tool_error: Optional[ToolError] = None
    raw_content: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def failure(
        cls,
        code: str,
        message: str,
        hint: Optional[str] = None,
        *,
        exit_code: Optional[int] = None,
        duration_ms: int = 0,
        raw_content: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
        content: Optional[str] = None,
    ) -> "ToolResult":
        err = ToolError(code=code, message=message, hint=hint)
        return cls(
            content=content if content is not None else err.format_for_model(),
            success=False,
            exit_code=exit_code,
            duration_ms=duration_ms,
            error=code,
            tool_error=err,
            raw_content=raw_content,
            metadata=dict(metadata) if metadata else {},
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "content": self.content,
            "success": self.success,
            "exit_code": self.exit_code,
            "duration_ms": self.duration_ms,
            "error": self.error,
            "tool_error": self.tool_error.to_dict() if self.tool_error else None,
            "metadata": dict(self.metadata),
        }


class BaseTool(ABC):
    """Abstract base class for all agent tools."""

    name: str
    description: str
    category: ToolCategory
    parameters: Dict[str, Any]

    @abstractmethod
    def run(self, arguments: Dict[str, Any], context: Any) -> ToolResult:
        """Execute the tool with validated arguments."""
        pass
