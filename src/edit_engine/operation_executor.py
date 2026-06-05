from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List

from src.agent.structured_editor import execute_operations


@dataclass
class OperationExecutionResult:
    ok: bool
    updated_content: str
    operations_executed: List[Dict[str, Any]]
    verification: Dict[str, Any]
    error: str = ""


class OperationExecutor:
    """
    Deterministic operation executor wrapper.
    """

    def execute(self, path: str, original_content: str, operations: List[Dict[str, Any]]) -> OperationExecutionResult:
        result = execute_operations(path, original_content, operations or [])
        return OperationExecutionResult(
            ok=bool(result.ok),
            updated_content=result.updated_content,
            operations_executed=list(result.operations_executed or []),
            verification=dict(result.verification or {}),
            error=str(result.error or ""),
        )
