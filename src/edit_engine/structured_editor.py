from __future__ import annotations

import difflib
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from src.edit_engine.edit_validator import EditValidationEngine
from src.edit_engine.operation_executor import OperationExecutor


@dataclass
class HybridStrategy:
    strategy: str
    reason: str


class StructuredEditingEngine:
    """
    High-level editing coordinator:
    - chooses a hybrid strategy
    - executes deterministic operations when requested
    - prepares diff metadata for logging/UI
    """

    def __init__(
        self,
        *,
        operation_executor: Optional[OperationExecutor] = None,
        validator: Optional[EditValidationEngine] = None,
    ):
        self.executor = operation_executor or OperationExecutor()
        self.validator = validator or EditValidationEngine()

    def choose_strategy(
        self,
        *,
        original_content: str,
        desired_content: Optional[str],
        operations: Optional[List[Dict[str, Any]]] = None,
        patch_text: str = "",
    ) -> HybridStrategy:
        if operations:
            if len(operations) <= 4:
                return HybridStrategy("structured_operation", "Small deterministic operation set.")
            return HybridStrategy("patch", "Operation set is moderate; patch application may be cleaner.")

        if desired_content is None:
            return HybridStrategy("patch", "No full desired content was provided.")

        before = (original_content or "").splitlines()
        after = (desired_content or "").splitlines()
        delta = abs(len(after) - len(before))
        if before == after:
            return HybridStrategy("no_change", "Desired content matches existing content.")
        if patch_text.strip():
            if delta <= 20:
                return HybridStrategy("patch", "Patch text provided for moderate change.")
            return HybridStrategy("safe_replace", "Patch provided but change is broad; safe replacement preferred.")
        if delta <= 12:
            return HybridStrategy("structured_operation", "Change is small; use deterministic operation.")
        if delta <= 60:
            return HybridStrategy("patch", "Change is moderate; patch strategy selected.")
        return HybridStrategy("safe_replace", "Complex change; full safe replacement selected.")

    def execute_structured(self, path: str, original_content: str, operations: List[Dict[str, Any]]) -> Dict[str, Any]:
        executed = self.executor.execute(path, original_content, operations or [])
        if not executed.ok:
            return {
                "ok": False,
                "message": executed.error or "Operation execution failed.",
                "operations_executed": executed.operations_executed,
                "verification": executed.verification,
                "updated_content": original_content,
            }

        verify = self.validator.verify_content(executed.updated_content)
        if not verify.ok:
            return {
                "ok": False,
                "message": verify.message,
                "operations_executed": executed.operations_executed,
                "verification": verify.details,
                "updated_content": original_content,
            }

        syntax = self.validator.validate_syntax_for_path(path, executed.updated_content)
        if not syntax.ok:
            return {
                "ok": False,
                "message": syntax.message,
                "operations_executed": executed.operations_executed,
                "verification": syntax.details,
                "updated_content": original_content,
            }

        diff_preview = self._diff_preview(path, original_content, executed.updated_content, context=3, max_chars=8_000)
        lines_added, lines_removed = self._diff_line_counts(original_content, executed.updated_content)
        return {
            "ok": True,
            "message": "Structured operations executed successfully.",
            "operations_executed": executed.operations_executed,
            "verification": executed.verification,
            "updated_content": executed.updated_content,
            "diff_preview": diff_preview,
            "lines_added": lines_added,
            "lines_removed": lines_removed,
            "edit_method_selected": "structured_edit",
        }

    @staticmethod
    def _diff_preview(path: str, before: str, after: str, *, context: int = 3, max_chars: int = 8000) -> str:
        diff = "".join(
            difflib.unified_diff(
                (before or "").splitlines(keepends=True),
                (after or "").splitlines(keepends=True),
                fromfile=f"a/{path}",
                tofile=f"b/{path}",
                n=context,
            )
        )
        return diff[:max_chars]

    @staticmethod
    def _diff_line_counts(before: str, after: str) -> tuple[int, int]:
        added = 0
        removed = 0
        for line in difflib.unified_diff(
            (before or "").splitlines(keepends=False),
            (after or "").splitlines(keepends=False),
            lineterm="",
        ):
            if line.startswith(("+++", "---", "@@")):
                continue
            if line.startswith("+"):
                added += 1
            elif line.startswith("-"):
                removed += 1
        return added, removed
