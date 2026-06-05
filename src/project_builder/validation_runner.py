from __future__ import annotations

import os
from typing import Any, Dict, List, Optional

from src.app_logging import get_logger
from src.path_safety import safe_join_project
from src.validators.syntax_validator import SyntaxValidationEngine


class ProjectValidationRunner:
    def __init__(self, validator: Optional[SyntaxValidationEngine] = None):
        self.logger = get_logger("ai_agnt.project_validation")
        self.validator = validator or SyntaxValidationEngine()

    def validate_files(self, project_dir: str, files: List[str]) -> Dict[str, Any]:
        passed: List[str] = []
        failed: Dict[str, str] = {}
        for rel in files:
            try:
                target = safe_join_project(project_dir, rel)
                result = self.validator.validate_file(str(target))
                if result.get("ok"):
                    passed.append(rel)
                else:
                    failed[rel] = str(result.get("message", "Validation failed"))
            except Exception as exc:
                failed[rel] = str(exc)
        return {"ok": not failed, "passed": passed, "failed": failed}

    async def attempt_fix_once(
        self,
        *,
        project_dir: str,
        task: str,
        failed_map: Dict[str, str],
        llm_call,
        model_name: str,
        system_prompt: Optional[str] = None,
    ) -> Dict[str, Any]:
        fixed: List[str] = []
        still_failed: Dict[str, str] = {}
        for rel, err in failed_map.items():
            try:
                target = safe_join_project(project_dir, rel)
                if not os.path.exists(target):
                    still_failed[rel] = "File missing during fix attempt."
                    continue
                with open(target, "r", encoding="utf-8", errors="ignore") as f:
                    current = f.read()
                prompt = (
                    "Fix this file content to resolve the reported validation error.\n"
                    "Return ONLY corrected file content.\n\n"
                    f"Project task:\n{task}\n\n"
                    f"File: {rel}\n"
                    f"Validation error: {err}\n\n"
                    f"Current content:\n{current}\n"
                )
                updated = await llm_call(
                    model_name=model_name,
                    messages=[{"role": "user", "content": prompt}],
                    system_prompt=system_prompt,
                )
                with open(target, "w", encoding="utf-8", newline="") as f:
                    f.write(str(updated or ""))
                result = self.validator.validate_file(str(target))
                if result.get("ok"):
                    fixed.append(rel)
                else:
                    still_failed[rel] = str(result.get("message", "Validation failed"))
            except Exception as exc:
                self.logger.exception("Failed to auto-fix %s", rel)
                still_failed[rel] = str(exc)
        return {"fixed": fixed, "failed": still_failed, "ok": not still_failed}
