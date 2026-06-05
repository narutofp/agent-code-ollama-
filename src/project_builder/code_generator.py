from __future__ import annotations

import os
from typing import Any, Dict, List, Optional

from src.app_logging import get_logger
from src.path_safety import safe_join_project


class CodeGenerator:
    def __init__(self):
        self.logger = get_logger("ai_agnt.code_generator")

    async def generate_files(
        self,
        *,
        project_dir: str,
        task: str,
        project_plan: Dict[str, Any],
        files: List[str],
        llm_call,
        model_name: str,
        system_prompt: Optional[str] = None,
        progress_callback=None,
    ) -> Dict[str, Any]:
        written: Dict[str, str] = {}
        failed: Dict[str, str] = {}
        plan_files = "\n".join([f"- {p}" for p in files])

        for rel in files:
            try:
                if progress_callback:
                    progress_callback(
                        {
                            "event": "agent_step",
                            "action": "GENERATE",
                            "message": f"Generating file content for {rel}",
                            "path": rel,
                            "status": "running",
                        }
                    )

                prompt = (
                    "Generate ONLY the final file content for this file.\n"
                    "Do not add markdown fences. Do not add explanations.\n\n"
                    f"Project task:\n{task}\n\n"
                    f"Planned project files:\n{plan_files}\n\n"
                    f"Current file: {rel}\n"
                )
                content = await llm_call(
                    model_name=model_name,
                    messages=[{"role": "user", "content": prompt}],
                    system_prompt=system_prompt,
                )
                target = safe_join_project(project_dir, rel)
                os.makedirs(os.path.dirname(str(target)), exist_ok=True)
                with open(target, "w", encoding="utf-8", newline="") as f:
                    f.write(str(content or ""))
                written[rel] = str(target)
            except Exception as exc:
                self.logger.exception("Failed to generate file %s", rel)
                failed[rel] = str(exc)
        return {"written": written, "failed": failed}
