from __future__ import annotations

import os
from typing import Dict, List

from src.app_logging import get_logger
from src.path_safety import safe_join_project


class ScaffoldGenerator:
    def __init__(self):
        self.logger = get_logger("ai_agnt.scaffold_generator")

    def create(self, project_dir: str, files: List[str]) -> Dict[str, List[str]]:
        created_files: List[str] = []
        failed_files: List[str] = []
        for rel in files:
            try:
                target = safe_join_project(project_dir, rel)
                os.makedirs(os.path.dirname(str(target)), exist_ok=True)
                if not os.path.exists(target):
                    with open(target, "w", encoding="utf-8", newline="") as f:
                        f.write("")
                    created_files.append(rel.replace("\\", "/"))
            except Exception:
                self.logger.exception("Failed to scaffold file: %s", rel)
                failed_files.append(rel)
        return {"created": created_files, "failed": failed_files}
