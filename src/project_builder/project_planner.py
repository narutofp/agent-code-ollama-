from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional

from src.app_logging import get_logger


class ProjectPlanner:
    def __init__(self):
        self.logger = get_logger("ai_agnt.project_planner")

    async def plan_project(
        self,
        *,
        task: str,
        project_type: str,
        llm_call,
        model_name: str,
        system_prompt: Optional[str] = None,
    ) -> Dict[str, Any]:
        prompt = (
            "Return a strict JSON object only.\n"
            "Schema:\n"
            "{\n"
            '  "project_name": "string",\n'
            '  "description": "string",\n'
            '  "files": ["relative/path.ext", ...]\n'
            "}\n\n"
            f"Project type: {project_type}\n"
            f"User task:\n{task}\n"
        )
        try:
            raw = await llm_call(
                model_name=model_name,
                messages=[{"role": "user", "content": prompt}],
                system_prompt=system_prompt,
            )
            parsed = self._extract_json(raw)
            if parsed and isinstance(parsed.get("files"), list) and parsed.get("files"):
                parsed["files"] = self._sanitize_files(parsed.get("files", []))
                parsed["files"] = self._ensure_minimum_files(project_type, parsed["files"])
                if not parsed["files"]:
                    parsed["files"] = self._default_files_for_type(project_type)
                return parsed
        except Exception:
            self.logger.exception("Project planning via model failed; using fallback plan.")

        return {
            "project_name": "generated_project",
            "description": f"Auto-generated {project_type} project",
            "files": self._default_files_for_type(project_type),
        }

    def _extract_json(self, text: str) -> Dict[str, Any]:
        value = str(text or "").strip()
        if not value:
            return {}
        try:
            parsed = json.loads(value)
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            pass
        m = re.search(r"\{[\s\S]*\}", value)
        if not m:
            return {}
        try:
            parsed = json.loads(m.group(0))
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            return {}
        return {}

    def _sanitize_files(self, files: List[Any]) -> List[str]:
        clean: List[str] = []
        for item in files:
            raw = str(item or "").strip().replace("\\", "/")
            if not raw or raw.startswith("/") or ".." in raw:
                continue
            if raw.startswith("./"):
                raw = raw[2:]
            if raw and raw not in clean:
                clean.append(raw)
        return clean

    def _default_files_for_type(self, project_type: str) -> List[str]:
        pt = str(project_type or "auto").lower()
        if pt in {"react", "react_app"}:
            return ["package.json", "index.html", "src/App.jsx", "src/main.jsx", "README.md"]
        if pt in {"next", "nextjs", "nextjs_app"}:
            return ["package.json", "app/page.tsx", "next.config.js", "README.md"]
        if pt in {"python", "python_app", "auto"}:
            return ["main.py", "README.md", "requirements.txt"]
        if pt in {"web", "web_app"}:
            return ["index.html", "style.css", "script.js", "README.md"]
        if pt in {"database"}:
            return ["main.py", "database.py", "schema.sql", "README.md", "requirements.txt"]
        return ["main.py", "README.md"]

    def _ensure_minimum_files(self, project_type: str, files: List[str]) -> List[str]:
        out = list(files or [])
        pt = str(project_type or "auto").lower()
        if pt in {"react", "react_app"}:
            minimum = ["package.json", "src/App.jsx"]
        elif pt in {"next", "nextjs", "nextjs_app"}:
            minimum = ["package.json", "app/page.tsx", "next.config.js"]
        elif pt in {"web", "web_app"}:
            minimum = ["index.html", "style.css", "script.js"]
        elif pt in {"python", "python_app", "auto"}:
            minimum = ["main.py"]
        else:
            minimum = []
        for rel in minimum:
            if rel not in out:
                out.append(rel)
        return self._sanitize_files(out)
