from __future__ import annotations

import ast
import json
import os
import re
import shutil
import subprocess
from typing import Dict, Optional

from src.app_logging import get_logger


class SyntaxValidationEngine:
    def __init__(self):
        self.logger = get_logger("ai_agnt.syntax_validator")

    def validate_file(self, path: str) -> Dict[str, object]:
        try:
            if not os.path.exists(path):
                return {"ok": False, "message": f"File not found: {path}", "path": path}
            with open(path, "r", encoding="utf-8", errors="ignore") as f:
                text = f.read()
            return self.validate_text_for_path(path, text)
        except Exception as exc:
            self.logger.exception("validate_file failed for %s", path)
            return {"ok": False, "message": f"Validation failed: {exc}", "path": path}

    def validate_text_for_path(self, path: str, text: str) -> Dict[str, object]:
        ext = os.path.splitext(str(path or ""))[1].lower()
        content = str(text or "")

        if not content.strip():
            return {"ok": False, "message": f"{ext or 'file'} content is empty.", "path": path}

        try:
            if ext == ".py":
                ast.parse(content)
                return {"ok": True, "message": "Python syntax valid.", "path": path}

            if ext == ".json":
                json.loads(content)
                return {"ok": True, "message": "JSON syntax valid.", "path": path}

            if ext in {".html", ".htm"}:
                low = content.lower()
                has_structure = ("<html" in low) or ("<!doctype html" in low) or ("<body" in low)
                if not has_structure:
                    return {"ok": False, "message": "HTML structure missing html/body markers.", "path": path}
                if re.search(r"\bdisplay\s*:\s*none\b", low) and re.search(r"id\s*=\s*[\"']main[\"']", low):
                    return {"ok": False, "message": "Main content appears hidden (display:none).", "path": path}
                return {"ok": True, "message": "HTML basic validation passed.", "path": path}

            if ext in {".js", ".mjs", ".cjs"}:
                node = shutil.which("node")
                if node and os.path.exists(path):
                    proc = subprocess.run([node, "--check", path], capture_output=True, text=True, timeout=60)
                    if proc.returncode != 0:
                        return {
                            "ok": False,
                            "message": "JavaScript syntax invalid.",
                            "path": path,
                            "stderr": (proc.stderr or "")[-2000:],
                        }
                return {"ok": True, "message": "JavaScript syntax valid (or node unavailable).", "path": path}

            if ext == ".css":
                if "{" not in content or "}" not in content:
                    return {"ok": False, "message": "CSS appears malformed (missing braces).", "path": path}
                return {"ok": True, "message": "CSS basic validation passed.", "path": path}

            return {"ok": True, "message": "No specialized validator for this file type.", "path": path}
        except Exception as exc:
            return {"ok": False, "message": f"Validation failed: {exc}", "path": path}
