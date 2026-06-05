from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Optional

from src.app_logging import get_logger
from src.language_engine.structure_analyzer import StructureAnalyzer


IGNORED_DIRS = {
    ".git",
    ".venv",
    "__pycache__",
    "node_modules",
    ".idea",
    ".vscode",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    "logs",
    "chats",
    "11",
    "experiments",
    "build",
    "dist",
    ".agnt_backups",
}

IGNORED_SUFFIXES = (".bak", ".tmp", ".patch", ".diff", ".log")


class ProjectSymbolIndex:
    """
    Maintains project_index.json with file-level symbols and dependency hints.
    """

    def __init__(
        self,
        project_dir: str,
        *,
        analyzer: Optional[StructureAnalyzer] = None,
        index_file_name: str = "project_index.json",
        max_file_bytes: int = 300_000,
    ):
        self.logger = get_logger("ai_agnt.symbol_index")
        self.project_dir = str(Path(project_dir).resolve())
        self.analyzer = analyzer or StructureAnalyzer()
        self.index_path = str(Path(self.project_dir) / index_file_name)
        self.max_file_bytes = int(max_file_bytes)
        self.data: Dict[str, object] = {
            "project_dir": self.project_dir,
            "generated_at": "",
            "files": {},
        }
        self._load_existing()

    def rebuild(self, files: Optional[Iterable[str]] = None) -> Dict[str, object]:
        rel_files = list(files) if files is not None else self._scan_candidate_files()
        file_map: Dict[str, object] = {}
        for rel in rel_files:
            rel_norm = self._norm(rel)
            if self._is_ignored_file(rel_norm):
                continue
            full = os.path.join(self.project_dir, rel_norm)
            if not os.path.isfile(full):
                continue
            try:
                if os.path.getsize(full) > self.max_file_bytes:
                    continue
                with open(full, "r", encoding="utf-8", errors="ignore") as f:
                    content = f.read(self.max_file_bytes + 1)
                if len(content.encode("utf-8", errors="ignore")) > self.max_file_bytes:
                    content = content[: self.max_file_bytes]
                structure = self.analyzer.analyze(rel_norm, content)
                file_map[rel_norm] = {
                    "language": structure.get("language"),
                    "parser_backend": structure.get("parser_backend"),
                    "sha256": structure.get("sha256"),
                    "functions": [item.get("name") for item in structure.get("functions", []) if item.get("name")],
                    "classes": [item.get("name") for item in structure.get("classes", []) if item.get("name")],
                    "imports": [item.get("name") for item in structure.get("imports", []) if item.get("name")],
                    "dependencies": structure.get("dependencies", []),
                    "mtime": os.path.getmtime(full),
                }
            except Exception:
                self.logger.exception("Failed indexing symbols for %s", rel_norm)
                continue

        self.data = {
            "project_dir": self.project_dir,
            "generated_at": datetime.utcnow().isoformat() + "Z",
            "files": file_map,
        }
        self._save()
        return self.data

    def update_file(self, rel_path: str) -> None:
        rel = self._norm(rel_path)
        files = dict((self.data.get("files") or {}))
        if self._is_ignored_file(rel):
            files.pop(rel, None)
            self.data["files"] = files
            self.data["generated_at"] = datetime.utcnow().isoformat() + "Z"
            self._save()
            return

        full = os.path.join(self.project_dir, rel)
        if not os.path.exists(full):
            files.pop(rel, None)
            self.data["files"] = files
            self.data["generated_at"] = datetime.utcnow().isoformat() + "Z"
            self._save()
            return

        try:
            with open(full, "r", encoding="utf-8", errors="ignore") as f:
                content = f.read(self.max_file_bytes + 1)
            if len(content.encode("utf-8", errors="ignore")) > self.max_file_bytes:
                content = content[: self.max_file_bytes]
            structure = self.analyzer.analyze(rel, content)
            files[rel] = {
                "language": structure.get("language"),
                "parser_backend": structure.get("parser_backend"),
                "sha256": structure.get("sha256"),
                "functions": [item.get("name") for item in structure.get("functions", []) if item.get("name")],
                "classes": [item.get("name") for item in structure.get("classes", []) if item.get("name")],
                "imports": [item.get("name") for item in structure.get("imports", []) if item.get("name")],
                "dependencies": structure.get("dependencies", []),
                "mtime": os.path.getmtime(full),
            }
            self.data["files"] = files
            self.data["generated_at"] = datetime.utcnow().isoformat() + "Z"
            self._save()
        except Exception:
            self.logger.exception("Failed to update symbols for %s", rel)

    def remove_file(self, rel_path: str) -> None:
        rel = self._norm(rel_path)
        files = dict((self.data.get("files") or {}))
        if rel in files:
            files.pop(rel, None)
            self.data["files"] = files
            self.data["generated_at"] = datetime.utcnow().isoformat() + "Z"
            self._save()

    def get_file_symbols(self, rel_path: str) -> Dict[str, object]:
        rel = self._norm(rel_path)
        files = self.data.get("files") or {}
        if isinstance(files, dict):
            return dict(files.get(rel) or {})
        return {}

    def _scan_candidate_files(self) -> List[str]:
        collected: List[str] = []
        for root, dirs, files in os.walk(self.project_dir):
            dirs[:] = [d for d in dirs if d not in IGNORED_DIRS]
            for name in files:
                rel = self._norm(os.path.relpath(os.path.join(root, name), self.project_dir))
                if self._is_ignored_file(rel):
                    continue
                collected.append(rel)
        collected.sort()
        return collected

    def _is_ignored_file(self, rel_path: str) -> bool:
        base = os.path.basename(rel_path).lower()
        if base == "project_index.json":
            return True
        if base.endswith(IGNORED_SUFFIXES):
            return True
        parts = [p for p in rel_path.replace("\\", "/").split("/") if p]
        return any(part in IGNORED_DIRS for part in parts)

    def _load_existing(self) -> None:
        try:
            if not os.path.exists(self.index_path):
                return
            with open(self.index_path, "r", encoding="utf-8", errors="ignore") as f:
                parsed = json.load(f)
            if isinstance(parsed, dict):
                self.data = parsed
        except Exception:
            self.logger.exception("Failed to load existing project symbol index")

    def _save(self) -> None:
        try:
            temp = self.index_path + ".tmp"
            with open(temp, "w", encoding="utf-8", newline="") as f:
                json.dump(self.data, f, ensure_ascii=False, indent=2)
            os.replace(temp, self.index_path)
        except Exception:
            self.logger.exception("Failed to save project symbol index")

    @staticmethod
    def _norm(path: str) -> str:
        return os.path.normpath(str(path or "")).replace("\\", "/")
