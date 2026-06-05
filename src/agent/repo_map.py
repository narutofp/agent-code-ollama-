from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from typing import Dict, List, Set


SUPPORTED_EXTS = {".py", ".js", ".ts", ".tsx", ".jsx", ".html", ".css", ".json", ".md", ".txt"}


@dataclass
class FileInfo:
    path: str
    classes: List[str] = field(default_factory=list)
    functions: List[str] = field(default_factory=list)
    imports: List[str] = field(default_factory=list)
    keywords: Set[str] = field(default_factory=set)


class RepoMap:
    """Index basic structural info about a project for smarter context selection."""

    def __init__(self, project_dir: str):
        self.project_dir = os.path.normpath(project_dir)
        self.files: Dict[str, FileInfo] = {}

    def _should_index(self, filename: str) -> bool:
        _, ext = os.path.splitext(filename)
        return ext.lower() in SUPPORTED_EXTS

    def build(self) -> None:
        self.files.clear()
        for root, dirs, fnames in os.walk(self.project_dir):
            dirs[:] = [d for d in dirs if d not in {".git", "__pycache__", ".venv", "node_modules"}]
            for fname in fnames:
                if not self._should_index(fname):
                    continue
                full = os.path.join(root, fname)
                rel = os.path.relpath(full, self.project_dir).replace("\\", "/")
                try:
                    self.files[rel] = self._analyze_file(full, rel)
                except Exception:
                    # Best-effort only; ignore broken files.
                    continue

    def update_file(self, rel_path: str) -> None:
        """Re-index a single file after edits."""
        rel_norm = rel_path.replace("\\", "/")
        full = os.path.join(self.project_dir, rel_norm)
        if not os.path.exists(full):
            self.files.pop(rel_norm, None)
            return
        if not self._should_index(os.path.basename(full)):
            self.files.pop(rel_norm, None)
            return
        try:
            self.files[rel_norm] = self._analyze_file(full, rel_norm)
        except Exception:
            # leave old entry if analysis fails
            pass

    def remove_file(self, rel_path: str) -> None:
        rel_norm = rel_path.replace("\\", "/")
        self.files.pop(rel_norm, None)

    def summary(self) -> List[str]:
        """Return a lightweight summary list of paths (for AgentState.repo_summary)."""
        return sorted(self.files.keys())

    def _analyze_file(self, full_path: str, rel: str) -> FileInfo:
        finfo = FileInfo(path=rel)
        try:
            with open(full_path, "r", encoding="utf-8", errors="ignore") as f:
                text = f.read()
        except Exception:
            return finfo

        # Simple regexes for Python/JS-like files
        class_pattern = re.compile(r"\bclass\s+([A-Za-z_]\w*)")
        func_pattern = re.compile(r"\b(def|function)\s+([A-Za-z_]\w*)")
        import_pattern = re.compile(r"\b(import|from)\s+([A-Za-z0-9_\.]+)")

        finfo.classes = class_pattern.findall(text)
        finfo.classes = [c if isinstance(c, str) else c[-1] for c in finfo.classes]

        finfo.functions = [m[1] for m in func_pattern.findall(text)]
        finfo.imports = [m[1] for m in import_pattern.findall(text)]

        # Keywords: words from file name + simple tokenization of content
        base_name = os.path.basename(rel)
        stem, _ = os.path.splitext(base_name)
        name_parts = re.split(r"[^A-Za-z0-9_]+", stem)

        words = re.findall(r"[A-Za-z_]\w{2,}", text)
        finfo.keywords.update(w.lower() for w in name_parts if w)
        finfo.keywords.update(w.lower() for w in words)

        return finfo




