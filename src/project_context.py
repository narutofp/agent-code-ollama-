from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Tuple

from PyQt5.QtCore import QObject, QTimer, pyqtSignal

IGNORED_DIRS = {
    ".git",
    "__pycache__",
    ".venv",
    "node_modules",
    ".idea",
    ".vscode",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    "11",
    "experiments",
    "build",
    "dist",
    "logs",
    ".agnt_backups",
}
SUPPORTED_CONTEXT_EXTS = {
    ".py",
    ".js",
    ".ts",
    ".tsx",
    ".jsx",
    ".html",
    ".css",
    ".scss",
    ".json",
    ".md",
    ".txt",
    ".cpp",
    ".cc",
    ".cxx",
    ".h",
    ".hpp",
    ".java",
    ".go",
    ".rs",
    ".cs",
    ".php",
    ".rb",
    ".yml",
    ".yaml",
    ".toml",
    ".xml",
    ".sql",
    ".sh",
}


def _norm(path: str) -> str:
    return os.path.normpath(path)


@dataclass
class ProjectScanDiff:
    scanned_files: int = 0
    new_files: List[str] = field(default_factory=list)
    changed_files: List[str] = field(default_factory=list)
    removed_files: List[str] = field(default_factory=list)

    @property
    def has_changes(self) -> bool:
        return bool(self.new_files or self.changed_files or self.removed_files)


class ProjectContextIndexer:
    """
    Indexes project files and tracks timestamp deltas to avoid duplicate processing.

    project_index format:
        {
            absolute_file_path: last_modified_timestamp
        }
    """

    def __init__(
        self,
        project_dir: str,
        *,
        max_file_bytes: int = 200 * 1024,
        supported_exts: Optional[Iterable[str]] = None,
    ):
        self.project_dir = _norm(project_dir)
        self.max_file_bytes = max_file_bytes
        self.supported_exts = {e.lower() for e in (supported_exts or SUPPORTED_CONTEXT_EXTS)}
        self.project_index: Dict[str, float] = {}

    def reset(self):
        self.project_index.clear()

    def relative_path(self, abs_path: str) -> str:
        rel = os.path.relpath(_norm(abs_path), self.project_dir)
        return rel.replace("\\", "/")

    def _iter_candidate_files(self) -> List[str]:
        files: List[str] = []
        for root, dirs, filenames in os.walk(self.project_dir):
            dirs[:] = [d for d in dirs if d not in IGNORED_DIRS]
            for name in filenames:
                if name in {".env", ".env.local", ".env.production", ".env.development"}:
                    continue
                low = name.lower()
                if low == "project_index.json":
                    continue
                if low.endswith((".bak", ".tmp", ".patch", ".diff", ".log")):
                    continue
                full = _norm(os.path.join(root, name))
                ext = os.path.splitext(full)[1].lower()
                if ext and ext not in self.supported_exts:
                    continue
                try:
                    if os.path.getsize(full) > self.max_file_bytes:
                        continue
                except Exception:
                    continue
                files.append(full)
        files.sort()
        return files

    def scan(self, *, force_reindex: bool = False) -> ProjectScanDiff:
        current_index: Dict[str, float] = {}
        diff = ProjectScanDiff()

        candidate_files = self._iter_candidate_files()
        diff.scanned_files = len(candidate_files)

        previous_index = {} if force_reindex else dict(self.project_index)

        for full in candidate_files:
            try:
                mtime = os.path.getmtime(full)
            except Exception:
                continue

            current_index[full] = mtime
            previous = previous_index.get(full)
            if previous is None:
                diff.new_files.append(full)
            elif previous != mtime:
                diff.changed_files.append(full)

        removed = set(previous_index.keys()) - set(current_index.keys())
        if removed:
            diff.removed_files.extend(sorted(removed))

        self.project_index = current_index
        return diff

    def read_files(self, abs_paths: Iterable[str]) -> Tuple[Dict[str, str], List[str]]:
        """
        Returns:
            loaded: map of relative path -> file content
            skipped: list of relative paths that could not be loaded
        """
        loaded: Dict[str, str] = {}
        skipped: List[str] = []

        for full in abs_paths:
            full_norm = _norm(full)
            rel = self.relative_path(full_norm)
            try:
                with open(full_norm, "r", encoding="utf-8", errors="ignore") as file_obj:
                    data = file_obj.read(self.max_file_bytes + 1)
                if len(data.encode("utf-8", errors="ignore")) > self.max_file_bytes:
                    data = data[: self.max_file_bytes]
                loaded[rel] = data
            except Exception:
                skipped.append(rel)

        return loaded, skipped


class ProjectFileWatcher(QObject):
    """
    Poll-based file watcher that emits only when project files change.
    """

    changes_detected = pyqtSignal(object)

    def __init__(
        self,
        indexer: ProjectContextIndexer,
        *,
        interval_ms: int = 2000,
        parent=None,
    ):
        super().__init__(parent)
        self.indexer = indexer
        self.timer = QTimer(self)
        self.timer.setInterval(interval_ms)
        self.timer.timeout.connect(self._poll)

    def start(self):
        if not self.timer.isActive():
            self.timer.start()

    def stop(self):
        if self.timer.isActive():
            self.timer.stop()

    def scan_now(self, *, force_reindex: bool = False):
        diff = self.indexer.scan(force_reindex=force_reindex)
        self.changes_detected.emit(diff)

    def _poll(self):
        diff = self.indexer.scan(force_reindex=False)
        if diff.has_changes:
            self.changes_detected.emit(diff)
