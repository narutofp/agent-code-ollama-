from __future__ import annotations

from pathlib import Path


BLOCKED_DIRS = {
    ".git",
    ".venv",
    "__pycache__",
    "node_modules",
    ".agnt_backups",
    ".idea",
    ".vscode",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    "logs",
}

BLOCKED_FILES = {
    ".env",
    ".env.local",
    ".env.production",
    ".env.development",
    "error.log",
    "project_index.json",
}

BLOCKED_SUFFIXES = (".bak", ".tmp", ".patch", ".diff", ".log")


def is_relative_to(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
        return True
    except ValueError:
        return False


def is_safe_project_path(project_dir: str, target_path: str, *, allow_blocked: bool = False) -> bool:
    root = Path(project_dir).resolve()
    target = Path(target_path).resolve()
    if not is_relative_to(target, root):
        return False

    if allow_blocked:
        return True

    rel_parts = target.relative_to(root).parts
    if any(part in BLOCKED_DIRS for part in rel_parts):
        return False
    if target.name.lower() in BLOCKED_FILES:
        return False
    if target.name.lower().endswith(BLOCKED_SUFFIXES):
        return False
    return True


def safe_join_project(project_dir: str, relative_path: str, *, allow_blocked: bool = False) -> Path:
    root = Path(project_dir).resolve()
    target = (root / relative_path).resolve()
    if not is_safe_project_path(str(root), str(target), allow_blocked=allow_blocked):
        raise ValueError(f"Unsafe path: {relative_path}")
    return target
