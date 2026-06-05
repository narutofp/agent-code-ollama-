from __future__ import annotations

import os
import re
from typing import Dict, List, Tuple

from src.agent.repo_map import RepoMap, SUPPORTED_EXTS


class ContextSelector:
    """Select a small, relevant subset of files/content as context for the agent."""

    def __init__(self, repo: RepoMap):
        self.repo = repo

    def _extract_keywords(self, goal: str) -> List[str]:
        if not goal:
            return []
        words = re.findall(r"[A-Za-z_]\w{2,}", goal)
        return [w.lower() for w in words][:40]

    def select(
        self,
        goal: str,
        max_files: int = 8,
        max_bytes_per_file: int = 4_000,
    ) -> List[Dict]:
        """
        Return a list of {path, snippet} dicts for the top-K relevant files.
        """
        keywords = self._extract_keywords(goal)
        if not keywords or not self.repo.files:
            return []

        scores: List[Tuple[float, str]] = []
        for rel, info in self.repo.files.items():
            score = 0.0
            lower_name = os.path.basename(rel).lower()
            for kw in keywords:
                if kw in lower_name:
                    score += 3.0
                if kw in info.keywords:
                    score += 1.5
            if score > 0:
                scores.append((score, rel))

        scores.sort(reverse=True)
        chosen = [rel for _, rel in scores[:max_files]]

        results: List[Dict] = []
        for rel in chosen:
            full = os.path.join(self.repo.project_dir, rel)
            try:
                if not os.path.exists(full):
                    continue
                _, ext = os.path.splitext(full)
                if ext.lower() not in SUPPORTED_EXTS:
                    continue
                with open(full, "r", encoding="utf-8", errors="ignore") as f:
                    data = f.read(max_bytes_per_file + 1)
                truncated = len(data) > max_bytes_per_file
                if truncated:
                    data = data[:max_bytes_per_file]
                snippet = data
                results.append(
                    {
                        "path": rel,
                        "snippet": snippet,
                        "truncated": truncated,
                    }
                )
            except Exception:
                continue

        return results




