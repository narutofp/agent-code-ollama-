from __future__ import annotations

import re

from src.path_safety import safe_join_project


FILE_BLOCK_PATTERN = r"===file:\s*(.*?)\s*===\n(.*?)\n===endfile==="


def apply_file_blocks_to_project(project_dir: str, source_text: str):
    matches = re.findall(FILE_BLOCK_PATTERN, source_text or "", flags=re.S)
    written = []
    blocked = []
    failed = []

    for rel_path, content in matches:
        rel_path = rel_path.strip().replace("\\", "/")
        try:
            target = safe_join_project(project_dir, rel_path)
            target.parent.mkdir(parents=True, exist_ok=True)
            with open(target, "w", encoding="utf-8") as file_obj:
                file_obj.write(content)
            written.append(str(target))
        except ValueError:
            blocked.append(rel_path)
        except Exception as exc:
            failed.append((rel_path, str(exc)))

    return written, blocked, failed

