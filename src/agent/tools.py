from __future__ import annotations

import hashlib
import difflib
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from src.app_logging import get_logger
from src.agent.structured_editor import validate_layout_visibility
from src.edit_engine import StructuredEditingEngine
from src.language_engine import ProjectSymbolIndex, StructureAnalyzer
from src.validators import SyntaxValidationEngine


class ToolError(Exception):
    pass


class UnsafePathError(ToolError):
    pass


class PatchApplyError(ToolError):
    pass


class UnsafeCommandError(ToolError):
    pass


BLOCKED_SHELL_EXECUTABLES = {
    "cmd",
    "cmd.exe",
    "powershell",
    "powershell.exe",
    "pwsh",
    "pwsh.exe",
    "bash",
    "bash.exe",
    "sh",
    "sh.exe",
}

BLOCKED_COMMAND_TOKENS = ("&&", "||", "|", ">", ">>", "<", "<<", ";")


def _norm(p: str) -> str:
    return os.path.normpath(p).replace("\\", "/")


def _is_relative_to(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
        return True
    except ValueError:
        return False


def _is_path_allowed(rel_path: str) -> bool:
    blocked_parts = {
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
        "chats",
    }
    blocked_names = {
        ".env",
        ".env.local",
        ".env.production",
        ".env.development",
        "error.log",
        "project_index.json",
    }
    blocked_suffixes = (".bak", ".tmp", ".patch", ".diff", ".log")

    p = Path(rel_path)
    parts = [part.strip() for part in p.parts if part.strip()]
    if any(part in blocked_parts for part in parts):
        return False
    if p.name.lower() in blocked_names:
        return False
    if p.name.lower().endswith(blocked_suffixes):
        return False
    return True


def validate_simple_command(cmd: List[str]) -> None:
    """Reject shell-style commands; AGNT tools run argv lists with cwd/workdir only."""
    if not isinstance(cmd, list) or not cmd:
        raise UnsafeCommandError("command must be a non-empty argv list")

    executable = os.path.basename(str(cmd[0] or "")).lower()
    if executable in BLOCKED_SHELL_EXECUTABLES:
        raise UnsafeCommandError(
            "shell executables are blocked; use dedicated tools and workdir instead of shell chaining"
        )

    for raw_arg in cmd:
        arg = str(raw_arg or "")
        stripped = arg.strip().lower()
        if stripped in {"cd", "chdir"}:
            raise UnsafeCommandError("cd/chdir is blocked; use subprocess cwd/workdir instead")
        for token in BLOCKED_COMMAND_TOKENS:
            if token in arg:
                raise UnsafeCommandError(
                    f"compound command token '{token}' is blocked; run simple commands separately"
                )


def _safe_join(project_dir: str, rel_path: str) -> str:
    if rel_path is None:
        raise UnsafePathError("path is required")

    rel_path = str(rel_path).strip()
    if not rel_path:
        raise UnsafePathError("path is empty")

    rel = Path(rel_path)
    if rel.is_absolute():
        raise UnsafePathError(f"absolute paths are not allowed: {rel_path}")

    project_root = Path(project_dir).resolve()
    target = (project_root / rel).resolve()
    if not _is_relative_to(target, project_root):
        raise UnsafePathError(f"unsafe path traversal: {rel_path}")
    if not _is_path_allowed(_norm(rel_path)):
        raise UnsafePathError(f"path is blocked by policy: {rel_path}")

    return str(target)


def _is_text_file(path: str) -> bool:
    binary_exts = {
        ".png",
        ".jpg",
        ".jpeg",
        ".gif",
        ".webp",
        ".pdf",
        ".zip",
        ".exe",
        ".dll",
        ".so",
        ".pyd",
        ".pyc",
        ".db",
        ".bin",
        ".ico",
        ".jar",
        ".class",
    }
    ext = os.path.splitext(path)[1].lower()
    return ext not in binary_exts


def _line_equiv(a: str, b: str) -> bool:
    """Compare two lines tolerating CRLF/LF and trailing whitespace."""
    return (a or "").replace("\r\n", "\n").rstrip() == (b or "").replace("\r\n", "\n").rstrip()


def _find_hunk_offset(orig_lines: List[str], hunk_old_lines: List[str], anchor_idx: int, window: int = 50) -> int:
    """Find a fuzzy-matching position for a hunk's old lines near anchor_idx.

    Returns the actual start index in orig_lines, or -1 if no match within window.
    """
    if not hunk_old_lines:
        return max(anchor_idx, 0)

    n_orig = len(orig_lines)
    n_hunk = len(hunk_old_lines)
    if n_hunk > n_orig:
        return -1

    candidates = []
    for delta in range(0, window + 1):
        for sign in (1, -1) if delta else (1,):
            idx = anchor_idx + sign * delta
            if 0 <= idx <= n_orig - n_hunk:
                candidates.append(idx)

    for idx in candidates:
        if all(_line_equiv(orig_lines[idx + j], hunk_old_lines[j]) for j in range(n_hunk)):
            return idx
    return -1


def _apply_unified_diff(original: str, diff_text: str) -> str:
    if diff_text is None:
        raise PatchApplyError("diff is required")
    if not str(diff_text).strip():
        raise PatchApplyError("diff is empty")
    if "@@" not in diff_text:
        raise PatchApplyError("diff must include at least one hunk header")

    orig_lines = original.splitlines(keepends=True)
    diff_lines = diff_text.splitlines(keepends=True)
    hunk_re = re.compile(r"^@@\s*-(\d+)(?:,(\d+))?\s+\+(\d+)(?:,(\d+))?\s*@@")

    out: List[str] = []
    orig_idx = 0
    i = 0

    while i < len(diff_lines) and (diff_lines[i].startswith("---") or diff_lines[i].startswith("+++")):
        i += 1

    while i < len(diff_lines):
        line = diff_lines[i]
        if not line.startswith("@@"):
            i += 1
            continue

        m = hunk_re.match(line.rstrip("\n"))
        if not m:
            raise PatchApplyError(f"invalid hunk header: {line!r}")

        # Collect this hunk's body so we can fuzzy-locate it before applying.
        body_start = i + 1
        j = body_start
        while j < len(diff_lines) and not diff_lines[j].startswith("@@"):
            j += 1

        old_block: List[str] = []
        for h in diff_lines[body_start:j]:
            if not h or h.startswith("\\"):
                continue
            p = h[:1]
            payload = h[1:]
            if p == " " or p == "-":
                old_block.append(payload)

        old_start = int(m.group(1))
        anchor = max(old_start - 1, 0)
        target_idx = _find_hunk_offset(orig_lines, old_block, anchor, window=200)
        if target_idx < 0:
            preview = "".join(old_block[:3])[:200]
            raise PatchApplyError(
                f"hunk anchor not found near line {old_start} (looking for: {preview!r})"
            )
        if target_idx < orig_idx:
            raise PatchApplyError("hunk applies before current position (overlapping hunks)")
        out.extend(orig_lines[orig_idx:target_idx])
        orig_idx = target_idx

        i = body_start
        while i < j:
            h = diff_lines[i]
            if h.startswith("\\") or not h:
                i += 1
                continue

            prefix = h[:1]
            payload = h[1:]
            if prefix == " ":
                if orig_idx >= len(orig_lines):
                    raise PatchApplyError("context line exceeds original file length")
                if not _line_equiv(orig_lines[orig_idx], payload):
                    raise PatchApplyError(
                        f"context mismatch at line {orig_idx+1}: expected {orig_lines[orig_idx]!r} got {payload!r}"
                    )
                out.append(orig_lines[orig_idx])
                orig_idx += 1
            elif prefix == "-":
                if orig_idx >= len(orig_lines):
                    raise PatchApplyError("deletion exceeds original file length")
                if not _line_equiv(orig_lines[orig_idx], payload):
                    raise PatchApplyError(
                        f"delete mismatch at line {orig_idx+1}: expected {orig_lines[orig_idx]!r} got {payload!r}"
                    )
                orig_idx += 1
            elif prefix == "+":
                out.append(payload)
            else:
                break
            i += 1

    out.extend(orig_lines[orig_idx:])
    return "".join(out)


def _normalize_for_match(text: str) -> str:
    """Normalize text for whitespace-tolerant anchor matching."""
    s = (text or "").replace("\r\n", "\n").replace("\r", "\n")
    return "\n".join(line.strip() for line in s.split("\n"))


def _make_unified_diff(path: str, before: str, after: str, context: int = 3) -> str:
    before_lines = (before or "").splitlines(keepends=True)
    after_lines = (after or "").splitlines(keepends=True)
    return "".join(
        difflib.unified_diff(
            before_lines,
            after_lines,
            fromfile=f"a/{path}",
            tofile=f"b/{path}",
            n=context,
        )
    )


def _file_sha256(text: str) -> str:
    return hashlib.sha256((text or "").encode("utf-8", errors="ignore")).hexdigest()


def _atomic_write(full_path: str, content: str) -> None:
    """Write content atomically by writing a temp file in the same directory then replacing."""
    target_dir = os.path.dirname(full_path) or "."
    os.makedirs(target_dir, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=".__agnt_tmp_", dir=target_dir)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
            f.write(content or "")
        os.replace(tmp_path, full_path)
    except Exception:
        try:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
        except Exception:
            pass
        raise


def _make_backup(full_path: str) -> Optional[str]:
    """Create a single rolling .bak copy of the file. Returns the backup path or None."""
    if not os.path.exists(full_path):
        return None
    bak = full_path + ".bak"
    if os.path.exists(bak):
        return bak
    try:
        shutil.copy2(full_path, bak)
        return bak
    except Exception:
        return None


def _diff_line_counts(before: str, after: str) -> Tuple[int, int]:
    added = 0
    removed = 0
    for line in difflib.unified_diff(
        (before or "").splitlines(keepends=False),
        (after or "").splitlines(keepends=False),
        lineterm="",
    ):
        if line.startswith("+++ ") or line.startswith("--- ") or line.startswith("@@"):
            continue
        if line.startswith("+"):
            added += 1
        elif line.startswith("-"):
            removed += 1
    return added, removed


def _extract_goal_expected_texts(goal: str) -> List[str]:
    text = str(goal or "")
    out: List[str] = []
    seen = set()

    for m in re.finditer(r'"([^"\n]{2,120})"', text):
        value = m.group(1).strip()
        key = value.lower()
        if value and key not in seen:
            out.append(value)
            seen.add(key)

    for m in re.finditer(r"'([^'\n]{2,120})'", text):
        value = m.group(1).strip()
        key = value.lower()
        if value and key not in seen:
            out.append(value)
            seen.add(key)

    lower = text.lower()
    called_match = re.search(r"\bcalled\s+([a-z0-9][a-z0-9\-\s]{2,80})", lower)
    if called_match:
        phrase = " ".join(called_match.group(1).split()).strip()
        if phrase and phrase not in seen:
            out.append(phrase)
            seen.add(phrase)

    m = re.search(r"\badd\s+(?:a|an)?\s*([a-z0-9][a-z0-9\-\s]{2,80})\s+section\b", lower)
    if m:
        phrase = " ".join(m.group(1).split()).strip()
        generic = {"new", "visible", "clearly", "homepage", "home", "page", "section"}
        words = [w for w in phrase.split() if w]
        if phrase and not all(w in generic for w in words) and phrase not in seen:
            out.append(phrase)
            seen.add(phrase)

    if "workout course" in lower and "workout course" not in seen:
        out.append("Workout Course")
        seen.add("workout course")
    if "كورس" in text and "كورس" not in seen:
        out.append("كورس")
        seen.add("كورس")

    return out[:8]


def _resolve_asset_rel(entrypoint_rel: str, asset_ref: str) -> str:
    base = _norm(entrypoint_rel)
    asset = str(asset_ref or "").strip().replace("\\", "/")
    if not asset:
        return ""
    if asset.startswith(("http://", "https://", "//", "data:")):
        return ""
    if asset.startswith("/"):
        return _norm(asset.lstrip("/"))
    base_dir = os.path.dirname(base)
    return _norm(os.path.join(base_dir, asset))


def _nearest_open_tag_info(html: str, idx: int) -> Dict[str, Any]:
    start = html.rfind("<", 0, max(0, idx))
    end = html.find(">", start + 1) if start >= 0 else -1
    if start < 0 or end < 0:
        return {}
    tag = html[start:end + 1]
    classes: List[str] = []
    class_m = re.search(r'\bclass\s*=\s*["\']([^"\']+)["\']', tag, re.IGNORECASE)
    if class_m:
        classes = [c for c in class_m.group(1).split() if c.strip()]
    id_m = re.search(r'\bid\s*=\s*["\']([^"\']+)["\']', tag, re.IGNORECASE)
    style_m = re.search(r'\bstyle\s*=\s*["\']([^"\']+)["\']', tag, re.IGNORECASE)
    return {
        "tag": tag,
        "id": id_m.group(1).strip() if id_m else "",
        "classes": classes,
        "inline_style": (style_m.group(1) if style_m else "").lower(),
    }


def _is_hidden_tag(info: Dict[str, Any], css_text: str) -> bool:
    inline_style = str(info.get("inline_style") or "")
    if any(x in inline_style for x in ("display:none", "visibility:hidden", "opacity:0")):
        return True

    classes = [str(c).strip() for c in (info.get("classes") or []) if str(c).strip()]
    ident = str(info.get("id") or "").strip()
    low_css = str(css_text or "").lower()
    hidden_class_markers = {"hidden", "d-none", "invisible", "sr-only", "opacity-0"}
    if any(c.lower() in hidden_class_markers for c in classes):
        return True

    for cls in classes:
        cls_pat = re.compile(rf"\.{re.escape(cls)}\b[^\{{]*\{{[^}}]*\}}", re.IGNORECASE)
        for block in cls_pat.findall(low_css):
            if any(x in block for x in ("display:none", "visibility:hidden", "opacity:0")):
                return True

    if ident:
        id_pat = re.compile(rf"\#{re.escape(ident)}\b[^\{{]*\{{[^}}]*\}}", re.IGNORECASE)
        for block in id_pat.findall(low_css):
            if any(x in block for x in ("display:none", "visibility:hidden", "opacity:0")):
                return True
    return False


@dataclass
class ToolResult:
    ok: bool
    observation: str
    data: Optional[Dict] = None


class AgentTools:
    """Concrete tools that operate ONLY within a given `project_dir`."""

    def __init__(self, project_dir: str):
        if not project_dir:
            raise ToolError("project_dir is required")
        self.logger = get_logger("ai_agnt.agent_tools")
        self.project_dir = str(Path(project_dir).resolve())
        self.structure_analyzer = StructureAnalyzer()
        self.structured_engine = StructuredEditingEngine()
        self.syntax_validator = SyntaxValidationEngine()
        self.symbol_index = ProjectSymbolIndex(self.project_dir, analyzer=self.structure_analyzer)
        self._list_files_cache: Optional[List[str]] = None
        self._read_cache: Dict[str, Dict] = {}
        self._structure_cache: Dict[str, Dict] = {}

    def _invalidate_list_cache(self):
        self._list_files_cache = None

    def _invalidate_read_cache_for_path(self, path: str):
        if path is None:
            return
        norm = _norm(path)
        self._read_cache.pop(norm, None)
        self._structure_cache.pop(norm, None)

    def _update_symbol_index(self, rel_path: str):
        try:
            self.symbol_index.update_file(_norm(rel_path))
        except Exception:
            self.logger.exception("Symbol index update failed for %s", rel_path)

    def _remove_symbol_index(self, rel_path: str):
        try:
            self.symbol_index.remove_file(_norm(rel_path))
        except Exception:
            self.logger.exception("Symbol index remove failed for %s", rel_path)

    def _run_subprocess(self, cmd: List[str], *, cancel_checker=None, timeout_sec: int = 120):
        try:
            validate_simple_command(cmd)
        except UnsafeCommandError as exc:
            self.logger.warning("Blocked unsafe subprocess command cmd=%s reason=%s", cmd, exc)
            return False, "", f"Unsafe command blocked: {exc}"

        start = time.time()
        proc = subprocess.Popen(
            cmd,
            cwd=self.project_dir,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )

        while proc.poll() is None:
            if cancel_checker and cancel_checker():
                proc.terminate()
                try:
                    proc.wait(timeout=2)
                except Exception:
                    proc.kill()
                return False, "", "Cancelled"

            if time.time() - start > timeout_sec:
                proc.terminate()
                try:
                    proc.wait(timeout=2)
                except Exception:
                    proc.kill()
                return False, "", f"Timed out after {timeout_sec}s"

            time.sleep(0.2)

        out, err = proc.communicate(timeout=2)
        return proc.returncode == 0, out or "", err or ""

    def _find_block_range(self, content: str, block_type: str, name: str) -> Tuple[int, int]:
        lines = (content or "").splitlines(keepends=True)
        if not name:
            raise PatchApplyError("block name is required")
        if block_type not in {"function", "class"}:
            raise PatchApplyError("block_type must be 'function' or 'class'")

        if block_type == "function":
            pattern = re.compile(rf"^\s*def\s+{re.escape(name)}\s*\(")
        else:
            pattern = re.compile(rf"^\s*class\s+{re.escape(name)}\b")

        start = -1
        indent = 0
        for i, line in enumerate(lines):
            if pattern.search(line):
                start = i
                indent = len(line) - len(line.lstrip(" "))
                break
        if start < 0:
            raise PatchApplyError(f"{block_type} '{name}' not found")

        end = len(lines)
        for j in range(start + 1, len(lines)):
            line = lines[j]
            if not line.strip():
                continue
            current_indent = len(line) - len(line.lstrip(" "))
            if current_indent <= indent and re.match(r"^\s*(def|class)\s+", line):
                end = j
                break
        return start, end

    def _apply_anchor_edit(self, path: str, original: str, operation: Dict) -> Tuple[str, str]:
        mode = str((operation or {}).get("mode") or "").strip().lower()
        if not mode:
            raise PatchApplyError("operation.mode is required")

        updated = original
        if mode == "replace_text":
            find = str(operation.get("find") or "")
            replace = str(operation.get("replace") or "")
            count = int(operation.get("count", 1) or 1)
            if not find:
                raise PatchApplyError("replace_text requires non-empty 'find'")
            if find not in updated:
                raise PatchApplyError(f"replace_text anchor not found in {path}")
            updated = updated.replace(find, replace, -1 if count < 0 else count)

        elif mode == "insert_before":
            anchor = str(operation.get("anchor") or "")
            insert_text = str(operation.get("insert") or "")
            if not anchor:
                raise PatchApplyError("insert_before requires 'anchor'")
            idx = updated.find(anchor)
            if idx < 0:
                raise PatchApplyError(f"insert_before anchor not found in {path}")
            updated = updated[:idx] + insert_text + updated[idx:]

        elif mode == "insert_after":
            anchor = str(operation.get("anchor") or "")
            insert_text = str(operation.get("insert") or "")
            if not anchor:
                raise PatchApplyError("insert_after requires 'anchor'")
            idx = updated.find(anchor)
            if idx < 0:
                raise PatchApplyError(f"insert_after anchor not found in {path}")
            updated = updated[: idx + len(anchor)] + insert_text + updated[idx + len(anchor):]

        elif mode == "append_end":
            append_text = str(operation.get("append") or "")
            if not append_text:
                raise PatchApplyError("append_end requires 'append'")
            if updated and not updated.endswith("\n"):
                updated += "\n"
            updated += append_text

        elif mode == "replace_in_block":
            block_type = str(operation.get("block_type") or "function").strip().lower()
            name = str(operation.get("name") or "").strip()
            find = str(operation.get("find") or "")
            replace = str(operation.get("replace") or "")
            start, end = self._find_block_range(updated, block_type, name)
            lines = updated.splitlines(keepends=True)
            block = "".join(lines[start:end])
            if find and find not in block:
                raise PatchApplyError(f"replace_in_block find text not found in {block_type} '{name}'")
            new_block = block.replace(find, replace, 1) if find else replace
            lines[start:end] = [new_block]
            updated = "".join(lines)
        else:
            raise PatchApplyError(f"unsupported apply_patch operation mode: {mode}")

        if updated == original:
            raise PatchApplyError(f"operation '{mode}' produced no changes")

        diff_text = _make_unified_diff(path, original, updated)
        return updated, diff_text

    def _extract_simple_replace_from_diff(self, diff_text: str) -> Optional[Tuple[str, str]]:
        if "@@" not in (diff_text or ""):
            return None
        removed: List[str] = []
        added: List[str] = []
        for line in (diff_text or "").splitlines(keepends=True):
            if line.startswith("---") or line.startswith("+++") or line.startswith("@@"):
                continue
            if line.startswith("-"):
                removed.append(line[1:])
            elif line.startswith("+"):
                added.append(line[1:])
        if not removed and not added:
            return None
        find = "".join(removed)
        replace = "".join(added)
        if not find:
            return None
        return find, replace

    def _read_current_text(self, path: str) -> Tuple[str, str]:
        full = _safe_join(self.project_dir, path)
        if not _is_text_file(full):
            raise PatchApplyError(f"non-text/binary file: {path}")
        if not os.path.exists(full):
            raise PatchApplyError(f"file not found: {path}")
        with open(full, "r", encoding="utf-8", errors="ignore") as file_obj:
            return full, file_obj.read()

    def _compute_replace_in_memory(self, original: str, find: str, replace: str, count: int = 1) -> Tuple[str, int, str]:
        if find is None or find == "":
            raise PatchApplyError("'find' must be a non-empty string")
        if replace is None:
            replace = ""

        limit = -1 if count is None or int(count) < 0 else int(count)

        if find in original:
            if limit < 0:
                updated = original.replace(find, replace)
                occurrences = original.count(find)
            else:
                updated = original.replace(find, replace, limit)
                occurrences = min(original.count(find), limit)
            match_mode = "exact"
        else:
            norm_orig = _normalize_for_match(original)
            norm_find = _normalize_for_match(find)
            if not norm_find or norm_find not in norm_orig:
                sample = (find or "").splitlines()[:1]
                sample_txt = sample[0][:120] if sample else ""
                raise PatchApplyError(f"anchor not found. First-line probe: {sample_txt!r}")

            orig_lines = original.splitlines(keepends=True)
            find_lines_norm = norm_find.split("\n")
            n = len(find_lines_norm)
            hits: List[int] = []
            norm_lines = [_normalize_for_match(ln).rstrip("\n") for ln in orig_lines]
            for k in range(0, len(norm_lines) - n + 1):
                if norm_lines[k:k + n] == find_lines_norm:
                    hits.append(k)
            if not hits:
                raise PatchApplyError("normalized anchor located but line span could not be aligned")

            selected = hits if (limit < 0 or limit > len(hits)) else hits[:limit]
            new_lines = list(orig_lines)
            for start in reversed(selected):
                new_lines[start:start + n] = [replace]
            updated = "".join(new_lines)
            occurrences = len(selected)
            match_mode = "normalized"

        if updated == original:
            raise PatchApplyError("anchor matched but produced no changes")
        return updated, occurrences, match_mode

    def build_updated_content(
        self,
        path: str,
        *,
        diff: str = "",
        operation: Optional[Dict] = None,
        find: Optional[str] = None,
        replace: Optional[str] = None,
        count: int = 1,
        content: Optional[str] = None,
    ) -> ToolResult:
        """
        Build full updated content in-memory without writing to disk.
        Used by deterministic fallback flows.
        """
        try:
            full, original = self._read_current_text(path)
            mode = "unknown"

            if operation:
                updated, _diff_preview = self._apply_anchor_edit(path, original, operation)
                mode = f"op:{operation.get('mode')}"
            elif content is not None:
                updated = str(content)
                mode = "content"
            elif find is not None:
                updated, _occ, match_mode = self._compute_replace_in_memory(original, find, replace or "", count=count)
                mode = f"replace:{match_mode}"
            elif str(diff or "").strip():
                try:
                    updated = _apply_unified_diff(original, diff or "")
                    mode = "diff"
                except PatchApplyError:
                    extracted = self._extract_simple_replace_from_diff(diff or "")
                    if not extracted:
                        raise
                    f_text, r_text = extracted
                    updated, _occ, match_mode = self._compute_replace_in_memory(
                        original,
                        f_text,
                        r_text,
                        count=1,
                    )
                    mode = f"diff:{match_mode}"
            else:
                return ToolResult(False, "build_updated_content: no operation/diff/content/find provided")

            if updated == original:
                return ToolResult(
                    True,
                    f"NO_CHANGE: {path} already matches requested content.",
                    {
                        "path": _norm(path),
                        "full_path": full,
                        "original": original,
                        "updated": updated,
                        "mode": mode,
                        "no_change": True,
                    },
                )

            return ToolResult(
                True,
                f"Built updated content for {path} (mode={mode}).",
                {
                    "path": _norm(path),
                    "full_path": full,
                    "original": original,
                    "updated": updated,
                    "mode": mode,
                    "no_change": False,
                },
            )
        except PatchApplyError as exc:
            return ToolResult(False, f"build_updated_content failed: {exc}")
        except Exception as exc:
            self.logger.exception("build_updated_content failed path=%s", path)
            return ToolResult(False, f"build_updated_content failed: {exc}")

    def choose_hybrid_edit_strategy(
        self,
        path: str,
        *,
        desired_content: Optional[str] = None,
        operations: Optional[List[Dict[str, Any]]] = None,
        patch_text: str = "",
    ) -> ToolResult:
        try:
            _full, original = self._read_current_text(path)
            decision = self.structured_engine.choose_strategy(
                original_content=original,
                desired_content=desired_content,
                operations=operations,
                patch_text=patch_text,
            )
            return ToolResult(
                True,
                f"Hybrid strategy selected: {decision.strategy}. {decision.reason}",
                {"path": _norm(path), "strategy": decision.strategy, "reason": decision.reason},
            )
        except Exception as exc:
            self.logger.exception("choose_hybrid_edit_strategy failed path=%s", path)
            return ToolResult(False, f"choose_hybrid_edit_strategy failed: {exc}")

    # -------------------------- filesystem tools -------------------------- #

    def list_files(self, force_refresh: bool = False) -> ToolResult:
        try:
            if not force_refresh and self._list_files_cache is not None:
                files = list(self._list_files_cache)
                return ToolResult(True, f"Listed {len(files)} files. [CACHED]", {"files": files, "cached": True})

            ignored_dirs = {
                ".git",
                "__pycache__",
                ".venv",
                "node_modules",
                ".agnt_backups",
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
            }
            files: List[str] = []
            for root, dirs, filenames in os.walk(self.project_dir):
                dirs[:] = [d for d in dirs if d not in ignored_dirs]
                for fn in filenames:
                    full = os.path.join(root, fn)
                    rel = os.path.relpath(full, self.project_dir)
                    rel_norm = _norm(rel)
                    if not _is_path_allowed(rel_norm):
                        continue
                    files.append(rel_norm)
            files.sort()
            self._list_files_cache = list(files)
            if files:
                try:
                    self.symbol_index.rebuild(files)
                except Exception:
                    self.logger.exception("Failed to rebuild project symbol index")
            self.logger.info("list_files returned %s files", len(files))
            return ToolResult(True, f"Listed {len(files)} files.", {"files": files, "cached": False})
        except Exception as exc:
            self.logger.exception("list_files failed")
            return ToolResult(False, f"list_files failed: {exc}")

    def read_file(self, path: str, max_bytes: int = 200_000) -> ToolResult:
        try:
            full = _safe_join(self.project_dir, path)
            rel = _norm(path)

            if not os.path.exists(full):
                return ToolResult(False, f"read_file: file not found: {path}")
            if not _is_text_file(full):
                return ToolResult(False, f"read_file: non-text/binary file: {path}")

            size = os.path.getsize(full)
            mtime = os.path.getmtime(full)
            if size > max_bytes * 3:
                return ToolResult(False, f"read_file: file too large for safe context load: {path} ({size} bytes)")

            cached = self._read_cache.get(rel)
            if cached and cached.get("mtime") == mtime:
                return ToolResult(
                    True,
                    f"Read {path} ({cached.get('size', size)} bytes){' [TRUNCATED]' if cached.get('truncated') else ''}. [CACHED]",
                    {
                        "path": rel,
                        "content": cached.get("content", ""),
                        "truncated": bool(cached.get("truncated", False)),
                        "cached": True,
                        "size": int(cached.get("size", size)),
                        "mtime": mtime,
                        "sha256": cached.get("sha256"),
                    },
                )

            with open(full, "r", encoding="utf-8", errors="ignore") as file_obj:
                data = file_obj.read(max_bytes + 1)

            truncated = len(data.encode("utf-8", errors="ignore")) > max_bytes
            if truncated:
                data = data[:max_bytes]

            sha = _file_sha256(data) if not truncated else None
            self._read_cache[rel] = {"content": data, "truncated": truncated, "size": size, "mtime": mtime, "sha256": sha}
            self.logger.info("read_file path=%s size=%s truncated=%s", rel, size, truncated)
            return ToolResult(
                True,
                f"Read {path} ({size} bytes){' [TRUNCATED]' if truncated else ''}.",
                {"path": rel, "content": data, "truncated": truncated, "cached": False, "size": size, "mtime": mtime, "sha256": sha},
            )
        except Exception as exc:
            self.logger.exception("read_file failed path=%s", path)
            return ToolResult(False, f"read_file failed: {exc}")

    def create_file(self, path: str, content: str) -> ToolResult:
        try:
            full = _safe_join(self.project_dir, path)
            if os.path.exists(full):
                return ToolResult(False, f"create_file: already exists: {path}")
            if not _is_text_file(full):
                return ToolResult(False, f"create_file: blocked non-text extension: {path}")
            os.makedirs(os.path.dirname(full), exist_ok=True)
            with open(full, "w", encoding="utf-8") as file_obj:
                file_obj.write(content or "")
            self._invalidate_list_cache()
            self._invalidate_read_cache_for_path(path)
            self._update_symbol_index(path)
            self.logger.info("create_file path=%s", path)
            return ToolResult(True, f"Created file {path}.", {"path": _norm(path)})
        except Exception as exc:
            self.logger.exception("create_file failed path=%s", path)
            return ToolResult(False, f"create_file failed: {exc}")

    def write_file(self, path: str, content: str) -> ToolResult:
        try:
            full = _safe_join(self.project_dir, path)
            if not _is_text_file(full):
                return ToolResult(False, f"write_file: blocked non-text extension: {path}")
            os.makedirs(os.path.dirname(full), exist_ok=True)
            with open(full, "w", encoding="utf-8") as file_obj:
                file_obj.write(content or "")
            self._invalidate_list_cache()
            self._invalidate_read_cache_for_path(path)
            self._update_symbol_index(path)
            self.logger.info("write_file path=%s", path)
            return ToolResult(True, f"Wrote file {path}.", {"path": _norm(path)})
        except Exception as exc:
            self.logger.exception("write_file failed path=%s", path)
            return ToolResult(False, f"write_file failed: {exc}")

    def delete_file(self, path: str) -> ToolResult:
        try:
            full = _safe_join(self.project_dir, path)
            if not os.path.exists(full):
                return ToolResult(False, f"delete_file: file not found: {path}")
            os.remove(full)
            self._invalidate_list_cache()
            self._invalidate_read_cache_for_path(path)
            self._remove_symbol_index(path)
            self.logger.info("delete_file path=%s", path)
            return ToolResult(True, f"Deleted file {path}.", {"path": _norm(path)})
        except Exception as exc:
            self.logger.exception("delete_file failed path=%s", path)
            return ToolResult(False, f"delete_file failed: {exc}")

    def apply_patch(self, path: str, diff: str = "", operation: Optional[Dict] = None) -> ToolResult:
        try:
            full = _safe_join(self.project_dir, path)
            if not _is_text_file(full):
                return ToolResult(False, f"apply_patch: non-text/binary file: {path}")

            existed = os.path.exists(full)
            if not existed:
                original = ""
            else:
                with open(full, "r", encoding="utf-8", errors="ignore") as file_obj:
                    original = file_obj.read()

            diff_preview = ""
            mode = "diff"
            if operation:
                updated, diff_preview = self._apply_anchor_edit(path, original, operation)
                mode = f"op:{operation.get('mode')}"
            else:
                try:
                    updated = _apply_unified_diff(original, diff or "")
                    diff_preview = _make_unified_diff(path, original, updated)
                except PatchApplyError:
                    # Fallback: extract a small replacement from the failing diff and try exact replacement.
                    pair = self._extract_simple_replace_from_diff(diff or "")
                    if not pair:
                        raise
                    find, replace = pair
                    if find not in original:
                        raise
                    updated = original.replace(find, replace, 1)
                    diff_preview = _make_unified_diff(path, original, updated)
                    mode = "diff:fallback-replace"

            backup = _make_backup(full) if existed else None
            _atomic_write(full, updated)

            self._invalidate_list_cache()
            self._invalidate_read_cache_for_path(path)
            self._update_symbol_index(path)
            self.logger.info("apply_patch path=%s mode=%s backup=%s", path, mode, bool(backup))
            return ToolResult(
                True,
                f"Applied patch to {path}.",
                {
                    "path": _norm(path),
                    "backup": _norm(os.path.relpath(backup, self.project_dir)) if backup else None,
                    "mode": mode,
                    "diff_preview": diff_preview[:8000],
                },
            )
        except PatchApplyError as exc:
            self.logger.warning("apply_patch validation failed path=%s reason=%s", path, exc)
            return ToolResult(False, f"apply_patch failed: {exc}")
        except Exception as exc:
            self.logger.exception("apply_patch failed path=%s", path)
            return ToolResult(False, f"apply_patch failed: {exc}")

    def replace_in_file(self, path: str, find: str, replace: str, count: int = 1) -> ToolResult:
        """Anchor-based edit: replace an exact substring (whitespace-tolerant fallback).

        - If `find` matches verbatim, do an exact byte-equal replacement.
        - Otherwise, try matching on a normalized (CRLF/trailing-ws stripped) view.
        - `count` limits how many occurrences are replaced (use -1 for all).
        - Refuses to operate when `find` is empty or matches nothing.
        """
        try:
            full = _safe_join(self.project_dir, path)
            if not _is_text_file(full):
                return ToolResult(False, f"replace_in_file: non-text/binary file: {path}")
            if not os.path.exists(full):
                return ToolResult(False, f"replace_in_file: file not found: {path}")

            with open(full, "r", encoding="utf-8", errors="ignore") as file_obj:
                original = file_obj.read()
            try:
                updated, occurrences, match_mode = self._compute_replace_in_memory(original, find, replace, count=count)
            except PatchApplyError as exc:
                return ToolResult(False, f"replace_in_file: {exc} in {path}")

            backup = _make_backup(full)
            _atomic_write(full, updated)
            self._invalidate_list_cache()
            self._invalidate_read_cache_for_path(path)
            self._update_symbol_index(path)
            self.logger.info(
                "replace_in_file path=%s mode=%s occurrences=%s backup=%s",
                path, match_mode, occurrences, bool(backup),
            )
            return ToolResult(
                True,
                f"Replaced {occurrences} occurrence(s) in {path} (mode={match_mode}).",
                {
                    "path": _norm(path),
                    "occurrences": occurrences,
                    "mode": match_mode,
                    "backup": _norm(os.path.relpath(backup, self.project_dir)) if backup else None,
                },
            )
        except Exception as exc:
            self.logger.exception("replace_in_file failed path=%s", path)
            return ToolResult(False, f"replace_in_file failed: {exc}")

    def replace_file_safely(
        self,
        path: str,
        content: str,
        expected_sha256: Optional[str] = None,
        fallback_source: Optional[str] = None,
        sha_retry: bool = True,
    ) -> ToolResult:
        """Last-resort full-file replacement with backup and atomic write.

        - Refuses to overwrite if `expected_sha256` is provided and does not match the on-disk file.
        - Always creates a `.bak` of the prior version when the file existed.
        - Refuses if the new content is empty (likely a model error).
        """
        try:
            if content is None:
                return ToolResult(False, "replace_file_safely: 'content' is required")
            if not str(content).strip():
                return ToolResult(False, "replace_file_safely: refusing empty content (use delete_file if intended)")

            full = _safe_join(self.project_dir, path)
            if not _is_text_file(full):
                return ToolResult(False, f"replace_file_safely: blocked non-text extension: {path}")

            existed = os.path.exists(full)
            previous = ""
            if existed:
                with open(full, "r", encoding="utf-8", errors="ignore") as file_obj:
                    previous = file_obj.read()
                if expected_sha256:
                    actual = _file_sha256(previous)
                    if actual.lower() != str(expected_sha256).lower():
                        if sha_retry:
                            # Re-read once and continue using the latest content baseline.
                            with open(full, "r", encoding="utf-8", errors="ignore") as file_obj:
                                previous = file_obj.read()
                            actual_retry = _file_sha256(previous)
                            if actual_retry.lower() != str(expected_sha256).lower():
                                self.logger.warning(
                                    "replace_file_safely sha mismatch path=%s expected=%s actual=%s retry_actual=%s",
                                    path,
                                    str(expected_sha256)[:12],
                                    actual[:12],
                                    actual_retry[:12],
                                )
                                if previous == content:
                                    return ToolResult(
                                        True,
                                        f"NO_CHANGE: {path} already matches target content after SHA refresh.",
                                        {
                                            "path": _norm(path),
                                            "no_change": True,
                                            "sha_refreshed": True,
                                            "prev_lines": len(previous.splitlines()),
                                            "new_lines": len(content.splitlines()),
                                        },
                                    )
                                return ToolResult(
                                    False,
                                    (
                                        f"replace_file_safely: sha mismatch for {path} after refresh "
                                        f"(expected {str(expected_sha256)[:12]}.., got {actual_retry[:12]}..)."
                                    ),
                                )
                            else:
                                actual = actual_retry
                        else:
                            return ToolResult(
                                False,
                                f"replace_file_safely: sha mismatch for {path} (expected {expected_sha256[:12]}.., got {actual[:12]}..). Re-read the file.",
                            )

            if existed and previous == content:
                return ToolResult(
                    True,
                    f"NO_CHANGE: {path} already matches target content.",
                    {
                        "path": _norm(path),
                        "no_change": True,
                        "prev_lines": len(previous.splitlines()),
                        "new_lines": len(content.splitlines()),
                    },
                )

            backup = _make_backup(full) if existed else None
            _atomic_write(full, content)
            self._invalidate_list_cache()
            self._invalidate_read_cache_for_path(path)
            self._update_symbol_index(path)

            prev_lines = len(previous.splitlines()) if existed else 0
            new_lines = len(content.splitlines())
            lines_added, lines_removed = _diff_line_counts(previous, content)
            diff_preview = _make_unified_diff(path, previous, content)[:8000]
            self.logger.info(
                "replace_file_safely path=%s existed=%s backup=%s prev_lines=%s new_lines=%s added=%s removed=%s fallback_source=%s",
                path,
                existed,
                bool(backup),
                prev_lines,
                new_lines,
                lines_added,
                lines_removed,
                fallback_source or "",
            )
            return ToolResult(
                True,
                f"Replaced file safely {path} (+{lines_added}/-{lines_removed}, {prev_lines}->{new_lines} lines).",
                {
                    "path": _norm(path),
                    "backup": _norm(os.path.relpath(backup, self.project_dir)) if backup else None,
                    "previous_sha256": _file_sha256(previous) if existed else None,
                    "new_sha256": _file_sha256(content),
                    "prev_lines": prev_lines,
                    "new_lines": new_lines,
                    "lines_added": lines_added,
                    "lines_removed": lines_removed,
                    "diff_preview": diff_preview,
                    "fallback_used": bool(fallback_source),
                    "fallback_source": fallback_source,
                    "no_change": False,
                },
            )
        except Exception as exc:
            self.logger.exception("replace_file_safely failed path=%s", path)
            return ToolResult(False, f"replace_file_safely failed: {exc}")

    def validate_file(self, path: str) -> ToolResult:
        """Lightweight post-edit validation for a single file."""
        try:
            full = _safe_join(self.project_dir, path)
            rel = _norm(path)
            if not os.path.exists(full):
                return ToolResult(False, f"validate_file: file not found: {path}")
            if not _is_text_file(full):
                return ToolResult(True, f"validate_file: skipped non-text file {path}.", {"path": rel, "skipped": True})

            result = self.syntax_validator.validate_file(full)
            if not result.get("ok", False):
                return ToolResult(False, f"validate_file: {result.get('message', 'validation failed')}", {"path": rel, **result})

            # Keep HTML visibility checks explicit in agent tools.
            ext = os.path.splitext(full)[1].lower()
            if ext in {".html", ".htm"}:
                with open(full, "r", encoding="utf-8", errors="ignore") as f:
                    text = f.read()
                layout = validate_layout_visibility(text)
                if not layout.get("ok", True):
                    return ToolResult(
                        False,
                        f"validate_file: layout visibility checks failed for {path}.",
                        {"path": rel, "layout": layout},
                    )

            return ToolResult(True, f"validate_file: {result.get('message', 'ok')}", {"path": rel, **result})
        except Exception as exc:
            self.logger.exception("validate_file failed path=%s", path)
            return ToolResult(False, f"validate_file failed: {exc}")

    def validate_web_change(
        self,
        goal: str,
        *,
        entrypoint: Optional[str] = None,
        changed_files: Optional[List[str]] = None,
        expected_texts: Optional[List[str]] = None,
    ) -> ToolResult:
        """Validate that requested web changes are visible and wired correctly."""
        try:
            detected = self._detect_entrypoint()
            if entrypoint:
                entry_rel = _norm(entrypoint)
                entry_type = "web" if entry_rel.endswith(".html") else ""
            elif detected:
                entry_rel = _norm(detected.get("path") or "")
                entry_type = str(detected.get("type") or "")
            else:
                return ToolResult(False, "validate_web_change: no entrypoint detected.")

            if entry_type != "web" and not entry_rel.endswith(".html"):
                return ToolResult(True, "validate_web_change: non-web entrypoint detected; skipped.", {"skipped": True})

            entry_full = _safe_join(self.project_dir, entry_rel)
            if not os.path.exists(entry_full):
                return ToolResult(False, f"validate_web_change: entrypoint not found: {entry_rel}")

            with open(entry_full, "r", encoding="utf-8", errors="ignore") as f:
                html = f.read()
            low_html = html.lower()
            failures: List[str] = []
            warnings: List[str] = []

            body_open = low_html.find("<body")
            if body_open < 0:
                failures.append("index.html is missing a <body> tag.")
                body_start = 0
                body_end = len(html)
            else:
                body_start = low_html.find(">", body_open)
                body_start = body_start + 1 if body_start >= 0 else body_open
                body_end = low_html.rfind("</body>")
                if body_end < body_start:
                    body_end = len(html)

            css_refs = re.findall(r'<link[^>]+href=["\']([^"\']+)["\'][^>]*>', html, flags=re.IGNORECASE)
            js_refs = re.findall(r'<script[^>]+src=["\']([^"\']+)["\'][^>]*>', html, flags=re.IGNORECASE)
            css_files = [_resolve_asset_rel(entry_rel, ref) for ref in css_refs]
            js_files = [_resolve_asset_rel(entry_rel, ref) for ref in js_refs]
            css_files = [p for p in css_files if p]
            js_files = [p for p in js_files if p]

            css_text_blocks: List[str] = []
            for rel in css_files:
                try:
                    css_full = _safe_join(self.project_dir, rel)
                except Exception:
                    failures.append(f"Linked CSS path is unsafe: {rel}")
                    continue
                if not os.path.exists(css_full):
                    failures.append(f"Linked CSS file missing: {rel}")
                    continue
                with open(css_full, "r", encoding="utf-8", errors="ignore") as f:
                    css_text_blocks.append(f.read())

            for rel in js_files:
                try:
                    js_full = _safe_join(self.project_dir, rel)
                except Exception:
                    failures.append(f"Linked JS path is unsafe: {rel}")
                    continue
                if not os.path.exists(js_full):
                    failures.append(f"Linked JS file missing: {rel}")

            css_combined = "\n".join(css_text_blocks).lower()
            expected = list(expected_texts or []) or _extract_goal_expected_texts(goal)
            checked_expected: List[Dict[str, Any]] = []
            for raw in expected:
                token = str(raw or "").strip()
                if not token:
                    continue
                idx = html.find(token)
                if idx < 0:
                    idx = low_html.find(token.lower())
                if idx < 0:
                    checked_expected.append({"text": token, "visible": False, "reason": "missing"})
                    failures.append(f"Requested text not found in {entry_rel}: {token}")
                    continue
                in_body = body_start <= idx <= body_end
                if not in_body:
                    checked_expected.append({"text": token, "visible": False, "reason": "outside_body"})
                    failures.append(f"Requested text exists but is outside <body>: {token}")
                    continue

                container = _nearest_open_tag_info(html, idx)
                context_before = low_html[max(body_start, idx - 320):idx]
                context_hidden = any(
                    marker in context_before
                    for marker in ("display:none", "visibility:hidden", "opacity:0", " class='hidden", ' class="hidden')
                )
                if context_hidden or _is_hidden_tag(container, css_combined):
                    checked_expected.append({"text": token, "visible": False, "reason": "hidden"})
                    failures.append(f"Requested text appears in hidden container: {token}")
                    continue
                checked_expected.append({"text": token, "visible": True, "reason": "ok"})

            # Additional visibility checks from CSS/layout heuristics.
            if re.search(r"\bdisplay\s*:\s*none\b", css_combined):
                warnings.append("CSS contains display:none rules; verify section visibility.")
            if re.search(r"\bopacity\s*:\s*0(\.0+)?\b", css_combined):
                warnings.append("CSS contains opacity:0 rules; verify section visibility.")
            if re.search(r"\bposition\s*:\s*(absolute|fixed)\b", css_combined) and re.search(r"\b(top|left)\s*:\s*-\d", css_combined):
                failures.append("CSS may hide content via absolute/fixed positioning with negative offset.")
            if re.search(r"\bz-index\s*:\s*-\d+", css_combined):
                failures.append("CSS may hide content with negative z-index.")

            # Detect standard web files when present but not linked from index.
            standard_css = {"style.css", "public/style.css", "static/style.css"}
            standard_js = {"script.js", "public/script.js", "static/script.js"}
            listed = self.list_files(force_refresh=False)
            files_set = set((listed.data or {}).get("files", [])) if listed.ok else set()
            if files_set.intersection(standard_css) and not css_files:
                failures.append("No CSS file is linked in index.html.")
            if files_set.intersection(standard_js) and not js_files:
                failures.append("No JS file is linked in index.html.")

            changed = {_norm(p) for p in (changed_files or [])}
            if changed and any(p.endswith((".css", ".js")) for p in changed) and entry_rel not in changed:
                warnings.append("Only CSS/JS changed while entrypoint HTML stayed unchanged.")

            data = {
                "entrypoint": entry_rel,
                "entrypoint_type": "web",
                "linked_css": css_files,
                "linked_js": js_files,
                "expected_texts": expected,
                "checks": checked_expected,
                "failures": failures,
                "warnings": warnings,
            }
            if failures:
                self.logger.warning("validate_web_change failed entrypoint=%s failures=%s", entry_rel, failures)
                return ToolResult(False, f"validate_web_change: {'; '.join(failures)}", data)
            self.logger.info("validate_web_change passed entrypoint=%s", entry_rel)
            return ToolResult(True, "validate_web_change: requested web changes are visible.", data)
        except Exception as exc:
            self.logger.exception("validate_web_change failed")
            return ToolResult(False, f"validate_web_change failed: {exc}")

    def analyze_file_structure(self, path: str, *, max_bytes: int = 300_000) -> ToolResult:
        try:
            full = _safe_join(self.project_dir, path)
            rel = _norm(path)
            if not os.path.exists(full):
                return ToolResult(False, f"analyze_file_structure: file not found: {path}")
            if not _is_text_file(full):
                return ToolResult(False, f"analyze_file_structure: non-text/binary file: {path}")

            mtime = os.path.getmtime(full)
            cached = self._structure_cache.get(rel)
            if cached and cached.get("mtime") == mtime:
                cached_structure = cached.get("structure", {})
                return ToolResult(
                    True,
                    f"analyze_file_structure: cached structure for {path}.",
                    {
                        "path": rel,
                        "structure": cached_structure,
                        "cached": True,
                        "mtime": mtime,
                        "structure_found": True,
                        "language": cached_structure.get("language"),
                        "parser_backend": cached_structure.get("parser_backend", "fallback"),
                    },
                )

            with open(full, "r", encoding="utf-8", errors="ignore") as f:
                content = f.read(max_bytes + 1)
            if len(content.encode("utf-8", errors="ignore")) > max_bytes:
                content = content[:max_bytes]

            structure = self.structure_analyzer.analyze(rel, content)
            self._structure_cache[rel] = {"mtime": mtime, "structure": structure}
            return ToolResult(
                True,
                f"analyze_file_structure: extracted structure for {path}.",
                {
                    "path": rel,
                    "structure": structure,
                    "cached": False,
                    "mtime": mtime,
                    "structure_found": True,
                    "language": structure.get("language"),
                    "parser_backend": structure.get("parser_backend", "fallback"),
                },
            )
        except Exception as exc:
            self.logger.exception("analyze_file_structure failed path=%s", path)
            return ToolResult(False, f"analyze_file_structure failed: {exc}")

    def structured_edit(
        self,
        path: str,
        operations: List[Dict[str, Any]],
        expected_sha256: Optional[str] = None,
    ) -> ToolResult:
        try:
            full = _safe_join(self.project_dir, path)
            if not _is_text_file(full):
                return ToolResult(False, f"structured_edit: non-text/binary file: {path}")
            if not os.path.exists(full):
                return ToolResult(False, f"structured_edit: file not found: {path}")
            if not isinstance(operations, list) or not operations:
                return ToolResult(False, "structured_edit: operations must be a non-empty list")

            with open(full, "r", encoding="utf-8", errors="ignore") as f:
                original = f.read()
            if expected_sha256:
                actual = _file_sha256(original)
                if actual.lower() != str(expected_sha256).lower():
                    # Re-read once (stale read protection).
                    with open(full, "r", encoding="utf-8", errors="ignore") as f:
                        original = f.read()
                    actual2 = _file_sha256(original)
                    if actual2.lower() != str(expected_sha256).lower() and original != "":
                        self.logger.warning(
                            "structured_edit sha mismatch path=%s expected=%s actual=%s refreshed=%s",
                            path,
                            str(expected_sha256)[:12],
                            actual[:12],
                            actual2[:12],
                        )

            structure = self.structure_analyzer.analyze(_norm(path), original)
            executed = self.structured_engine.execute_structured(_norm(path), original, operations)
            if not executed.get("ok", False):
                return ToolResult(
                    False,
                    f"structured_edit failed: {executed.get('message') or 'operation execution failed'}",
                    {
                        "path": _norm(path),
                        "verification": executed.get("verification", {}),
                        "operations_executed": executed.get("operations_executed", []),
                        "structure": structure,
                    },
                )

            replacement = self.replace_file_safely(
                path=path,
                content=str(executed.get("updated_content", "")),
                expected_sha256=expected_sha256,
                fallback_source="structured_edit",
                sha_retry=True,
            )
            if not replacement.ok and "sha mismatch" in str(replacement.observation or "").lower():
                # Re-read latest content and retry deterministic operation execution once.
                with open(full, "r", encoding="utf-8", errors="ignore") as f:
                    refreshed = f.read()
                refreshed_sha = _file_sha256(refreshed)
                retry_exec = self.structured_engine.execute_structured(_norm(path), refreshed, operations)
                if retry_exec.get("ok", False) and str(retry_exec.get("updated_content", "")).strip():
                    replacement = self.replace_file_safely(
                        path=path,
                        content=str(retry_exec.get("updated_content", "")),
                        expected_sha256=refreshed_sha,
                        fallback_source="structured_edit",
                        sha_retry=False,
                    )
            if not replacement.ok:
                return replacement

            data = dict(replacement.data or {})
            data.update(
                {
                    "path": _norm(path),
                    "operations_executed": executed.get("operations_executed", []),
                    "verification": executed.get("verification", {}),
                    "edit_method_selected": "structured_edit",
                    "fallback_used": bool(data.get("fallback_used")),
                    "operation_count": len(executed.get("operations_executed", [])),
                    "structure": structure,
                }
            )
            return ToolResult(
                True,
                f"structured_edit applied to {path} with {len(executed.get('operations_executed', []))} operation(s).",
                data,
            )
        except Exception as exc:
            self.logger.exception("structured_edit failed path=%s", path)
            return ToolResult(False, f"structured_edit failed: {exc}")

    def get_project_symbols(self, path: Optional[str] = None) -> ToolResult:
        try:
            if path:
                rel = _norm(path)
                symbols = self.symbol_index.get_file_symbols(rel)
                if not symbols:
                    self.symbol_index.update_file(rel)
                    symbols = self.symbol_index.get_file_symbols(rel)
                return ToolResult(
                    True,
                    f"Loaded symbols for {rel}.",
                    {"path": rel, "symbols": symbols, "index_file": "project_index.json"},
                )

            data = self.symbol_index.data if isinstance(self.symbol_index.data, dict) else {}
            files = data.get("files", {})
            count = len(files) if isinstance(files, dict) else 0
            return ToolResult(
                True,
                f"Loaded project symbol index ({count} files).",
                {"count": count, "index_file": "project_index.json", "files": files},
            )
        except Exception as exc:
            self.logger.exception("get_project_symbols failed")
            return ToolResult(False, f"get_project_symbols failed: {exc}")

    # ------------------------------ code tools ----------------------------- #

    def search_code(self, query: str, max_results: int = 20) -> ToolResult:
        try:
            if not query or not str(query).strip():
                return ToolResult(False, "search_code: query is empty")
            q = str(query)
            hits: List[Dict] = []
            ignored_dirs = {
                ".git",
                "__pycache__",
                ".venv",
                "node_modules",
                ".agnt_backups",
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
            }
            for root, dirs, filenames in os.walk(self.project_dir):
                dirs[:] = [d for d in dirs if d not in ignored_dirs]
                for fn in filenames:
                    full = os.path.join(root, fn)
                    rel = _norm(os.path.relpath(full, self.project_dir))
                    if not _is_path_allowed(rel) or not _is_text_file(full):
                        continue
                    try:
                        with open(full, "r", encoding="utf-8", errors="ignore") as file_obj:
                            for idx, line in enumerate(file_obj, start=1):
                                if q in line:
                                    hits.append({"path": rel, "line": idx, "text": line.rstrip("\n")})
                                    if len(hits) >= max_results:
                                        self.logger.info("search_code query=%s matches=%s truncated=true", q, len(hits))
                                        return ToolResult(True, f"Found {len(hits)} matches for query.", {"matches": hits, "truncated": True})
                    except Exception:
                        continue
            self.logger.info("search_code query=%s matches=%s truncated=false", q, len(hits))
            return ToolResult(True, f"Found {len(hits)} matches for query.", {"matches": hits, "truncated": False})
        except Exception as exc:
            self.logger.exception("search_code failed")
            return ToolResult(False, f"search_code failed: {exc}")

    # ---------------------------- execution tools -------------------------- #

    def _detect_entrypoint(self) -> Optional[Dict[str, str]]:
        package_json = os.path.join(self.project_dir, "package.json")
        node_candidates: List[Dict[str, str]] = [{"path": "server.js", "type": "node"}]
        if os.path.exists(package_json):
            frontend_markers = [
                os.path.join("src", "App.jsx"),
                os.path.join("src", "App.tsx"),
                os.path.join("src", "main.jsx"),
                os.path.join("src", "main.tsx"),
                os.path.join("app", "page.tsx"),
                os.path.join("app", "page.jsx"),
            ]
            if any(os.path.exists(os.path.join(self.project_dir, marker)) for marker in frontend_markers):
                node_candidates.append({"path": "package.json", "type": "node_package"})
            node_candidates.append({"path": "index.js", "type": "node"})
        candidates = [
            {"path": "main.py", "type": "python_main"},
            {"path": "app.py", "type": "python_app"},
            *node_candidates,
            {"path": "index.html", "type": "web"},
            {"path": "public/index.html", "type": "web"},
            {"path": "main.cpp", "type": "cpp"},
        ]
        for item in candidates:
            rel = _norm(item["path"])
            full = os.path.join(self.project_dir, rel)
            if os.path.exists(full):
                return {"path": rel, "type": item["type"]}
        return None

    def detect_entrypoint(self) -> ToolResult:
        try:
            detected = self._detect_entrypoint()
            if not detected:
                return ToolResult(
                    False,
                    (
                        "No known entrypoint found. Expected one of: "
                        "main.py, app.py, package.json frontend app, (package.json + server.js/index.js), "
                        "index.html, public/index.html, main.cpp."
                    ),
                )
            return ToolResult(
                True,
                f"Detected entrypoint {detected['path']} ({detected['type']}).",
                {"entrypoint": detected["path"], "entrypoint_type": detected["type"]},
            )
        except Exception as exc:
            self.logger.exception("detect_entrypoint failed")
            return ToolResult(False, f"detect_entrypoint failed: {exc}")

    def run_project(self, cancel_checker=None) -> ToolResult:
        try:
            detected = self._detect_entrypoint()
            if not detected:
                return ToolResult(
                    False,
                    "run_project: no known entrypoint found (main.py / app.py / package.json frontend app / package.json+server.js / package.json+index.js / index.html / public/index.html / main.cpp).",
                )

            entry_rel = detected["path"]
            entry_type = detected["type"]
            entry_full = os.path.join(self.project_dir, entry_rel)
            exe_path = os.path.join(self.project_dir, "app.exe")

            if entry_type == "python_main":
                ok, out, err = self._run_subprocess(["python", entry_full], cancel_checker=cancel_checker, timeout_sec=180)
                exit_code = 0 if ok else 1
                if err == "Cancelled":
                    return ToolResult(
                        False,
                        "run_project cancelled by user.",
                        {
                            "stdout": out[-8000:],
                            "stderr": "",
                            "exit_code": exit_code,
                            "entrypoint": entry_rel,
                            "entrypoint_type": entry_type,
                        },
                    )
                return ToolResult(
                    ok,
                    f"Ran python entrypoint {entry_rel} (exit={exit_code}).",
                    {
                        "stdout": out[-8000:],
                        "stderr": err[-8000:],
                        "exit_code": exit_code,
                        "entrypoint": entry_rel,
                        "entrypoint_type": entry_type,
                        "path": entry_rel,
                    },
                )

            if entry_type == "python_app":
                ok, out, err = self._run_subprocess(["python", "-m", "py_compile", entry_full], cancel_checker=cancel_checker, timeout_sec=90)
                exit_code = 0 if ok else 1
                return ToolResult(
                    ok,
                    f"Validated python entrypoint {entry_rel} with py_compile (exit={exit_code}).",
                    {
                        "stdout": out[-8000:],
                        "stderr": err[-8000:],
                        "exit_code": exit_code,
                        "entrypoint": entry_rel,
                        "entrypoint_type": entry_type,
                        "path": entry_rel,
                    },
                )

            if entry_type == "node":
                if shutil.which("node"):
                    ok, out, err = self._run_subprocess(["node", "--check", entry_full], cancel_checker=cancel_checker, timeout_sec=90)
                    exit_code = 0 if ok else 1
                    return ToolResult(
                        ok,
                        f"Validated node entrypoint {entry_rel} (exit={exit_code}).",
                        {
                            "stdout": out[-8000:],
                            "stderr": err[-8000:],
                            "exit_code": exit_code,
                            "entrypoint": entry_rel,
                            "entrypoint_type": entry_type,
                            "path": entry_rel,
                        },
                    )
                return ToolResult(
                    True,
                    f"Node entrypoint detected at {entry_rel}, but node runtime is unavailable; skipped execution.",
                    {
                        "stdout": "",
                        "stderr": "",
                        "exit_code": 0,
                        "entrypoint": entry_rel,
                        "entrypoint_type": entry_type,
                        "path": entry_rel,
                    },
                )

            if entry_type == "node_package":
                try:
                    with open(entry_full, "r", encoding="utf-8", errors="replace") as handle:
                        package_data = json.load(handle)
                except Exception as exc:
                    return ToolResult(
                        False,
                        f"Invalid package.json entrypoint {entry_rel}: {exc}",
                        {"entrypoint": entry_rel, "entrypoint_type": entry_type, "path": entry_rel, "exit_code": 1},
                    )

                scripts = package_data.get("scripts", {}) if isinstance(package_data, dict) else {}
                suggested = "npm run dev" if "dev" in scripts else "npm start" if "start" in scripts else "npm install"
                return ToolResult(
                    True,
                    f"Validated frontend package entrypoint {entry_rel}. Suggested run command: {suggested}.",
                    {
                        "stdout": "",
                        "stderr": "",
                        "exit_code": 0,
                        "entrypoint": entry_rel,
                        "entrypoint_type": entry_type,
                        "path": entry_rel,
                        "run_command": suggested,
                    },
                )

            if entry_type == "web":
                return ToolResult(
                    True,
                    f"HTML entrypoint exists at {entry_rel}.",
                    {"path": entry_rel, "entrypoint": entry_rel, "entrypoint_type": entry_type, "exit_code": 0},
                )

            if entry_type == "cpp":
                ok_compile, out_compile, err_compile = self._run_subprocess(
                    ["g++", entry_full, "-o", exe_path], cancel_checker=cancel_checker, timeout_sec=180
                )
                if not ok_compile:
                    return ToolResult(
                        False,
                        f"C++ compile failed for {entry_rel}.",
                        {
                            "stdout": out_compile[-8000:],
                            "stderr": err_compile[-8000:],
                            "exit_code": 1,
                            "entrypoint": entry_rel,
                            "entrypoint_type": entry_type,
                        },
                    )

                ok_run, out_run, err_run = self._run_subprocess([exe_path], cancel_checker=cancel_checker, timeout_sec=120)
                return ToolResult(
                    ok_run,
                    f"Ran compiled executable from {entry_rel} (exit={0 if ok_run else 1}).",
                    {
                        "stdout": out_run[-8000:],
                        "stderr": err_run[-8000:],
                        "exit_code": 0 if ok_run else 1,
                        "entrypoint": entry_rel,
                        "entrypoint_type": entry_type,
                        "path": entry_rel,
                    },
                )

            return ToolResult(
                False,
                f"run_project: unsupported detected entrypoint {entry_rel} ({entry_type}).",
                {"entrypoint": entry_rel, "entrypoint_type": entry_type},
            )
        except Exception as exc:
            self.logger.exception("run_project failed")
            return ToolResult(False, f"run_project failed: {exc}")

    def run_tests(self, cancel_checker=None) -> ToolResult:
        try:
            use_pytest = False
            try:
                import pytest  # noqa: F401
                use_pytest = True
            except Exception:
                use_pytest = False

            cmd = ["python", "-m", "pytest", "-q"] if use_pytest else ["python", "-m", "unittest", "discover", "-v"]
            ok, out, err = self._run_subprocess(cmd, cancel_checker=cancel_checker, timeout_sec=300)
            if err == "Cancelled":
                return ToolResult(False, "run_tests cancelled by user.", {"stdout": out[-12000:], "stderr": "", "exit_code": 1})
            if use_pytest and not ok:
                combined = f"{out}\n{err}".lower()
                if "no tests ran" in combined or "collected 0 items" in combined:
                    return ToolResult(
                        True,
                        "No tests discovered; treating as pass for smoke validation.",
                        {"stdout": out[-12000:], "stderr": err[-12000:], "exit_code": 5, "no_tests": True},
                    )
            return ToolResult(ok, f"Ran tests via {'pytest' if use_pytest else 'unittest'} (exit={0 if ok else 1}).", {"stdout": out[-12000:], "stderr": err[-12000:], "exit_code": 0 if ok else 1})
        except Exception as exc:
            self.logger.exception("run_tests failed")
            return ToolResult(False, f"run_tests failed: {exc}")

