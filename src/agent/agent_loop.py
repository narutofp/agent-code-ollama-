from __future__ import annotations

import asyncio
import json
import os
import re
import hashlib
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

from src.app_logging import get_logger
from src.agent.state import AgentState, ToolCall
from src.agent.tools import AgentTools, ToolResult

try:
    from config.settings import AUTO_SCAFFOLD_ENABLED, MODEL_DECIDES_FILES, TEMPLATE_ENFORCEMENT
except Exception:
    AUTO_SCAFFOLD_ENABLED = False
    MODEL_DECIDES_FILES = True
    TEMPLATE_ENFORCEMENT = False


class AgentFormatError(Exception):
    pass


MAX_UNIQUE_READS_PER_TASK = 12
MAX_OBS_CONTENT_CHARS = 12_000
MAX_CONVERSATION_MESSAGES = 6
SCAN_LIMIT = 3

# Per-file edit-strategy escalation thresholds
MAX_PATCH_FAILURES_PER_FILE = 2
MAX_REPLACE_IN_FILE_FAILURES_PER_FILE = 2
MAX_REPLACE_FILE_ATTEMPTS_PER_FILE = 2
MAX_STRUCTURED_EDIT_FAILURES_PER_FILE = 2
MAX_TOTAL_EDIT_ATTEMPTS = 24
MAX_VALIDATION_FAILURES_PER_FILE = 2
MAX_TOTAL_RETRIES = 5
MAX_VISIBILITY_FIX_ATTEMPTS = 2
MAX_SCAFFOLD_RETRIES = 2
LOCAL_SAFE_FILE_RETRIES = 2

# Context/token optimization
MAX_CONTEXT_FILES_PER_STEP = 8
MIN_CONTEXT_FILES_PER_STEP = 3
MAX_CONTEXT_TOKENS_PER_REQUEST = 12_000
MAX_FILE_TOKENS_IN_OBSERVATION = 2_400
MAX_HISTORY_SUMMARY_CHARS = 1_200
CHAR_PER_TOKEN_EST = 4

# Edit-capable tools (tools that mutate the project tree)
WRITE_TOOLS = {
    "structured_edit",
    "apply_patch",
    "create_file",
    "write_file",
    "delete_file",
    "replace_in_file",
    "replace_file_safely",
}


def _detect_model_capability(model_name: str) -> str:
    raw = str(model_name or "").strip().lower()
    if not raw:
        return "unknown"

    cloud_markers = ("gpt-", "gemini", "openai", "cloud", "o3", "o4")
    if any(marker in raw for marker in cloud_markers):
        return "cloud_strong"

    size_match = re.search(r"(\d+(?:\.\d+)?)\s*b", raw)
    if size_match:
        try:
            size = float(size_match.group(1))
            if size <= 8:
                return "local_weak"
            if size <= 34:
                return "local_medium"
            return "local_strong"
        except Exception:
            pass

    weak_markers = ("tiny", "mini", "small", "1b", "2b", "3b", "4b", "7b", "8b")
    if any(marker in raw for marker in weak_markers):
        return "local_weak"

    medium_markers = ("13b", "14b", "15b", "16b", "20b", "32b")
    if any(marker in raw for marker in medium_markers):
        return "local_medium"

    return "local_medium"


def _is_local_safe_mode(capability: str) -> bool:
    return str(capability or "").lower() == "local_weak"


EFFORT_MODE_CONFIGS: Dict[str, Dict[str, int]] = {
    "economy": {
        "max_unique_reads": 6,
        "max_context_files": 3,
        "max_context_tokens": 6000,
        "max_file_tokens": 1200,
        "max_conversation_messages": 4,
        "max_steps": 20,
    },
    "balanced": {
        "max_unique_reads": 12,
        "max_context_files": 8,
        "max_context_tokens": 12000,
        "max_file_tokens": 2400,
        "max_conversation_messages": 6,
        "max_steps": 30,
    },
    "pro": {
        "max_unique_reads": 20,
        "max_context_files": 14,
        "max_context_tokens": 22000,
        "max_file_tokens": 5000,
        "max_conversation_messages": 10,
        "max_steps": 42,
    },
}


def _estimate_task_complexity(goal: str) -> str:
    g = str(goal or "").lower()
    score = 0
    if len(g) > 220:
        score += 2
    if len(g) > 420:
        score += 2
    complex_terms = [
        "refactor",
        "architecture",
        "multi-file",
        "migration",
        "redesign",
        "integrate",
        "deterministic",
        "production",
        "agent",
    ]
    for term in complex_terms:
        if term in g:
            score += 1
    if score >= 5:
        return "high"
    if score >= 2:
        return "medium"
    return "low"


def _extract_section(text: str, header: str, next_headers: List[str]) -> str:
    start = text.find(header)
    if start < 0:
        return ""
    start += len(header)
    end = len(text)
    for nh in next_headers:
        idx = text.find(nh, start)
        if idx >= 0:
            end = min(end, idx)
    return text[start:end].strip()


def _norm_rel(path: str) -> str:
    return os.path.normpath(str(path or "")).replace("\\", "/")


def _truncate_text(text: str, max_chars: int) -> str:
    t = str(text or "")
    if len(t) <= max_chars:
        return t
    return t[:max_chars]


def _estimate_tokens(text: str) -> int:
    return max(1, int((len(str(text or "")) + CHAR_PER_TOKEN_EST - 1) / CHAR_PER_TOKEN_EST))


def _extract_keywords(goal: str) -> List[str]:
    if not goal:
        return []
    words = re.findall(r"[A-Za-z_][A-Za-z0-9_]{2,}", goal.lower())
    seen = set()
    out = []
    for w in words:
        if w in seen:
            continue
        seen.add(w)
        out.append(w)
        if len(out) >= 40:
            break
    return out


def _extract_import_related_paths(path: str, content: str, project_structure: List[str]) -> List[str]:
    if not content:
        return []
    rel = _norm_rel(path)
    base_dir = os.path.dirname(rel)
    project_set = {_norm_rel(p) for p in (project_structure or [])}
    candidates: List[str] = []

    for line in str(content).splitlines():
        line = line.strip()
        if not line:
            continue
        m = re.match(r"^\s*from\s+([A-Za-z0-9_\.]+)\s+import\s+", line)
        if not m:
            m = re.match(r"^\s*import\s+([A-Za-z0-9_\.]+)", line)
        if not m:
            m = re.match(r'^\s*import\s+.*from\s+[\'"]([^\'"]+)[\'"]', line)
        if not m:
            continue
        raw = m.group(1).strip().replace(".", "/")
        if raw.startswith("/"):
            raw = raw[1:]
        probes = []
        if raw.startswith("./") or raw.startswith("../"):
            probes.append(_norm_rel(os.path.join(base_dir, raw)))
        else:
            probes.append(_norm_rel(raw))
            probes.append(_norm_rel(os.path.join(base_dir, raw)))
        for probe in probes:
            for ext in (".py", ".js", ".ts", ".tsx", ".jsx", ".json", ".html", ".css"):
                cand = _norm_rel(probe + ext) if not probe.endswith(ext) else probe
                if cand in project_set and cand not in candidates:
                    candidates.append(cand)
            idx = _norm_rel(os.path.join(probe, "index.py"))
            if idx in project_set and idx not in candidates:
                candidates.append(idx)
    return candidates[:12]


def _summarize_file_structure(path: str, content: str, max_lines: int = 30) -> str:
    text = str(content or "")
    lines = text.splitlines()
    fn_headers = []
    cls_headers = []
    key_lines = []
    for ln in lines:
        stripped = ln.strip()
        if re.match(r"^(def|async def|function)\s+[A-Za-z_]\w*", stripped):
            fn_headers.append(stripped[:120])
        elif re.match(r"^class\s+[A-Za-z_]\w*", stripped):
            cls_headers.append(stripped[:120])
        elif stripped.startswith(("import ", "from ", "export ", "const ", "let ", "var ")):
            key_lines.append(stripped[:120])

    sections: List[str] = [f"File: {path}"]
    if cls_headers:
        sections.append("Classes:")
        sections.extend([f"- {h}" for h in cls_headers[:12]])
    if fn_headers:
        sections.append("Functions:")
        sections.extend([f"- {h}" for h in fn_headers[:20]])
    if key_lines:
        sections.append("Key Lines:")
        sections.extend([f"- {h}" for h in key_lines[:max(6, max_lines // 3)]])
    if len(sections) <= 1:
        preview = "\n".join(lines[:max_lines])
        if len(lines) > max_lines:
            preview += f"\n... ({len(lines)-max_lines} more lines)"
        sections.append(preview)
    return "\n".join(sections)


def _choose_relevant_files(state: AgentState, goal: str, max_files: int = MAX_CONTEXT_FILES_PER_STEP) -> List[str]:
    files = [_norm_rel(p) for p in (state.project_structure or [])]
    if not files:
        return []
    keywords = _extract_keywords(goal)
    score_map: Dict[str, float] = {}
    selected = {_norm_rel(p) for p in (state.selected_files or []) if str(p).strip()}
    changed = {_norm_rel(p) for p in (state.changed_files or [])}
    reads = {_norm_rel(p) for p in (state.read_once_paths or [])}
    imports = {_norm_rel(p) for p in (state.import_related_paths or set())}

    for rel in files:
        sc = 0.0
        base = os.path.basename(rel).lower()
        if rel in selected:
            sc += 8.0
        if rel in changed:
            sc += 6.0
        if rel in reads:
            sc += 4.5
        if rel in imports:
            sc += 4.0
        for kw in keywords:
            if kw in base:
                sc += 3.0
            elif kw in rel.lower():
                sc += 1.2
        if rel.endswith((".json", ".toml", ".yaml", ".yml", ".ini")):
            sc += 0.8
        if sc > 0:
            score_map[rel] = sc

    ranked = [p for p, _ in sorted(score_map.items(), key=lambda kv: kv[1], reverse=True)]
    if len(ranked) < MIN_CONTEXT_FILES_PER_STEP:
        fallback = files[: MIN_CONTEXT_FILES_PER_STEP]
        for p in fallback:
            if p not in ranked:
                ranked.append(p)
    return ranked[:max_files]


def _digest_payload(payload: Dict[str, Any]) -> str:
    try:
        data = json.dumps(payload, ensure_ascii=False, sort_keys=True)
    except Exception:
        data = str(payload)
    return hashlib.sha256(data.encode("utf-8", errors="ignore")).hexdigest()


def _emit_event(progress_callback, event: str, **payload):
    if not progress_callback:
        return
    data = {"event": event}
    data.setdefault("timestamp", datetime.now().strftime("%H:%M:%S"))
    if payload:
        data.update(payload)
    try:
        progress_callback(data)
    except Exception:
        pass


def _tool_action(tool_name: str) -> str:
    mapping = {
        "list_files": "SCAN",
        "read_file": "READ",
        "get_project_symbols": "ANALYZE",
        "analyze_file_structure": "ANALYZE",
        "choose_hybrid_edit_strategy": "PLAN",
        "search_code": "ANALYZE",
        "structured_edit": "EDIT",
        "apply_patch": "EDIT",
        "create_file": "CREATE",
        "write_file": "EDIT",
        "delete_file": "DELETE",
        "replace_in_file": "EDIT",
        "replace_file_safely": "FALLBACK_EDIT",
        "run_project": "RUN",
        "run_tests": "TEST",
    }
    return mapping.get(tool_name, "STEP")


def _tool_status(tool_name: str) -> Optional[str]:
    mapping = {
        "list_files": "Scanning Files",
        "read_file": "Scanning Files",
        "get_project_symbols": "Thinking",
        "analyze_file_structure": "Thinking",
        "choose_hybrid_edit_strategy": "Thinking",
        "search_code": "Thinking",
        "structured_edit": "Editing Code",
        "apply_patch": "Editing Code",
        "create_file": "Editing Code",
        "write_file": "Editing Code",
        "delete_file": "Editing Code",
        "replace_in_file": "Editing Code",
        "replace_file_safely": "Editing Code",
        "run_project": "Testing",
        "run_tests": "Testing",
    }
    return mapping.get(tool_name)


def _diff_preview_stats(diff_text: str, max_lines: int = 12) -> Tuple[int, int, str]:
    added = 0
    removed = 0
    preview_lines: List[str] = []
    for raw in str(diff_text or "").splitlines():
        if raw.startswith("+++") or raw.startswith("---"):
            continue
        if raw.startswith("@@"):
            if len(preview_lines) < max_lines:
                preview_lines.append(raw)
            continue
        if raw.startswith("+"):
            added += 1
        elif raw.startswith("-"):
            removed += 1
        if len(preview_lines) < max_lines and (raw.startswith("+") or raw.startswith("-") or raw.startswith(" ")):
            preview_lines.append(raw)
    return added, removed, "\n".join(preview_lines)


def _preview_from_content(content: str, max_lines: int = 12) -> Tuple[int, int, str]:
    lines = str(content or "").splitlines()
    preview = "\n".join([f"+{line}" for line in lines[:max_lines]])
    return len(lines), 0, preview


def _compact_tool_data(tool_name: str, data: Dict[str, Any]) -> Dict[str, Any]:
    if not isinstance(data, dict):
        return {}

    if tool_name == "list_files":
        files = data.get("files") or []
        preview = files[:80]
        return {
            "cached": bool(data.get("cached", False)),
            "count": len(files),
            "files_preview": preview,
            "truncated": len(files) > len(preview),
        }

    if tool_name == "read_file":
        result = {
            "path": data.get("path"),
            "cached": bool(data.get("cached", False)),
            "duplicate_skipped": bool(data.get("duplicate_skipped", False)),
            "truncated": bool(data.get("truncated", False)),
            "size": data.get("size"),
            "mtime": data.get("mtime"),
            "sha256": data.get("sha256"),
        }

        if not result["cached"] and not result["duplicate_skipped"]:
            content = _truncate_text(str(data.get("content", "")), MAX_OBS_CONTENT_CHARS)
            result["content"] = content
            result["content_truncated"] = len(str(data.get("content", ""))) > len(content)

        return result

    if tool_name == "search_code":
        matches = data.get("matches") or []
        compact_matches = []
        for match in matches[:20]:
            if not isinstance(match, dict):
                continue
            compact_matches.append(
                {
                    "path": match.get("path"),
                    "line": match.get("line"),
                    "text": _truncate_text(str(match.get("text", "")), 220),
                }
            )

        return {
            "matches": compact_matches,
            "returned": len(compact_matches),
            "truncated": bool(data.get("truncated", False)) or len(matches) > len(compact_matches),
        }

    if tool_name == "analyze_file_structure":
        structure = data.get("structure") if isinstance(data.get("structure"), dict) else {}
        keys = []
        for k in ("language", "parser_backend", "type", "lines", "size", "classes", "functions", "imports", "json_keys", "selectors", "sections", "blocks"):
            if k in structure:
                keys.append(k)
        compact_structure = {k: structure.get(k) for k in keys}
        # Keep nested lists compact.
        for k in ("classes", "functions", "imports", "json_keys", "selectors", "sections", "blocks"):
            if isinstance(compact_structure.get(k), list):
                compact_structure[k] = compact_structure[k][:30]
        return {
            "path": data.get("path"),
            "cached": bool(data.get("cached", False)),
            "structure_found": bool(data.get("structure_found", True)),
            "language": data.get("language"),
            "parser_backend": data.get("parser_backend"),
            "structure": compact_structure,
        }

    if tool_name == "get_project_symbols":
        files = data.get("files") if isinstance(data.get("files"), dict) else {}
        compact = {}
        for rel, meta in list(files.items())[:20]:
            if not isinstance(meta, dict):
                continue
            compact[rel] = {
                "language": meta.get("language"),
                "functions": (meta.get("functions") or [])[:12],
                "classes": (meta.get("classes") or [])[:12],
                "dependencies": (meta.get("dependencies") or [])[:12],
            }
        return {
            "count": int(data.get("count", len(files)) or 0),
            "path": data.get("path"),
            "symbols": data.get("symbols"),
            "files": compact,
        }

    if tool_name == "structured_edit":
        ops = data.get("operations_executed") or []
        verification = data.get("verification") if isinstance(data.get("verification"), dict) else {}
        return {
            "path": data.get("path"),
            "operation_count": int(data.get("operation_count", len(ops)) or 0),
            "operations_executed": ops[:20],
            "verification_ok": bool(verification.get("ok", False)),
            "verification": _truncate_text(json.dumps(verification, ensure_ascii=False), 1200),
            "fallback_used": bool(data.get("fallback_used", False)),
            "fallback_source": data.get("fallback_source"),
            "lines_added": data.get("lines_added"),
            "lines_removed": data.get("lines_removed"),
            "diff_preview": _truncate_text(str(data.get("diff_preview", "")), 1800),
        }

    if tool_name in {"run_project", "run_tests"}:
        return {
            "exit_code": data.get("exit_code"),
            "stdout": _truncate_text(str(data.get("stdout", "")), 2000),
            "stderr": _truncate_text(str(data.get("stderr", "")), 2000),
            "path": data.get("path"),
            "entrypoint": data.get("entrypoint"),
            "entrypoint_type": data.get("entrypoint_type"),
        }

    compact: Dict[str, Any] = {}
    for key, value in data.items():
        if isinstance(value, str):
            compact[key] = _truncate_text(value, 400)
        elif isinstance(value, list):
            compact[key] = value[:40]
        else:
            compact[key] = value
    return compact


def _is_analysis_loop(state: AgentState) -> bool:
    tail = [call.name for call in state.tool_history[-8:]]
    if len(tail) < 8:
        return False
    if any(name in WRITE_TOOLS for name in tail):
        return False
    return all(name in {"list_files", "read_file", "get_project_symbols", "analyze_file_structure", "choose_hybrid_edit_strategy", "search_code"} for name in tail)


def _edit_strategy_hint(state: AgentState, path: Optional[str]) -> Optional[str]:
    """Suggest the next edit strategy for `path` based on past failures."""
    if not path:
        return None
    p = _norm_rel(path)
    mem = _ensure_edit_memory(state, p)
    pf = max(int(mem.get("apply_patch", 0) or 0), int(state.patch_failures.get(p, 0) or 0))
    rf = max(int(mem.get("replace_in_file", 0) or 0), int(state.replace_in_file_failures.get(p, 0) or 0))
    rfa = max(int(mem.get("replace_file_safely", 0) or 0), int(state.replace_file_attempts.get(p, 0) or 0))
    sf = max(int(mem.get("structured_edit", 0) or 0), int(state.structured_edit_failures.get(p, 0) or 0))
    if sf < MAX_STRUCTURED_EDIT_FAILURES_PER_FILE and (
        (0 < pf < MAX_PATCH_FAILURES_PER_FILE)
        or (0 < rf < MAX_REPLACE_IN_FILE_FAILURES_PER_FILE)
    ):
        return (
            f"STRATEGY_HINT: fragile text patching detected on '{p}'. "
            "Run analyze_file_structure(path), then use structured_edit with compact operations JSON."
        )
    if pf >= MAX_PATCH_FAILURES_PER_FILE and rf < MAX_REPLACE_IN_FILE_FAILURES_PER_FILE:
        return (
            f"STRATEGY_HINT: apply_patch has failed {pf} times on '{p}'. "
            "Switch to replace_in_file with a unique anchor block (find/replace) before patching again."
        )
    if (pf >= MAX_PATCH_FAILURES_PER_FILE
            and rf >= MAX_REPLACE_IN_FILE_FAILURES_PER_FILE
            and rfa < MAX_REPLACE_FILE_ATTEMPTS_PER_FILE):
        return (
            f"STRATEGY_HINT: targeted edits keep failing on '{p}'. "
            "Use replace_file_safely with the full updated file content. "
            "Pass expected_sha256 from the most recent read_file to avoid clobbering concurrent edits."
        )
    return None


def _ensure_edit_memory(state: AgentState, path: str) -> Dict[str, Any]:
    p = _norm_rel(path)
    bucket = state.edit_failures.get(p)
    if isinstance(bucket, dict):
        bucket.setdefault("structured_edit", 0)
        bucket.setdefault("replace_in_file", 0)
        bucket.setdefault("apply_patch", 0)
        bucket.setdefault("replace_file_safely", 0)
        bucket.setdefault("last_error", "")
        bucket.setdefault("fallback_used", False)
        return bucket
    bucket = {
        "structured_edit": 0,
        "replace_in_file": 0,
        "apply_patch": 0,
        "replace_file_safely": 0,
        "last_error": "",
        "fallback_used": False,
    }
    state.edit_failures[p] = bucket
    return bucket


def _record_edit_failure(state: AgentState, path: str, method: str, error: str):
    p = _norm_rel(path)
    mem = _ensure_edit_memory(state, p)
    mem[method] = int(mem.get(method, 0) or 0) + 1
    mem["last_error"] = str(error or "")
    if method == "apply_patch":
        state.patch_failures[p] = state.patch_failures.get(p, 0) + 1
    elif method == "replace_in_file":
        state.replace_in_file_failures[p] = state.replace_in_file_failures.get(p, 0) + 1
    elif method == "replace_file_safely":
        state.replace_file_attempts[p] = state.replace_file_attempts.get(p, 0) + 1
    elif method == "structured_edit":
        state.structured_edit_failures[p] = state.structured_edit_failures.get(p, 0) + 1


def _record_edit_success(state: AgentState, path: str, method: str, *, fallback_used: bool = False):
    p = _norm_rel(path)
    mem = _ensure_edit_memory(state, p)
    mem[method] = int(mem.get(method, 0) or 0)
    if fallback_used:
        mem["fallback_used"] = True
    mem["last_error"] = ""


def _is_method_banned(state: AgentState, path: str, method: str) -> bool:
    p = _norm_rel(path)
    mem = _ensure_edit_memory(state, p)
    legacy = 0
    if method == "apply_patch":
        legacy = int(state.patch_failures.get(p, 0) or 0)
    elif method == "replace_in_file":
        legacy = int(state.replace_in_file_failures.get(p, 0) or 0)
    elif method == "replace_file_safely":
        legacy = int(state.replace_file_attempts.get(p, 0) or 0)
    elif method == "structured_edit":
        legacy = int(state.structured_edit_failures.get(p, 0) or 0)
    count = max(int(mem.get(method, 0) or 0), legacy)
    if method == "apply_patch":
        return count >= MAX_PATCH_FAILURES_PER_FILE
    if method == "replace_in_file":
        return count >= MAX_REPLACE_IN_FILE_FAILURES_PER_FILE
    if method == "replace_file_safely":
        return count >= MAX_REPLACE_FILE_ATTEMPTS_PER_FILE
    if method == "structured_edit":
        return count >= MAX_STRUCTURED_EDIT_FAILURES_PER_FILE
    return False


def _prune_messages(messages: List[Dict[str, str]], keep_recent: int = MAX_CONVERSATION_MESSAGES) -> List[Dict[str, str]]:
    if len(messages) <= keep_recent + 1:
        return messages
    head = messages[:1]
    tail = messages[-keep_recent:]
    return head + tail


def parse_agent_reply(text: str) -> Dict[str, Any]:
    if not text or not str(text).strip():
        raise AgentFormatError("empty model reply")
    t = str(text).strip()

    if "FINAL_ANSWER:" in t:
        idx = t.find("FINAL_ANSWER:")
        final = t[idx + len("FINAL_ANSWER:") :].strip()
        if not final:
            raise AgentFormatError("FINAL_ANSWER is empty")
        return {"type": "final", "final": final}

    thought = _extract_section(t, "THOUGHT:", ["ACTION:", "FINAL_ANSWER:"])
    action = _extract_section(t, "ACTION:", ["ARGS:", "FINAL_ANSWER:"])
    args_text = _extract_section(t, "ARGS:", ["FINAL_ANSWER:"])

    if thought and action:
        action = action.strip()
        if args_text:
            try:
                args = json.loads(args_text)
            except Exception as e:
                raise AgentFormatError(f"ARGS must be valid JSON object: {e}")
            if not isinstance(args, dict):
                raise AgentFormatError("ARGS must be a JSON object")
        else:
            args = {}
        return {"type": "action", "thought": thought, "tool": action, "args": args}

    raise AgentFormatError("reply does not follow required format")



def _goal_requires_changes(goal: str) -> bool:
    g = (goal or "").lower()
    hints = [
        "edit",
        "modify",
        "change",
        "update",
        "add",
        "insert",
        "append",
        "fix",
        "create",
        "build",
        "implement",
        "refactor",
        "patch",
        "project",
        "تعديل",
        "اصلح",
        "إصلاح",
        "حل",
        "انشاء",
        "إنشاء",
        "إضافة",
        "تحديث",
        "تغيير",
        "مشروع",
        "غير",
        "عدّل",
    ]
    return any(h in g for h in hints)


def _goal_explicitly_allows_new_files(goal: str) -> bool:
    g = (goal or "").lower()
    allow_hints = [
        "new file",
        "create file",
        "from scratch",
        "new project",
        "scaffold",
        "Ù…Ù„Ù Ø¬Ø¯ÙŠØ¯",
        "Ø§Ù†Ø´Ø§Ø¡ Ù…Ù„Ù",
        "Ø¥Ù†Ø´Ø§Ø¡ Ù…Ù„Ù",
        "Ù…Ø´Ø±ÙˆØ¹ Ø¬Ø¯ÙŠØ¯",
        "Ù…Ù† Ø§Ù„ØµÙØ±",
    ]
    return any(h in g for h in allow_hints)


WEB_TEMPLATE_NAMES = {"html_static_site", "simple_web_app", "react_app", "nextjs_app"}
PYTHON_TEMPLATE_NAMES = {"python_cli_app", "pyqt5_desktop_app", "flask_app"}


def _project_type_for_template(template_name: str, required_files: Optional[List[str]] = None, entrypoint: str = "") -> str:
    name = str(template_name or "").strip().lower()
    if name in WEB_TEMPLATE_NAMES:
        return "web"
    if name in PYTHON_TEMPLATE_NAMES:
        return "python"
    files = {_norm_rel(p) for p in (required_files or [])}
    if any(p.endswith((".html", ".jsx", ".tsx", ".css", ".js")) for p in files):
        return "web"
    if str(entrypoint or "").endswith(".html"):
        return "web"
    return "python"


def _infer_project_creation_requirements(goal: str) -> Tuple[str, List[str]]:
    g = (goal or "").lower()
    if any(h in g for h in ("next.js", "nextjs", "next js")):
        return "web", ["package.json", "app/page.tsx", "next.config.js"]
    if any(h in g for h in ("react", "vite", "jsx", "تطبيق react", "ريآكت", "رياكت")):
        return "web", ["package.json", "src/App.jsx", "src/main.jsx"]
    web_hints = [
        "web",
        "web app",
        "html",
        "css",
        "javascript",
        "frontend",
        "website",
        "landing page",
        "landing",
        "dashboard",
        "ui",
        "موقع",
        "موقع إلكتروني",
        "موقع الكتروني",
        "صفحة ويب",
        "صفحه ويب",
        "لوحة تحكم",
        "لوحه تحكم",
        "واجهة",
        "واجهه",
        "ØµÙØ­Ø©",
        "ÙˆØ§Ø¬Ù‡Ø©",
        "Ù…ÙˆÙ‚Ø¹",
    ]
    python_hints = [
        "python",
        "flask",
        "fastapi",
        "django",
        ".py",
        "Ø¨Ø§ÙŠØ«ÙˆÙ†",
    ]
    if any(h in g for h in web_hints):
        return "web", ["index.html"]
    if any(h in g for h in python_hints):
        return "python", ["main.py"]
    return "python", ["main.py"]


def _required_aliases(rel_path: str) -> List[str]:
    rel = _norm_rel(rel_path)
    alias_map = {
        "index.html": ["index.html", "public/index.html"],
        "style.css": ["style.css", "public/style.css", "public/styles.css", "static/style.css"],
        "script.js": ["script.js", "public/script.js", "public/app.js", "static/script.js"],
        "main.py": ["main.py", "app.py"],
    }
    return [_norm_rel(p) for p in alias_map.get(rel, [rel])]


def _missing_required_files(project_files: List[str], required_files: List[str]) -> List[str]:
    existing = {_norm_rel(p) for p in (project_files or [])}
    missing: List[str] = []
    for required in (required_files or []):
        aliases = _required_aliases(required)
        if not any(alias in existing for alias in aliases):
            missing.append(_norm_rel(required))
    return missing


def _detect_template_and_requirements(goal: str) -> Tuple[str, List[str], str]:
    from src.project_builder import detect_template_from_goal, get_template

    template_name = detect_template_from_goal(goal)
    template = get_template(template_name)
    if template:
        project_type = _project_type_for_template(template_name, template.required_files, template.entrypoint)
        return template_name, list(template.required_files), project_type
    project_type, required = _infer_project_creation_requirements(goal)
    return "python_cli_app", list(required), project_type


def _find_entrypoint_in_structure(project_files: List[str]) -> Tuple[Optional[str], Optional[str]]:
    existing = {_norm_rel(p) for p in (project_files or [])}
    if "package.json" in existing and any(
        marker in existing
        for marker in ("src/App.jsx", "src/App.tsx", "src/main.jsx", "src/main.tsx", "app/page.tsx", "app/page.jsx")
    ):
        return "package.json", "node_package"
    candidates = [
        ("main.py", "python_main"),
        ("app.py", "python_app"),
        ("server.js", "node"),
        ("index.js", "node"),
        ("index.html", "web"),
        ("public/index.html", "web"),
    ]
    for rel, typ in candidates:
        if rel in existing:
            return rel, typ
    return None, None


def _detect_project_mode(goal: str, project_files: List[str]) -> Tuple[str, str, List[str], str]:
    template_name, required, project_type = _detect_template_and_requirements(goal)
    file_count = len(project_files or [])
    entrypoint, _ = _find_entrypoint_in_structure(project_files)
    edit_intent = _goal_requires_changes(goal) and not _goal_explicitly_allows_new_files(goal)
    if file_count == 0:
        return "create", template_name, required, project_type

    if entrypoint and edit_intent:
        return "edit", template_name, required, project_type

    missing = _missing_required_files(project_files, required)
    if missing:
        return "create", template_name, required, project_type

    if entrypoint:
        return "edit", template_name, required, project_type
    return "create", template_name, required, project_type


def _goal_requests_visible_web_change(goal: str) -> bool:
    g = str(goal or "").lower()
    hints = [
        "add",
        "section",
        "homepage",
        "home page",
        "landing",
        "ui",
        "visible",
        "design",
        "layout",
        "ÙˆØ§Ø¬Ù‡Ø©",
        "Ù‚Ø³Ù…",
        "ØµÙØ­Ø©",
        "Ø§Ù„Ø±Ø¦ÙŠØ³ÙŠØ©",
        "Ø¸Ø§Ù‡Ø±",
        "ÙƒÙˆØ±Ø³",
    ]
    return any(h in g for h in hints)


def _extract_requested_outcomes(goal: str) -> List[str]:
    text = str(goal or "")
    out: List[str] = []
    seen = set()
    for pattern in [r'"([^"\n]{2,120})"', r"'([^'\n]{2,120})'"]:
        for m in re.finditer(pattern, text):
            token = m.group(1).strip()
            key = token.lower()
            if token and key not in seen:
                out.append(token)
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
    if "ÙƒÙˆØ±Ø³" in text and "ÙƒÙˆØ±Ø³" not in seen:
        out.append("ÙƒÙˆØ±Ø³")
        seen.add("ÙƒÙˆØ±Ø³")
    return out[:8]


AGENT_SYSTEM_PROMPT_BASE = """You are a tool-using coding agent operating on a local project directory.

You MUST follow this strict output format. Output ONLY one of:

THOUGHT:
<your internal reasoning in plain text>

ACTION:
tool_name

ARGS:
{ ...JSON object with arguments... }

OR:

FINAL_ANSWER:
<final explanation for the user in natural language>

Important formatting rules:
- NEVER output markdown code fences (no ```).
- NEVER output file blocks like '===file: ... ===endfile==='.
- ONLY output one block per response (either THOUGHT/ACTION/ARGS or FINAL_ANSWER).
- Keep ARGS strictly valid JSON (double quotes, no trailing commas).
- Do not mix explanation text with ACTION or ARGS.
- Do not put JSON inside THOUGHT.
- If using ACTION, ARGS must be the final block and must contain only one JSON object.

Available tools and signatures:
- list_files()
- read_file(path)
- get_project_symbols(path?)                      // read indexed symbols/dependencies from project_index.json
- analyze_file_structure(path)                   // extract deterministic structure summary before edits
- search_code(query)
- choose_hybrid_edit_strategy(path, desired_content?, operations?, patch_text?) // returns structured_operation|patch|safe_replace
- structured_edit(path, operations, expected_sha256?) // deterministic structured operations (preferred)
  supported operations:
  - {"operation":"insert_after","anchor_type":"section|div|main|form","anchor_name":"...","content":"..."}
  - {"operation":"insert_before","anchor_type":"section|div|main|form","anchor_name":"...","content":"..."}
  - {"operation":"replace_block","block_type":"function|class|section|div|main|form","block_name":"...","content":"..."}
  - {"operation":"append_to_file","content":"..."}
  - {"operation":"remove_block","anchor_type":"section|div|main|form","anchor_name":"..."}
  - {"operation":"update_json_key","key_path":"a.b.c","value": ...}
  - {"operation":"add_function","content":"..."}
  - {"operation":"replace_function","function_name":"...","content":"..."}
- apply_patch(path, diff?, operation?)             // unified diff OR anchor operation
  operation modes:
  - {"mode":"replace_text","find":"...","replace":"...","count":1}
  - {"mode":"replace_in_block","block_type":"function|class","name":"...","find":"...","replace":"..."}
  - {"mode":"insert_before","anchor":"...","insert":"..."}
  - {"mode":"insert_after","anchor":"...","insert":"..."}
  - {"mode":"append_end","append":"..."}
- replace_in_file(path, find, replace, count=1)    // anchor-based exact substring replace
- replace_file_safely(path, content, expected_sha256?) // full-file replacement with backup
- create_file(path, content)
- delete_file(path)
- run_project()
- run_tests()

Command execution policy:
- There is no general terminal/shell tool.
- Never request or invent shell commands.
- Never use cd, &&, ||, pipes, semicolons, output redirection, input redirection, cat/echo > file, here-docs, cmd.exe, PowerShell, bash, or sh.
- File creation/modification must use create_file, structured_edit, apply_patch, replace_in_file, or replace_file_safely.
- Validation must use run_project or run_tests only; AGNT will run them with workdir/cwd internally.
- If a task seems to require terminal redirection, split it into file-tool writes and a separate run_project/run_tests validation.

Editing strategy (deterministic):
1) READ the latest file before editing.
2) ANALYZE structure using analyze_file_structure(path).
3) Build a STRUCTURED EDIT PLAN (operations array), not raw patch text.
4) Build full desired file content internally.
5) Compare current vs desired:
   - if identical, emit NO_CHANGE and continue.
6) Edit method ladder:
   - call choose_hybrid_edit_strategy when uncertain,
   - prefer structured_edit for most changes,
   - use replace_in_file for tiny reliable anchor edits,
   - use apply_patch only for clean small diffs,
   - if anchor missing, patch fails, diff empty, or change is complex -> use replace_file_safely.
7) If apply_patch fails twice on a file, do not call apply_patch again for that file in this task.
8) If replace_in_file fails twice on a file, do not call replace_in_file again for that file in this task.
9) If structured_edit fails twice on a file, stop using structured_edit for that file in this task.
10) When a method is banned/fragile, switch to replace_file_safely with full updated content and expected_sha256.
11) Never edit backup/temp artifacts (*.bak, *.tmp, *.patch, *.diff) or blocked dirs (.git/.venv/node_modules/__pycache__/ .agnt_backups).

Project editing rules:
- If the project contains files, call list_files once, then read only required files before edits.
- Never read the same unchanged file repeatedly.
- Avoid analysis loops (list_files/read_file/search_code repeated without edits).
- write_file is disabled. Use structured_edit / apply_patch / replace_in_file / replace_file_safely.
- If PROJECT_CONVERSATION_MEMORY or PROJECT_CONTINUATION_CONTEXT is present, treat it as task memory.
- If the user asks to continue/complete/finish (e.g. "كمل", "اكمل", "continue", "complete"), continue the existing project files and prior requirements. Do not create a new unrelated minimal page.
- Before continuing an existing project, read the likely entrypoint/config files from PROJECT_STRUCTURE and inspect incomplete/problem files.
- If list_files returns 0 files, switch to PROJECT_CREATION_MODE and stop rescanning.
- PROJECT_CREATION_MODE is model-driven by default:
  - The model decides whether files are needed.
  - The model decides exact file names, extensions, and content.
  - AGNT must not invent index.html, main.py, README.md, style.css, script.js, or any template file.
  - Do not rely on template names as mandatory requirements unless the user explicitly asks for that template.
  - If files should be created, call create_file with the exact model-selected path/content.
  - If no file/tool action is needed, explain why in FINAL_ANSWER.
- In PROJECT_CREATION_MODE, create_file is allowed only when the model explicitly calls create_file.
- Scan limit: never call list_files more than 3 times per task.
- Workflow discipline:
  1) SCAN
  2) READ
  3) ANALYZE
  4) PLAN
  5) EDIT one file at a time
  6) VERIFY expected text exists and unwanted text is removed
  7) TEST/VALIDATE
  8) If validation fails, fix once and retest; if still failing, stop with clear error
- Timeline event semantics:
  - emit EDIT_METHOD_SELECTED before edit
  - emit STRUCTURE_FOUND after analyze_file_structure
  - emit OPERATION_EXECUTED for each structured operation when available
  - emit VERIFY_SUCCESS or VERIFY_FAILED after read-back checks
  - emit FALLBACK_USED when replace_file_safely is used after another method fails
- In FINAL_ANSWER summarize exactly which original files changed.
- Do not invent tools beyond the list above.
"""


def _build_system_prompt(*, model_capability: str, local_safe_mode: bool, effort_mode: str) -> str:
    capability_note = (
        f"\nModel capability profile: {model_capability}\n"
        f"LOCAL_SAFE_MODE: {'enabled' if local_safe_mode else 'disabled'}\n"
        f"EFFORT_MODE: {effort_mode}\n"
        f"AUTO_SCAFFOLD_ENABLED: {'true' if AUTO_SCAFFOLD_ENABLED else 'false'}\n"
        f"MODEL_DECIDES_FILES: {'true' if MODEL_DECIDES_FILES else 'false'}\n"
        f"TEMPLATE_ENFORCEMENT: {'true' if TEMPLATE_ENFORCEMENT else 'false'}\n"
    )
    if not local_safe_mode:
        return AGENT_SYSTEM_PROMPT_BASE + capability_note

    local_safe_rules = """
LOCAL_SAFE_MODE rules (strict):
- Keep tool arguments short and deterministic.
- Prefer single-file edits per step.
- Always call read_file + analyze_file_structure before any edit.
- Prefer structured_edit with compact operations JSON.
- Avoid large free-form diffs.
- If apply_patch or replace_in_file fails once, prepare fallback content immediately.
- If any edit method fails twice on the same file, stop that method and switch to replace_file_safely.
- Do not run open-ended scan/planning loops.
- Respect explicit mode:
  - CREATE_PROJECT_MODE: model chooses create_file actions; AGNT does not auto-scaffold.
  - EDIT_PROJECT_MODE: READ -> PLAN -> EDIT -> VERIFY -> VALIDATE
- In web edit tasks, do not return FINAL_ANSWER until visibility checks pass.
"""
    return AGENT_SYSTEM_PROMPT_BASE + capability_note + local_safe_rules


class CodingAgent:
    def __init__(
        self,
        *,
        llm_call,
        model_name: str,
        planner_model_name: Optional[str] = None,
        model_capability: Optional[str] = None,
        local_safe_mode: Optional[bool] = None,
        effort_mode: str = "auto",
        max_steps: int = 30,
        max_format_retries: int = 2,
    ):
        self.logger = get_logger("ai_agnt.coding_agent")
        self.llm_call = llm_call
        self.model_name = model_name
        self.planner_model_name = planner_model_name or model_name
        self.model_capability = model_capability or _detect_model_capability(model_name)
        self.local_safe_mode = _is_local_safe_mode(self.model_capability) if local_safe_mode is None else bool(local_safe_mode)
        self.effort_mode = str(effort_mode or "auto").lower()
        self._effective_effort_mode = "balanced"
        self.max_unique_reads = MAX_UNIQUE_READS_PER_TASK
        self.max_context_files = MAX_CONTEXT_FILES_PER_STEP
        self.max_context_tokens = MAX_CONTEXT_TOKENS_PER_REQUEST
        self.max_file_tokens = MAX_FILE_TOKENS_IN_OBSERVATION
        self.max_conversation_messages = MAX_CONVERSATION_MESSAGES
        self.system_prompt = _build_system_prompt(
            model_capability=self.model_capability,
            local_safe_mode=self.local_safe_mode,
            effort_mode=self.effort_mode,
        )
        self.max_steps = max_steps
        self.max_format_retries = max_format_retries

    def _resolve_effort_mode(self, goal: str, project_file_count: int) -> str:
        requested = self.effort_mode
        if requested in {"economy", "balanced", "pro"}:
            return requested

        # AUTO mode
        complexity = _estimate_task_complexity(goal)
        capability = str(self.model_capability or "").lower()
        if capability == "local_weak":
            return "economy"
        if capability == "cloud_strong" and complexity == "high":
            return "pro"
        if project_file_count > 180 and capability != "cloud_strong":
            return "economy"
        if complexity == "high":
            return "pro"
        return "balanced"

    def _apply_effort_config(self, effective_mode: str):
        cfg = EFFORT_MODE_CONFIGS.get(effective_mode, EFFORT_MODE_CONFIGS["balanced"])
        self.max_unique_reads = int(cfg["max_unique_reads"])
        self.max_context_files = int(cfg["max_context_files"])
        self.max_context_tokens = int(cfg["max_context_tokens"])
        self.max_file_tokens = int(cfg["max_file_tokens"])
        self.max_conversation_messages = int(cfg["max_conversation_messages"])
        self.max_steps = max(self.max_steps, int(cfg["max_steps"]))
        if effective_mode == "economy":
            self.local_safe_mode = True
        self.system_prompt = _build_system_prompt(
            model_capability=self.model_capability,
            local_safe_mode=self.local_safe_mode,
            effort_mode=effective_mode,
        )

    def _enforce_economy_single_file(self, state: AgentState, path: str) -> Optional[ToolResult]:
        if str(state.effort_mode or "").lower() != "economy":
            return None
        if state.project_creation_mode or str(state.project_mode or "").lower() == "create":
            return None
        if _goal_requests_visible_web_change(state.goal):
            existing = {_norm_rel(p) for p in (state.project_structure or [])}
            web_project = bool(existing.intersection({"index.html", "public/index.html"})) or state.entrypoint_type == "web"
            if web_project:
                return None
        p = _norm_rel(path)
        if not p:
            return None
        if state.primary_edit_target and state.primary_edit_target != p:
            return ToolResult(
                False,
                (
                    f"Policy: Economy mode allows single-file edits only. "
                    f"Current target is '{state.primary_edit_target}', requested '{p}'."
                ),
            )
        if not state.primary_edit_target:
            state.primary_edit_target = p
        return None

    def _select_model_for_step(self, state: AgentState) -> str:
        if self.planner_model_name == self.model_name:
            return self.model_name
        recent = [tc.name for tc in state.tool_history[-4:]]
        if self.local_safe_mode:
            if any(name in WRITE_TOOLS for name in recent):
                return self.model_name
            return self.planner_model_name
        if any(name in WRITE_TOOLS for name in recent):
            return self.model_name
        if state.step <= 2:
            return self.planner_model_name
        if _is_analysis_loop(state):
            return self.planner_model_name
        return self.model_name

    def _compress_messages(self, messages: List[Dict[str, str]]) -> List[Dict[str, str]]:
        if len(messages) <= self.max_conversation_messages + 1:
            return messages
        head = messages[:1]
        middle = messages[1:-self.max_conversation_messages]
        tail = messages[-self.max_conversation_messages:]
        if middle:
            snippets = []
            for msg in middle[-8:]:
                role = msg.get("role", "user")
                content = _truncate_text(str(msg.get("content", "")).replace("\n", " "), 140)
                snippets.append(f"{role}: {content}")
            summary = "Previous steps summary:\n" + "\n".join(snippets)
            tail = [{"role": "user", "content": _truncate_text(summary, MAX_HISTORY_SUMMARY_CHARS)}] + tail
        return head + tail

    def _context_snapshot_for_step(self, state: AgentState) -> str:
        files = _choose_relevant_files(state, state.goal, max_files=self.max_context_files)
        if not files:
            return "Relevant files: none yet."
        header = f"Relevant files for this step ({len(files)}):"
        return header + "\n" + "\n".join([f"- {p}" for p in files])

    def _enforce_token_budget(self, messages: List[Dict[str, str]], system_prompt: str) -> List[Dict[str, str]]:
        trimmed = list(messages)

        def _current_tokens(msgs: List[Dict[str, str]]) -> int:
            return _estimate_tokens(system_prompt + "\n" + "\n".join([m.get("content", "") for m in msgs]))

        while len(trimmed) > 3 and _current_tokens(trimmed) > self.max_context_tokens:
            trimmed.pop(1)

        if _current_tokens(trimmed) > self.max_context_tokens and len(trimmed) >= 2:
            overs = _current_tokens(trimmed) - self.max_context_tokens
            keep_chars = max(800, len(trimmed[1].get("content", "")) - (overs * CHAR_PER_TOKEN_EST))
            trimmed[1]["content"] = _truncate_text(trimmed[1].get("content", ""), keep_chars)

        return trimmed

    def _build_observation_payload(self, state: AgentState, tool_name: str, args: Dict[str, Any], tool_result: ToolResult) -> Dict[str, Any]:
        data = _compact_tool_data(tool_name, tool_result.data or {})
        path = _norm_rel((tool_result.data or {}).get("path") or args.get("path") or "")

        if tool_name == "read_file" and tool_result.ok:
            raw_content = str((tool_result.data or {}).get("content", ""))
            file_sha = str((tool_result.data or {}).get("sha256") or "")
            cached = state.file_context_cache.get(path) if path else None
            already_sent = bool(cached and file_sha and cached.get("sha256") == file_sha)
            content_tokens = _estimate_tokens(raw_content)

            if already_sent:
                data.pop("content", None)
                data["cache_status"] = "file unchanged - using cached version"
                state.deduplicated_observations += 1
            else:
                if content_tokens > self.max_file_tokens:
                    summary = _summarize_file_structure(path, raw_content)
                    data["summary"] = summary
                    data.pop("content", None)
                    state.total_context_tokens_est += _estimate_tokens(summary)
                    if path:
                        state.per_file_tokens_est[path] = state.per_file_tokens_est.get(path, 0) + _estimate_tokens(summary)
                else:
                    content = _truncate_text(raw_content, MAX_OBS_CONTENT_CHARS)
                    data["content"] = content
                    used = _estimate_tokens(content)
                    state.total_context_tokens_est += used
                    if path:
                        state.per_file_tokens_est[path] = state.per_file_tokens_est.get(path, 0) + used
                if path and file_sha:
                    state.file_context_cache[path] = {"sha256": file_sha, "sent_tokens": content_tokens}

            if raw_content and path:
                import_hits = _extract_import_related_paths(path, raw_content, state.project_structure)
                for cand in import_hits:
                    state.import_related_paths.add(cand)

        # Deduplicate repeated search/list payloads
        payload = {
            "tool": tool_name,
            "args": args,
            "ok": tool_result.ok,
            "observation": tool_result.observation,
            "data": data,
        }
        digest = _digest_payload(payload)
        if state.last_observation_digest == digest:
            state.deduplicated_observations += 1
            return {
                "tool": tool_name,
                "args": {"deduplicated": True},
                "ok": tool_result.ok,
                "observation": "duplicate observation omitted (using cached prior context)",
                "data": {"cache_status": "deduplicated"},
            }
        state.last_observation_digest = digest
        return payload

    def _token_usage_summary(self, state: AgentState) -> str:
        total = state.total_input_tokens_est + state.total_output_tokens_est
        top_files = sorted(state.per_file_tokens_est.items(), key=lambda kv: kv[1], reverse=True)[:5]
        top_files_txt = ", ".join([f"{p}:{t}" for p, t in top_files]) if top_files else "none"
        model_mix = ", ".join([f"{m}:{c}" for m, c in state.model_usage_counts.items()]) if state.model_usage_counts else "none"
        return (
            "Token usage summary (estimated): "
            f"input={state.total_input_tokens_est}, "
            f"output={state.total_output_tokens_est}, "
            f"context={state.total_context_tokens_est}, total={total}. "
            f"retries={state.total_retries}, dedup_hits={state.deduplicated_observations}. "
            f"mode={state.effort_mode}. model_mix={model_mix}. top_file_tokens={top_files_txt}"
        )

    def _collect_file_changes(self, state: AgentState) -> Dict[str, List[str]]:
        created = set()
        deleted = set()
        touched = set()

        for call in state.tool_history:
            tool_name = str((call.name or "").split("(", 1)[0])
            args = call.args or {}
            rel = _norm_rel(args.get("path") or "")
            if not rel:
                continue
            if tool_name == "create_file":
                created.add(rel)
                touched.add(rel)
            elif tool_name == "delete_file":
                deleted.add(rel)
            elif tool_name in WRITE_TOOLS:
                touched.add(rel)

        for rel in (state.changed_files or []):
            normalized = _norm_rel(rel)
            if normalized:
                touched.add(normalized)

        created = {p for p in created if p not in deleted}
        modified = {p for p in touched if p not in created and p not in deleted}
        return {
            "created": sorted(created),
            "modified": sorted(modified),
            "deleted": sorted(deleted),
        }

    def _infer_entrypoint(self, state: AgentState) -> Optional[str]:
        if state.detected_entrypoint:
            return _norm_rel(state.detected_entrypoint)
        existing = {_norm_rel(p) for p in (state.project_structure or [])}
        for candidate in ("main.py", "app.py", "server.js", "index.js", "index.html", "public/index.html"):
            if candidate in existing:
                return candidate
        return None

    def _build_run_instructions(self, state: AgentState) -> List[str]:
        entrypoint = self._infer_entrypoint(state)
        if not entrypoint:
            return ["No entrypoint detected automatically. Set an entrypoint manually then run the project."]
        if entrypoint.endswith(".html"):
            return [f"Open: {entrypoint}"]
        if entrypoint.endswith(".py"):
            return [f"Run: python {entrypoint}"]
        if entrypoint in {"server.js", "index.js"}:
            return ["Run: npm install", "Run: npm start"]
        return [f"Run the detected entrypoint: {entrypoint}"]

    def _build_test_instructions(self, state: AgentState, change_sets: Dict[str, List[str]]) -> List[str]:
        touched = list(change_sets.get("created", [])) + list(change_sets.get("modified", []))
        lowered = [str(p).lower() for p in touched]
        out: List[str] = []

        if any(p.endswith((".html", ".css", ".js", ".tsx", ".jsx")) for p in lowered):
            out.append("Open the updated UI page and verify the new section/changes are visible.")
            out.append("Click interactive controls and confirm behavior matches the requested task.")
        if any(p.endswith(".py") for p in lowered):
            out.append("Run: python -m pytest -q")
            out.append("Run the Python entrypoint and verify there are no runtime errors.")
        if any(p.endswith(".json") for p in lowered):
            out.append("Validate JSON files load correctly in the app without parse errors.")
        if not out:
            out.append("Run project startup validation and verify requested behavior manually.")
        return out[:5]

    def _derive_completion_status(
        self,
        state: AgentState,
        *,
        completion_hint: str,
        failure_reason: str = "",
    ) -> str:
        hint = str(completion_hint or "completed").strip().lower()
        if hint in {"failed", "error"}:
            return "failed"
        if hint in {"partial", "needs_manual_action"}:
            return "needs manual action" if hint == "needs_manual_action" else "partial"

        if failure_reason:
            return "partial"
        if state.done_gate_reason:
            return "partial"
        if state.project_creation_mode and state.required_project_files:
            missing = _missing_required_files(state.project_structure, state.required_project_files)
            if missing:
                return "partial"
        if state.project_creation_mode and not self._infer_entrypoint(state):
            return "needs manual action"
        if state.entrypoint_type == "web" and not state.web_visibility_verified and _goal_requests_visible_web_change(state.goal):
            return "partial"
        if (state.validation_failures > 0 or state.total_retries > 0) and not state.done_gate_passed:
            return "partial"
        return "completed"

    def _build_completion_report(
        self,
        state: AgentState,
        *,
        final_message: str,
        completion_hint: str,
        failure_reason: str = "",
    ) -> Dict[str, Any]:
        change_sets = self._collect_file_changes(state)
        run_steps = self._build_run_instructions(state)
        test_steps = self._build_test_instructions(state, change_sets)
        status = self._derive_completion_status(
            state,
            completion_hint=completion_hint,
            failure_reason=failure_reason,
        )

        completed_work: List[str] = []
        if change_sets["created"]:
            completed_work.append(f"Created {len(change_sets['created'])} file(s).")
        if change_sets["modified"]:
            completed_work.append(f"Modified {len(change_sets['modified'])} file(s).")
        if change_sets["deleted"]:
            completed_work.append(f"Deleted {len(change_sets['deleted'])} file(s).")
        if state.project_creation_mode:
            if AUTO_SCAFFOLD_ENABLED:
                completed_work.append("Executed project creation workflow with auto scaffold enabled.")
            else:
                completed_work.append("Used model-driven project creation; no scaffold files were auto-created.")
        if state.project_template and TEMPLATE_ENFORCEMENT:
            completed_work.append(f"Template profile used: {state.project_template}.")
        if state.validation_performed:
            completed_work.append("Ran validation checks before finishing.")
        if not completed_work:
            completed_work.append("No filesystem changes were applied.")

        goal_lower = str(state.goal or "").lower()
        if "fix" in goal_lower or "Ø§ØµÙ„Ø§Ø­" in goal_lower or "Ø¥ØµÙ„Ø§Ø­" in goal_lower:
            completed_work.append("Applied requested fixes based on the task goal.")
        if "feature" in goal_lower or "add" in goal_lower or "Ø¥Ø¶Ø§ÙØ©" in goal_lower:
            completed_work.append("Implemented requested feature changes.")

        notes: List[str] = []
        if state.total_retries > 0:
            notes.append(f"Agent recovered from {state.total_retries} retry event(s) during execution.")
        if state.validation_failures > 0:
            notes.append(f"Validation initially failed {state.validation_failures} time(s) before completion.")
        if failure_reason:
            notes.append(f"Final blocking issue: {failure_reason}")
        if state.done_gate_reason:
            notes.append(f"DONE gate check: {state.done_gate_reason}")
        if not self._infer_entrypoint(state):
            notes.append("No automatic entrypoint was detected.")
        if status in {"partial", "failed", "needs manual action"}:
            if failure_reason:
                notes.append(
                    "Recommended next fix: resolve the blocking error above, rerun validation, then run the task again."
                )
            else:
                notes.append(
                    "Recommended next fix: review warnings, apply targeted fixes, and rerun the task."
                )
        if not notes:
            notes.append("No major warnings.")

        files_changed_lines = [
            f"Created: {', '.join(change_sets['created']) if change_sets['created'] else 'None'}",
            f"Modified: {', '.join(change_sets['modified']) if change_sets['modified'] else 'None'}",
            f"Deleted: {', '.join(change_sets['deleted']) if change_sets['deleted'] else 'None'}",
        ]

        report_title = "Task Summary"
        report_head = "TASK COMPLETION REPORT"
        if status == "partial":
            report_head = "PARTIAL COMPLETION REPORT"
        elif status == "failed":
            report_head = "FAILED TASK REPORT"
        elif status == "needs manual action":
            report_head = "DONE WITH WARNINGS"

        report_lines: List[str] = [
            report_head,
            f"Project status: {status}",
            "",
            "Completed Work:",
            *[f"- {item}" for item in completed_work],
            "",
            "Files Changed:",
            *[f"- {item}" for item in files_changed_lines],
            "",
            "How to Run:",
            *[f"1. {item}" if idx == 0 else f"{idx+1}. {item}" for idx, item in enumerate(run_steps)],
            "",
            "How to Test:",
            *[f"1. {item}" if idx == 0 else f"{idx+1}. {item}" for idx, item in enumerate(test_steps)],
            "",
            "Notes:",
            *[f"- {item}" for item in notes],
        ]
        if final_message:
            report_lines.extend(
                [
                    "",
                    "Agent Final Message:",
                    _truncate_text(final_message, 4000),
                ]
            )
        text = "\n".join(report_lines)

        return {
            "title": report_title,
            "status": status,
            "completed_work": completed_work,
            "files_changed": files_changed_lines,
            "run_steps": run_steps,
            "test_steps": test_steps,
            "notes": notes,
            "report_text": text,
        }

    def _finalize_with_report(
        self,
        state: AgentState,
        *,
        progress_callback,
        step: int,
        final_message: str,
        completion_hint: str = "completed",
        failure_reason: str = "",
    ) -> Tuple[str, AgentState]:
        report = None
        report_error = ""
        try:
            report = self._build_completion_report(
                state,
                final_message=final_message,
                completion_hint=completion_hint,
                failure_reason=failure_reason,
            )
        except Exception as exc:
            report_error = str(exc)

        if report:
            _emit_event(
                progress_callback,
                "task_summary",
                title=report.get("title", "Task Summary"),
                status=report.get("status", "completed"),
                completed_work=report.get("completed_work", []),
                files_changed=report.get("files_changed", []),
                run_steps=report.get("run_steps", []),
                test_steps=report.get("test_steps", []),
                notes=report.get("notes", []),
                report_text=report.get("report_text", ""),
                step=step,
            )
            _emit_event(progress_callback, "system_log", message=report.get("report_text", ""))
        else:
            _emit_event(
                progress_callback,
                "system_log",
                message=(
                    "Task Summary generation failed; final report unavailable. "
                    f"Reason: {report_error or 'unknown'}"
                ),
            )

        done_action = "DONE"
        done_message = "Agent task completed."
        status_change = "Completed"
        if not report:
            done_action = "DONE_WITH_WARNINGS"
            done_message = "Task completed, but final report generation failed."
        elif str(report.get("status", "")).lower() in {"partial", "failed", "needs manual action"}:
            done_action = "DONE_WITH_WARNINGS"
            done_message = f"Task finished with status: {report.get('status')}."
            status_change = "Error" if str(report.get("status", "")).lower() == "failed" else "Completed"

        _emit_event(progress_callback, "status_change", state=status_change)
        _emit_event(
            progress_callback,
            "agent_step",
            action=done_action,
            message=done_message,
            step=step,
        )
        _emit_event(progress_callback, "system_log", message=self._token_usage_summary(state))

        rendered_report = (report or {}).get("report_text", "").strip()
        if rendered_report:
            return f"{rendered_report}\n\n{_truncate_text(final_message, 4000)}", state
        return _truncate_text(final_message, 5000), state

    def _evaluate_done_gate(self, tools: AgentTools, state: AgentState, *, progress_callback=None, step: int = 0) -> Tuple[bool, str]:
        state.done_gate_passed = False
        state.done_gate_reason = ""

        if state.project_creation_mode and state.required_project_files:
            missing = _missing_required_files(state.project_structure, state.required_project_files)
            if missing:
                reason = f"required files missing: {', '.join(missing)}"
                state.done_gate_reason = reason
                return False, reason

        detected = tools.detect_entrypoint()
        if not detected.ok:
            state.done_gate_reason = detected.observation
            return False, detected.observation

        state.detected_entrypoint = _norm_rel((detected.data or {}).get("entrypoint") or "")
        state.entrypoint_type = str((detected.data or {}).get("entrypoint_type") or "")

        if not self._infer_entrypoint(state):
            reason = "run/preview command is unknown because entrypoint could not be inferred."
            state.done_gate_reason = reason
            return False, reason

        needs_web_visibility = (
            state.entrypoint_type == "web"
            and _goal_requests_visible_web_change(state.goal)
            and _goal_requires_changes(state.goal)
        )
        if needs_web_visibility:
            _emit_event(
                progress_callback,
                "agent_step",
                action="VERIFY",
                message=f"Validating visible web change in {state.detected_entrypoint}",
                path=state.detected_entrypoint,
                step=step,
                status="running",
            )
            web_check = tools.validate_web_change(
                goal=state.goal,
                entrypoint=state.detected_entrypoint,
                changed_files=list(state.changed_files or []),
                expected_texts=list(state.requested_outcomes or []),
            )
            if not web_check.ok:
                state.done_gate_reason = web_check.observation
                _emit_event(
                    progress_callback,
                    "agent_step",
                    action="VERIFY_FAILED",
                    message=f"Web visibility verification failed: {web_check.observation}",
                    path=state.detected_entrypoint,
                    step=step,
                    status="failed",
                )
                return False, web_check.observation
            state.web_visibility_verified = True
            _emit_event(
                progress_callback,
                "agent_step",
                action="VERIFY_SUCCESS",
                message="Web visibility verification passed.",
                path=state.detected_entrypoint,
                step=step,
                status="ok",
            )

        if not state.validation_performed and _goal_requires_changes(state.goal):
            reason = "validation was not performed before completion."
            state.done_gate_reason = reason
            return False, reason

        state.done_gate_passed = True
        state.done_gate_reason = ""
        return True, ""

    async def _local_generate_file_content(
        self,
        *,
        state: AgentState,
        rel_path: str,
        current_content: str,
        template_name: str,
        retry_idx: int = 0,
    ) -> str:
        prompt = (
            "Return ONLY the final file content.\n"
            "No markdown fences. No explanations.\n\n"
            f"Mode: LOCAL_SAFE_MODE deterministic generation\n"
            f"Template: {template_name}\n"
            f"Task: {state.goal}\n"
            f"Target file: {rel_path}\n\n"
            "Current content:\n"
            f"{_truncate_text(current_content, 6000)}\n\n"
            "Output the full updated file content now."
        )
        raw = await self.llm_call(
            model_name=self.model_name,
            messages=[{"role": "user", "content": prompt}],
            system_prompt=(
                "You are generating one file at a time for a deterministic local coding workflow. "
                "Return only the file content."
            ),
        )
        text = str(raw or "").strip()
        if text.startswith("FINAL_ANSWER:"):
            text = text.split("FINAL_ANSWER:", 1)[1].strip()
        if "===file:" in text and "===endfile===" in text:
            m = re.search(r"===file:[^=]+===\n([\s\S]*?)===endfile===", text)
            if m:
                text = m.group(1).strip()
        if not text and retry_idx < (LOCAL_SAFE_FILE_RETRIES - 1):
            return await self._local_generate_file_content(
                state=state,
                rel_path=rel_path,
                current_content=current_content,
                template_name=template_name,
                retry_idx=retry_idx + 1,
            )
        return text

    def _scaffold_missing_project_files(
        self,
        *,
        tools: AgentTools,
        state: AgentState,
        progress_callback=None,
        step: int = 0,
    ) -> Tuple[bool, str]:
        if not AUTO_SCAFFOLD_ENABLED:
            return True, "auto scaffold disabled; waiting for model-selected create_file actions"
        if not state.project_creation_mode:
            return True, "not in project creation mode"
        if state.scaffold_retries >= MAX_SCAFFOLD_RETRIES:
            return False, f"scaffold retry limit reached ({MAX_SCAFFOLD_RETRIES})"

        from src.project_builder import get_template

        template = get_template(state.project_template or "")
        defaults = dict(getattr(template, "defaults", {}) or {}) if template else {}
        required = list(state.required_project_files or [])
        scaffold_files = list(dict.fromkeys(required + list(defaults.keys())))
        existing = {_norm_rel(p) for p in (state.project_structure or [])}
        missing = [_norm_rel(rel) for rel in scaffold_files if _norm_rel(rel) not in existing]
        if not missing:
            return True, "all scaffold files already exist"

        state.scaffold_retries += 1
        _emit_event(
            progress_callback,
            "agent_step",
            action="SCAFFOLD",
            message=f"Creating missing scaffold files: {', '.join(missing)}",
            step=step,
            status="running",
        )
        for rel_norm in missing:
            content = defaults.get(rel_norm, "")
            result = tools.create_file(path=rel_norm, content=content)
            state.tool_history.append(ToolCall(name="create_file(scaffold)", args={"path": rel_norm}, observation=result.observation))
            if not result.ok:
                _emit_event(
                    progress_callback,
                    "agent_step",
                    action="ERROR",
                    message=f"Scaffold failed for {rel_norm}: {result.observation}",
                    path=rel_norm,
                    step=step,
                    status="failed",
                )
                return False, result.observation
            if rel_norm not in state.project_structure:
                state.project_structure.append(rel_norm)
                state.project_structure.sort()
            if rel_norm not in state.changed_files:
                state.changed_files.append(rel_norm)
            _emit_event(
                progress_callback,
                "agent_step",
                action="GENERATE",
                message=f"Created scaffold file: {rel_norm}",
                path=rel_norm,
                step=step,
                status="ok",
            )
        return True, f"created {len(missing)} scaffold file(s)"

    async def _run_local_create_workflow(
        self,
        *,
        tools: AgentTools,
        state: AgentState,
        progress_callback=None,
        cancel_checker=None,
    ) -> Tuple[bool, str]:
        if not AUTO_SCAFFOLD_ENABLED:
            return (
                False,
                "AUTO_SCAFFOLD_ENABLED=false: deterministic template creation is disabled; model must emit explicit create_file actions.",
            )
        from src.project_builder import get_template

        template = get_template(state.project_template or "")
        if not template:
            reason = f"missing built-in template: {state.project_template or '(unknown)'}"
            return False, reason

        state.project_creation_mode = True
        state.required_project_files = list(template.required_files)
        scaffold_ok, scaffold_reason = self._scaffold_missing_project_files(
            tools=tools,
            state=state,
            progress_callback=progress_callback,
            step=state.step,
        )
        if not scaffold_ok:
            return False, scaffold_reason
        _emit_event(
            progress_callback,
            "agent_step",
            action="PLAN",
            message=f"LOCAL_SAFE_MODE create workflow using template: {template.name}",
            step=state.step,
            status="running",
        )

        generation_files = list(dict.fromkeys(list(template.required_files) + list(template.defaults.keys())))
        for rel in generation_files:
            if cancel_checker and cancel_checker():
                raise asyncio.CancelledError()
            rel_norm = _norm_rel(rel)
            default_content = template.defaults.get(rel_norm, "")
            read_res = tools.read_file(rel_norm)
            state.tool_history.append(ToolCall(name="read_file(local)", args={"path": rel_norm}, observation=read_res.observation))
            if not read_res.ok:
                return False, read_res.observation
            current = str((read_res.data or {}).get("content", ""))
            desired = await self._local_generate_file_content(
                state=state,
                rel_path=rel_norm,
                current_content=current,
                template_name=template.name,
            )
            if not desired.strip():
                desired = default_content or current

            if desired and desired != current:
                replace_res = tools.replace_file_safely(
                    path=rel_norm,
                    content=desired,
                    expected_sha256=(read_res.data or {}).get("sha256"),
                    fallback_source="local_create_workflow",
                )
                state.tool_history.append(ToolCall(name="replace_file_safely(local)", args={"path": rel_norm}, observation=replace_res.observation))
                if not replace_res.ok:
                    return False, replace_res.observation
                if rel_norm not in state.changed_files:
                    state.changed_files.append(rel_norm)
                _emit_event(
                    progress_callback,
                    "agent_step",
                    action="EDIT",
                    message=f"Generated content for {rel_norm}",
                    path=rel_norm,
                    step=state.step,
                    status="ok",
                )

            validate = tools.validate_file(rel_norm)
            state.tool_history.append(ToolCall(name="validate_file(local)", args={"path": rel_norm}, observation=validate.observation))
            if not validate.ok:
                fallback_content = template.defaults.get(rel_norm, "")
                if fallback_content:
                    repair = tools.replace_file_safely(
                        path=rel_norm,
                        content=fallback_content,
                        fallback_source="local_create_validation_repair",
                    )
                    state.tool_history.append(ToolCall(name="replace_file_safely(local_repair)", args={"path": rel_norm}, observation=repair.observation))
                    if repair.ok:
                        validate = tools.validate_file(rel_norm)
                        state.tool_history.append(ToolCall(name="validate_file(local_retry)", args={"path": rel_norm}, observation=validate.observation))
                if not validate.ok:
                    return False, f"validation failed for {rel_norm}: {validate.observation}"

        refresh = tools.list_files(force_refresh=True)
        if refresh.ok:
            state.project_structure = (refresh.data or {}).get("files", state.project_structure)

        missing = _missing_required_files(state.project_structure, state.required_project_files)
        if missing:
            return False, f"required files still missing after generation: {', '.join(missing)}"

        run_res = tools.run_project(cancel_checker=cancel_checker)
        state.tool_history.append(ToolCall(name="run_project(local)", args={}, observation=run_res.observation))
        if run_res.ok:
            state.detected_entrypoint = _norm_rel((run_res.data or {}).get("entrypoint") or template.entrypoint)
            state.entrypoint_type = str((run_res.data or {}).get("entrypoint_type") or "")
        else:
            detect = tools.detect_entrypoint()
            state.tool_history.append(ToolCall(name="detect_entrypoint(local)", args={}, observation=detect.observation))
            if detect.ok:
                state.detected_entrypoint = _norm_rel((detect.data or {}).get("entrypoint") or "")
                state.entrypoint_type = str((detect.data or {}).get("entrypoint_type") or "")
            else:
                return False, run_res.observation

        state.validation_performed = True
        return True, ""

    async def _run_local_edit_workflow(
        self,
        *,
        tools: AgentTools,
        state: AgentState,
        progress_callback=None,
        cancel_checker=None,
    ) -> Tuple[bool, str]:
        detect = tools.detect_entrypoint()
        state.tool_history.append(ToolCall(name="detect_entrypoint(local)", args={}, observation=detect.observation))
        if not detect.ok:
            return False, detect.observation

        entrypoint = _norm_rel((detect.data or {}).get("entrypoint") or "")
        entrypoint_type = str((detect.data or {}).get("entrypoint_type") or "")
        state.detected_entrypoint = entrypoint
        state.entrypoint_type = entrypoint_type

        targets: List[str] = []
        selected = [_norm_rel(p) for p in (state.selected_files or []) if str(p).strip()]
        if selected:
            targets.extend(selected)
        elif entrypoint:
            targets.append(entrypoint)

        if entrypoint_type == "web" and entrypoint not in targets:
            targets.append(entrypoint)
        targets = [p for i, p in enumerate(targets) if p and p not in targets[:i]][:3]
        if not targets:
            return False, "No target files selected for local edit workflow."

        _emit_event(
            progress_callback,
            "agent_step",
            action="PLAN",
            message=f"LOCAL_SAFE_MODE edit workflow targeting: {', '.join(targets)}",
            step=state.step,
            status="running",
        )

        for rel in targets:
            if cancel_checker and cancel_checker():
                raise asyncio.CancelledError()
            read_res = tools.read_file(rel)
            state.tool_history.append(ToolCall(name="read_file(local)", args={"path": rel}, observation=read_res.observation))
            if not read_res.ok:
                return False, read_res.observation
            current = str((read_res.data or {}).get("content", ""))
            desired = await self._local_generate_file_content(
                state=state,
                rel_path=rel,
                current_content=current,
                template_name=state.project_template or "local_edit",
            )
            if not desired.strip() or desired == current:
                continue

            replace = tools.replace_file_safely(
                path=rel,
                content=desired,
                expected_sha256=(read_res.data or {}).get("sha256"),
                fallback_source="local_edit_workflow",
            )
            state.tool_history.append(ToolCall(name="replace_file_safely(local)", args={"path": rel}, observation=replace.observation))
            if not replace.ok:
                return False, replace.observation
            if rel not in state.changed_files:
                state.changed_files.append(rel)

            validate = tools.validate_file(rel)
            state.tool_history.append(ToolCall(name="validate_file(local)", args={"path": rel}, observation=validate.observation))
            if not validate.ok:
                return False, f"validation failed for {rel}: {validate.observation}"

        if _goal_requires_changes(state.goal) and not state.changed_files:
            return False, "No file changes were applied during local edit workflow."

        if entrypoint_type == "web" and _goal_requests_visible_web_change(state.goal):
            web_check = tools.validate_web_change(
                goal=state.goal,
                entrypoint=entrypoint,
                changed_files=list(state.changed_files),
                expected_texts=list(state.requested_outcomes or []),
            )
            state.tool_history.append(ToolCall(name="validate_web_change(local)", args={"entrypoint": entrypoint}, observation=web_check.observation))
            if not web_check.ok:
                for attempt in range(MAX_VISIBILITY_FIX_ATTEMPTS):
                    state.visibility_fix_attempts += 1
                    _emit_event(
                        progress_callback,
                        "agent_step",
                        action="FIX",
                        message=f"Repairing web visibility issue ({attempt + 1}/{MAX_VISIBILITY_FIX_ATTEMPTS})",
                        path=entrypoint,
                        step=state.step,
                        status="running",
                    )
                    read_entry = tools.read_file(entrypoint)
                    if not read_entry.ok:
                        break
                    repair_prompt = (
                        "Fix the HTML so requested content is visible on the page.\n"
                        "Return ONLY the full updated index.html content.\n\n"
                        f"Goal: {state.goal}\n"
                        f"Visibility issue: {web_check.observation}\n"
                        f"Current HTML:\n{_truncate_text(str((read_entry.data or {}).get('content', '')), 8000)}\n"
                    )
                    repaired = await self.llm_call(
                        model_name=self.model_name,
                        messages=[{"role": "user", "content": repair_prompt}],
                        system_prompt="Return only corrected HTML content.",
                    )
                    repaired_text = str(repaired or "").strip()
                    if not repaired_text:
                        continue
                    repair_write = tools.replace_file_safely(
                        path=entrypoint,
                        content=repaired_text,
                        expected_sha256=(read_entry.data or {}).get("sha256"),
                        fallback_source="local_web_visibility_repair",
                    )
                    state.tool_history.append(ToolCall(name="replace_file_safely(local_visibility_repair)", args={"path": entrypoint}, observation=repair_write.observation))
                    if not repair_write.ok:
                        continue
                    if entrypoint not in state.changed_files:
                        state.changed_files.append(entrypoint)
                    web_check = tools.validate_web_change(
                        goal=state.goal,
                        entrypoint=entrypoint,
                        changed_files=list(state.changed_files),
                        expected_texts=list(state.requested_outcomes or []),
                    )
                    state.tool_history.append(ToolCall(name="validate_web_change(local_retry)", args={"entrypoint": entrypoint}, observation=web_check.observation))
                    if web_check.ok:
                        break
                if not web_check.ok:
                    return False, web_check.observation
            state.web_visibility_verified = True

        run_res = tools.run_project(cancel_checker=cancel_checker)
        state.tool_history.append(ToolCall(name="run_project(local)", args={}, observation=run_res.observation))
        if run_res.ok:
            state.detected_entrypoint = _norm_rel((run_res.data or {}).get("entrypoint") or entrypoint)
            state.entrypoint_type = str((run_res.data or {}).get("entrypoint_type") or entrypoint_type)

        state.validation_performed = True
        return True, ""

    async def _run_local_safe_workflow(
        self,
        *,
        tools: AgentTools,
        state: AgentState,
        progress_callback=None,
        cancel_checker=None,
    ) -> Tuple[str, AgentState]:
        _emit_event(
            progress_callback,
            "agent_step",
            action="PLAN",
            message=(
                "Running deterministic LOCAL_SAFE_MODE create workflow."
                if state.project_mode == "create"
                else "Running deterministic LOCAL_SAFE_MODE edit workflow."
            ),
            step=state.step,
            status="running",
        )

        if state.project_mode == "create":
            ok, reason = await self._run_local_create_workflow(
                tools=tools,
                state=state,
                progress_callback=progress_callback,
                cancel_checker=cancel_checker,
            )
        else:
            ok, reason = await self._run_local_edit_workflow(
                tools=tools,
                state=state,
                progress_callback=progress_callback,
                cancel_checker=cancel_checker,
            )

        if not ok:
            return self._finalize_with_report(
                state,
                progress_callback=progress_callback,
                step=state.step or 1,
                final_message=f"LOCAL_SAFE_MODE workflow failed: {reason}",
                completion_hint="failed",
                failure_reason=reason,
            )

        done_ok, done_reason = self._evaluate_done_gate(
            tools,
            state,
            progress_callback=progress_callback,
            step=state.step or 1,
        )
        if not done_ok:
            return self._finalize_with_report(
                state,
                progress_callback=progress_callback,
                step=state.step or 1,
                final_message=f"LOCAL_SAFE_MODE completed with unresolved checks: {done_reason}",
                completion_hint="partial",
                failure_reason=done_reason,
            )

        return self._finalize_with_report(
            state,
            progress_callback=progress_callback,
            step=state.step or 1,
            final_message="Deterministic local workflow completed successfully.",
            completion_hint="completed",
        )

    async def run(
        self,
        goal: str,
        project_dir: str,
        *,
        selected_files: Optional[List[str]] = None,
        conversation_context: str = "",
        project_continuation_context: str = "",
        progress_callback=None,
        cancel_checker=None,
    ) -> Tuple[str, AgentState]:
        tools = AgentTools(project_dir)
        self.logger.info("Agent run started | project=%s", project_dir)
        state = AgentState(goal=goal, project_dir=project_dir)
        state.selected_files = list(selected_files or [])
        state.conversation_summary = str(conversation_context or "").strip()
        state.project_continuation_context = str(project_continuation_context or "").strip()
        state.model_capability = self.model_capability
        state.local_safe_mode = self.local_safe_mode
        state.requested_outcomes = _extract_requested_outcomes(goal)

        res = tools.list_files(force_refresh=True)
        state.list_files_calls = 1
        state.scan_counter = 1
        state.project_structure = (res.data or {}).get("files", []) if res.ok else []
        state.tool_history.append(ToolCall(name="list_files", args={}, observation=res.observation))
        state.last_observation = res.observation
        project_mode, template_name, required_files, project_type = _detect_project_mode(state.goal, state.project_structure)
        state.project_mode = project_mode
        state.project_template = template_name
        state.project_creation_mode = project_mode == "create"
        state.required_project_files = list(required_files) if (TEMPLATE_ENFORCEMENT and AUTO_SCAFFOLD_ENABLED) else []
        state.done_gate_passed = False
        state.done_gate_reason = ""

        effective_mode = self._resolve_effort_mode(state.goal, len(state.project_structure))
        self._effective_effort_mode = effective_mode
        self._apply_effort_config(effective_mode)
        state.effort_mode = effective_mode

        _emit_event(progress_callback, "status_change", state="Scanning Files")
        _emit_event(
            progress_callback,
            "agent_step",
            action="SCAN",
            message="Scanning project structure...",
            tool="list_files",
            step=0,
            count=len(state.project_structure),
            status="ok",
        )
        _emit_event(
            progress_callback,
            "agent_step",
            action="MODE_SELECTED",
            message=(
                f"Effort mode: {effective_mode} | project_mode={state.project_mode} | "
                f"template_hint={state.project_template or 'n/a'} | project_type={project_type} | "
                f"auto_scaffold={'on' if AUTO_SCAFFOLD_ENABLED else 'off'} | "
                f"model_decides_files={'on' if MODEL_DECIDES_FILES else 'off'}"
            ),
            step=0,
            status="ok",
        )
        _emit_event(
            progress_callback,
            "agent_step",
            action="PLAN",
            message=(
                "Planning creation workflow for empty project."
                if state.project_creation_mode
                else "Planning modification workflow for target files."
            ),
            step=0,
            status="running",
        )
        if state.project_creation_mode and AUTO_SCAFFOLD_ENABLED:
            required_txt = ", ".join(state.required_project_files) if state.required_project_files else "(template default)"
            _emit_event(
                progress_callback,
                "agent_step",
                action="SCAFFOLD",
                message=f"PROJECT_CREATION_MODE enabled. Required minimum files: {required_txt}",
                step=0,
                status="running",
            )
            scaffold_ok, scaffold_reason = self._scaffold_missing_project_files(
                tools=tools,
                state=state,
                progress_callback=progress_callback,
                step=0,
            )
            if not scaffold_ok:
                return self._finalize_with_report(
                    state,
                    progress_callback=progress_callback,
                    step=0,
                    final_message=f"Agent stopped: scaffold failed. {scaffold_reason}",
                    completion_hint="failed",
                    failure_reason=scaffold_reason,
                )
        elif state.project_creation_mode:
            _emit_event(
                progress_callback,
                "agent_step",
                action="PLAN",
                message="PROJECT_CREATION_MODE enabled. Auto scaffold is disabled; waiting for explicit model tool actions.",
                step=0,
                status="ok",
            )

        if state.local_safe_mode and not (state.project_creation_mode and not AUTO_SCAFFOLD_ENABLED):
            return await self._run_local_safe_workflow(
                tools=tools,
                state=state,
                progress_callback=progress_callback,
                cancel_checker=cancel_checker,
            )

        relevance_query = "\n".join(
            part
            for part in (state.goal, state.conversation_summary, state.project_continuation_context)
            if str(part or "").strip()
        )
        relevant_initial = _choose_relevant_files(state, relevance_query, max_files=self.max_context_files)
        structure_preview = "\n".join(relevant_initial)
        if not structure_preview:
            structure_preview = "(no prioritized files yet)"
        structure_note = (
            f"Relevant files shown: {len(relevant_initial)} "
            f"(project has {len(state.project_structure)} files)"
        )

        selected_txt = "\n".join(state.selected_files) if state.selected_files else "(none)"
        conversation_txt = state.conversation_summary or "(none)"
        continuation_txt = state.project_continuation_context or "(none)"
        creation_mode_note = ""
        if state.project_creation_mode:
            required_txt = ", ".join(state.required_project_files) if state.required_project_files else "(none; model decides files)"
            creation_mode_note = (
                "PROJECT_CREATION_MODE: enabled (empty or incomplete project detected)\n"
                f"PROJECT_TEMPLATE_HINT: {state.project_template or 'auto'} (hint only; not enforced)\n"
                f"REQUIRED_MIN_FILES: {required_txt}\n"
                f"AUTO_SCAFFOLD_ENABLED: {'true' if AUTO_SCAFFOLD_ENABLED else 'false'}\n"
                f"MODEL_DECIDES_FILES: {'true' if MODEL_DECIDES_FILES else 'false'}\n"
                f"TEMPLATE_ENFORCEMENT: {'true' if TEMPLATE_ENFORCEMENT else 'false'}\n"
                "Creation workflow: the model must emit explicit create_file actions for every file it wants.\n"
                "AGNT will not create scaffold/template files by itself when AUTO_SCAFFOLD_ENABLED=false.\n"
                "Do not call list_files repeatedly; choose file paths/content and call create_file if creation is needed.\n\n"
            )
        initial_context = (
            f"GOAL:\n{state.goal}\n\n"
            f"PROJECT_CONVERSATION_MEMORY:\n{conversation_txt}\n\n"
            f"PROJECT_CONTINUATION_CONTEXT:\n{continuation_txt}\n\n"
            f"USER_SELECTED_FILES (focus on these first):\n{selected_txt}\n\n"
            f"PROJECT_STRUCTURE (filtered):\n{structure_preview}\n{structure_note}\n\n"
            f"MODEL_CAPABILITY: {state.model_capability}\n"
            f"LOCAL_SAFE_MODE: {'enabled' if state.local_safe_mode else 'disabled'}\n\n"
            f"EFFORT_MODE: {state.effort_mode}\n\n"
            f"{creation_mode_note}"
            "Execution constraints:\n"
            f"- Keep context under ~{self.max_context_tokens} tokens.\n"
            "- Use cached unchanged file context when available.\n"
            "- Do not re-read unchanged files in this task.\n"
            "- Do not repeat list_files/read_file loops.\n"
            "- When conversation memory describes prior requirements, continue from that plan instead of starting over.\n"
            "- If the current request says to continue/complete/fix, inspect existing files first and repair missing or incomplete parts.\n"
            "- Move to patching once enough context is available.\n"
            "Decide the next best tool call."
        )

        messages: List[Dict[str, str]] = [{"role": "user", "content": initial_context}]

        for step in range(1, self.max_steps + 1):
            if cancel_checker and cancel_checker():
                raise asyncio.CancelledError()

            state.step = step

            _emit_event(progress_callback, "status_change", state="Thinking")

            recent_tools = state.tool_history[-6:]
            recent_tools_txt = "\n".join(
                [
                    f"- {tc.name} {_truncate_text(str(tc.args), 140)} -> {_truncate_text(tc.observation, 160)}"
                    for tc in recent_tools
                ]
            )
            context_snapshot = self._context_snapshot_for_step(state)

            step_payload = (
                f"STEP: {step}\n"
                f"LAST_OBSERVATION:\n{_truncate_text(state.last_observation or '', 320)}\n\n"
                f"{context_snapshot}\n\n"
                f"RECENT_TOOL_HISTORY:\n{recent_tools_txt}\n\n"
                f"UNIQUE_READ_FILES: {len(state.read_once_paths)}/{self.max_unique_reads}\n"
                f"ANALYZED_FILES: {len(state.analyzed_paths)}\n"
                f"DUPLICATE_READ_SKIPS: {state.duplicate_read_skips}\n"
                f"CACHE_HITS: {state.deduplicated_observations}\n"
                f"SCAN_COUNTER: {state.scan_counter}/{SCAN_LIMIT}\n"
                f"PROJECT_MODE: {state.project_mode}\n"
                f"PROJECT_CREATION_MODE: {'on' if state.project_creation_mode else 'off'}\n"
                f"REQUIRED_PROJECT_FILES: {', '.join(state.required_project_files) if state.required_project_files else '(none)'}\n"
                f"AUTO_SCAFFOLD_ENABLED: {'true' if AUTO_SCAFFOLD_ENABLED else 'false'}\n"
                f"MODEL_DECIDES_FILES: {'true' if MODEL_DECIDES_FILES else 'false'}\n"
                f"TEMPLATE_ENFORCEMENT: {'true' if TEMPLATE_ENFORCEMENT else 'false'}\n"
                "Decide the next best tool call."
            )

            if _is_analysis_loop(state):
                step_payload += (
                    "\n\nLOOP_GUARD:\n"
                    "You are in an analysis loop (list/read/search repeated without edits). "
                    "Stop re-reading and apply the required patch on the best candidate file now."
                )

            messages.append({"role": "user", "content": step_payload})
            messages = self._compress_messages(messages)
            messages = self._enforce_token_budget(messages, self.system_prompt)

            call_model = self._select_model_for_step(state)
            state.model_usage_counts[call_model] = state.model_usage_counts.get(call_model, 0) + 1
            input_tokens = _estimate_tokens(self.system_prompt + "\n" + "\n".join([m.get("content", "") for m in messages]))
            state.total_input_tokens_est += input_tokens

            raw = await self.llm_call(
                model_name=call_model,
                messages=messages,
                system_prompt=self.system_prompt,
            )
            state.total_output_tokens_est += _estimate_tokens(raw)
            if cancel_checker and cancel_checker():
                raise asyncio.CancelledError()

            parsed = None
            for attempt in range(self.max_format_retries + 1):
                try:
                    parsed = parse_agent_reply(raw)
                    break
                except AgentFormatError as e:
                    if attempt >= self.max_format_retries:
                        return self._finalize_with_report(
                            state,
                            progress_callback=progress_callback,
                            step=step,
                            final_message=(
                                "Agent stopped: the model did not return an executable AGNT action. "
                                f"Format error: {e}. With AUTO_SCAFFOLD_ENABLED=false, AGNT did not create files automatically."
                            ),
                            completion_hint="partial",
                            failure_reason=f"model output format error: {e}",
                        )
                    messages.append({"role": "assistant", "content": raw})
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                f"FORMAT_ERROR: {e}\n\n"
                                "Re-emit exactly one response in the required format. "
                                "Do not include markdown, prose before/after, command text, or code fences. "
                                "Use either THOUGHT/ACTION/ARGS with ARGS as one valid JSON object, "
                                "or FINAL_ANSWER only."
                            ),
                        }
                    )
                    messages = self._compress_messages(messages)
                    messages = self._enforce_token_budget(messages, self.system_prompt)
                    call_model = self._select_model_for_step(state)
                    state.model_usage_counts[call_model] = state.model_usage_counts.get(call_model, 0) + 1
                    input_tokens = _estimate_tokens(self.system_prompt + "\n" + "\n".join([m.get("content", "") for m in messages]))
                    state.total_input_tokens_est += input_tokens
                    raw = await self.llm_call(
                        model_name=call_model,
                        messages=messages,
                        system_prompt=self.system_prompt,
                    )
                    state.total_output_tokens_est += _estimate_tokens(raw)
                    if cancel_checker and cancel_checker():
                        raise asyncio.CancelledError()

            if not parsed:
                raise AgentFormatError("could not parse model reply")

            if parsed["type"] == "final":
                requires_changes = _goal_requires_changes(state.goal)
                did_change = bool(state.changed_files)
                if state.project_creation_mode and requires_changes and not did_change:
                    state.no_progress_cycles += 1
                    if state.no_progress_cycles >= 2:
                        return self._finalize_with_report(
                            state,
                            progress_callback=progress_callback,
                            step=step,
                            final_message=(
                                "Project creation did not run because the model returned FINAL_ANSWER without "
                                "any executable create_file/edit tool actions. AUTO_SCAFFOLD_ENABLED=false, "
                                "so AGNT did not create template files automatically."
                            ),
                            completion_hint="partial",
                            failure_reason="model did not send executable project-creation actions",
                        )
                    messages.append({"role": "assistant", "content": raw})
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                "PROJECT_CREATION_MODE is model-driven and AUTO_SCAFFOLD_ENABLED=false.\n"
                                "No files were created because no executable tool action was sent.\n"
                                "If the task requires project files, emit explicit create_file actions with exact paths/content.\n"
                                "Do not rely on templates or required minimum files."
                            ),
                        }
                    )
                    messages = self._compress_messages(messages)
                    continue

                if state.project_creation_mode:
                    refresh = tools.list_files(force_refresh=True)
                    if refresh.ok:
                        state.project_structure = (refresh.data or {}).get("files", []) or state.project_structure
                    missing_required = (
                        _missing_required_files(state.project_structure, state.required_project_files)
                        if AUTO_SCAFFOLD_ENABLED
                        else []
                    )
                    if missing_required:
                        scaffold_ok, scaffold_reason = self._scaffold_missing_project_files(
                            tools=tools,
                            state=state,
                            progress_callback=progress_callback,
                            step=step,
                        )
                        if scaffold_ok:
                            refresh = tools.list_files(force_refresh=True)
                            if refresh.ok:
                                state.project_structure = (refresh.data or {}).get("files", []) or state.project_structure
                            missing_required = (
                                _missing_required_files(state.project_structure, state.required_project_files)
                                if AUTO_SCAFFOLD_ENABLED
                                else []
                            )
                        elif state.scaffold_retries >= MAX_SCAFFOLD_RETRIES:
                            return self._finalize_with_report(
                                state,
                                progress_callback=progress_callback,
                                step=step,
                                final_message=f"Agent stopped: scaffold failed after retries. {scaffold_reason}",
                                completion_hint="failed",
                                failure_reason=scaffold_reason,
                            )
                    if missing_required:
                        missing_txt = ", ".join(missing_required)
                        _emit_event(
                            progress_callback,
                            "agent_step",
                            action="SCAFFOLD",
                            message=f"Missing required project files: {missing_txt}",
                            step=step,
                            status="failed",
                        )
                        messages.append({"role": "assistant", "content": raw})
                        messages.append(
                            {
                                "role": "user",
                                "content": (
                                    "PROJECT_CREATION_MODE requires minimum files before FINAL_ANSWER.\n"
                                    f"Missing required files: {missing_txt}.\n"
                                    "Continue with PLAN -> SCAFFOLD -> GENERATE -> VALIDATE and create missing files."
                                ),
                            }
                        )
                        messages = self._compress_messages(messages)
                        continue

                    entry_detect = tools.detect_entrypoint()
                    if entry_detect.ok:
                        state.detected_entrypoint = _norm_rel((entry_detect.data or {}).get("entrypoint") or "")
                    else:
                        _emit_event(
                            progress_callback,
                            "agent_step",
                            action="ERROR",
                            message=f"Entrypoint missing: {entry_detect.observation}",
                            step=step,
                            status="failed",
                        )
                        messages.append({"role": "assistant", "content": raw})
                        messages.append(
                            {
                                "role": "user",
                                "content": (
                                    "PROJECT_CREATION_MODE requires a runnable entrypoint before FINAL_ANSWER.\n"
                                    f"Current detection error: {entry_detect.observation}\n"
                                    "If a runnable project is expected, emit explicit create_file actions for the files you chose."
                                ),
                            }
                        )
                        messages = self._compress_messages(messages)
                        continue

                if requires_changes and not did_change:
                    messages.append({"role": "assistant", "content": raw})
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                "You must perform actual file changes before FINAL_ANSWER. "
                                "Call read_file/apply_patch/create_file as needed and continue."
                            ),
                        }
                    )
                    messages = self._compress_messages(messages)
                    continue

                if did_change and not state.validation_performed:
                    _emit_event(
                        progress_callback,
                        "agent_step",
                        action="TEST",
                        message="Running final validation checks (tests/startup).",
                        step=step,
                        status="running",
                    )
                    test_res = tools.run_tests(cancel_checker=cancel_checker)
                    state.tool_history.append(ToolCall(name="run_tests(auto)", args={}, observation=test_res.observation))
                    if not test_res.ok:
                        state.validation_failures += 1
                        _emit_event(
                            progress_callback,
                            "agent_step",
                            action="FIX",
                            message=f"Validation failed: {test_res.observation}",
                            step=step,
                            status="failed",
                        )
                        obs_payload = {
                            "tool": "run_tests(auto)",
                            "args": {},
                            "ok": test_res.ok,
                            "observation": test_res.observation,
                            "data": _compact_tool_data("run_tests", test_res.data or {}),
                        }
                        messages.append({"role": "assistant", "content": raw})
                        messages.append({"role": "user", "content": f"OBSERVATION:\n{json.dumps(obs_payload, ensure_ascii=False)}"})
                        messages = self._compress_messages(messages)
                        if state.validation_failures >= MAX_VALIDATION_FAILURES_PER_FILE:
                            return self._finalize_with_report(
                                state,
                                progress_callback=progress_callback,
                                step=step,
                                final_message=(
                                    "Agent stopped: final validation kept failing. "
                                    f"Last test error: {test_res.observation}"
                                ),
                                completion_hint="failed",
                                failure_reason=test_res.observation,
                            )
                        continue

                    run_res = tools.run_project(cancel_checker=cancel_checker)
                    state.tool_history.append(ToolCall(name="run_project(auto)", args={}, observation=run_res.observation))
                    if run_res.ok:
                        state.detected_entrypoint = _norm_rel((run_res.data or {}).get("entrypoint") or state.detected_entrypoint or "")
                        state.entrypoint_type = str((run_res.data or {}).get("entrypoint_type") or state.entrypoint_type or "")
                    run_unknown_entry = (run_res.observation or "").lower().find("no known entrypoint") >= 0
                    if not run_res.ok and (state.project_creation_mode or not run_unknown_entry):
                        state.validation_failures += 1
                        _emit_event(
                            progress_callback,
                            "agent_step",
                            action="FIX",
                            message=f"Startup validation failed: {run_res.observation}",
                            step=step,
                            status="failed",
                        )
                        obs_payload = {
                            "tool": "run_project(auto)",
                            "args": {},
                            "ok": run_res.ok,
                            "observation": run_res.observation,
                            "data": _compact_tool_data("run_project", run_res.data or {}),
                        }
                        messages.append({"role": "assistant", "content": raw})
                        messages.append({"role": "user", "content": f"OBSERVATION:\n{json.dumps(obs_payload, ensure_ascii=False)}"})
                        messages = self._compress_messages(messages)
                        if state.validation_failures >= MAX_VALIDATION_FAILURES_PER_FILE:
                            return self._finalize_with_report(
                                state,
                                progress_callback=progress_callback,
                                step=step,
                                final_message=(
                                    "Agent stopped: startup validation kept failing. "
                                    f"Last error: {run_res.observation}"
                                ),
                                completion_hint="failed",
                                failure_reason=run_res.observation,
                            )
                        continue
                    state.validation_performed = True

                final = parsed["final"]
                done_ok, done_reason = self._evaluate_done_gate(
                    tools,
                    state,
                    progress_callback=progress_callback,
                    step=step,
                )
                if not done_ok:
                    state.visibility_fix_attempts += 1
                    _emit_event(
                        progress_callback,
                        "agent_step",
                        action="FIX",
                        message=f"DONE gate failed: {done_reason}",
                        path=state.detected_entrypoint or None,
                        step=step,
                        status="failed",
                    )
                    if state.visibility_fix_attempts > MAX_VISIBILITY_FIX_ATTEMPTS:
                        return self._finalize_with_report(
                            state,
                            progress_callback=progress_callback,
                            step=step,
                            final_message=(
                                "Agent stopped: completion checks failed repeatedly. "
                                f"Last reason: {done_reason}"
                            ),
                            completion_hint="partial",
                            failure_reason=done_reason,
                        )
                    messages.append({"role": "assistant", "content": raw})
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                "COMPLETION_CHECK_FAILED:\n"
                                f"{done_reason}\n\n"
                                "Do not return FINAL_ANSWER yet. Repair the issue, verify again, then continue."
                            ),
                        }
                    )
                    messages = self._compress_messages(messages)
                    continue
                return self._finalize_with_report(
                    state,
                    progress_callback=progress_callback,
                    step=step,
                    final_message=final,
                    completion_hint="completed",
                )

            thought = parsed["thought"]
            tool_name = parsed["tool"]
            args = parsed["args"]

            state.reasoning_history.append(thought)

            action_label = _tool_action(tool_name)
            status_label = _tool_status(tool_name)
            if status_label:
                _emit_event(progress_callback, "status_change", state=status_label)

            message = tool_name
            if tool_name == "read_file":
                message = f"Reading file: {args.get('path')}"
            elif tool_name == "get_project_symbols":
                message = f"Loading symbol index: {args.get('path') or 'project'}"
            elif tool_name == "analyze_file_structure":
                message = f"Analyzing structure: {args.get('path')}"
            elif tool_name == "choose_hybrid_edit_strategy":
                message = f"Selecting edit strategy: {args.get('path')}"
            elif tool_name == "list_files":
                message = "Scanning project structure..."
            elif tool_name == "search_code":
                message = f"Searching code for: {args.get('query')}"
            elif tool_name == "structured_edit":
                message = f"Applying structured edit: {args.get('path')}"
            elif tool_name == "apply_patch":
                message = f"Editing file: {args.get('path')}"
            elif tool_name == "replace_in_file":
                message = f"Replacing anchor in: {args.get('path')}"
            elif tool_name == "replace_file_safely":
                message = f"Rewriting file: {args.get('path')}"
            elif tool_name == "create_file":
                message = f"Creating file: {args.get('path')}"
            elif tool_name == "delete_file":
                message = f"Deleting file: {args.get('path')}"
            elif tool_name == "run_project":
                message = "Running project validation..."
            elif tool_name == "run_tests":
                message = "Running tests..."
            else:
                message = f"Running tool: {tool_name}"

            path_value = _norm_rel(args.get("path")) if args.get("path") else None
            _emit_event(
                progress_callback,
                "agent_step",
                action=action_label,
                message=message,
                tool=tool_name,
                step=step,
                path=path_value,
                status="running",
            )

            tool_result = self._execute_tool(tools, state, tool_name, args, cancel_checker=cancel_checker)
            self.logger.info("Tool executed | step=%s tool=%s ok=%s", step, tool_name, tool_result.ok)
            state.tool_history.append(ToolCall(name=tool_name, args=args, observation=tool_result.observation))
            state.last_observation = tool_result.observation

            if not tool_result.ok:
                _emit_event(
                    progress_callback,
                    "error",
                    message=tool_result.observation,
                    tool=tool_name,
                    step=step,
                )
                if (tool_result.data or {}).get("patch_failed"):
                    _emit_event(
                        progress_callback,
                        "agent_step",
                        action="PATCH_FAILED",
                        message=tool_result.observation,
                        path=_norm_rel((tool_result.data or {}).get("path") or args.get("path") or ""),
                        step=step,
                        status="failed",
                    )

            if tool_result.ok and tool_name == "analyze_file_structure":
                analyzed_path = _norm_rel((tool_result.data or {}).get("path") or args.get("path") or "")
                language = str((tool_result.data or {}).get("language") or "")
                parser_backend = str((tool_result.data or {}).get("parser_backend") or "fallback")
                _emit_event(
                    progress_callback,
                    "agent_step",
                    action="LANGUAGE_PARSED",
                    message=f"Parsed {analyzed_path or 'file'} as {language or 'text'} ({parser_backend})",
                    path=analyzed_path or None,
                    step=step,
                    status="ok",
                )
                _emit_event(
                    progress_callback,
                    "agent_step",
                    action="STRUCTURE_FOUND",
                    message=f"Structure extracted for {analyzed_path or 'file'}",
                    path=analyzed_path or None,
                    step=step,
                    status="ok",
                )

            if tool_result.ok and tool_name in WRITE_TOOLS:
                result_data = tool_result.data or {}
                path_arg = result_data.get("path") or args.get("path")
                path_value = _norm_rel(path_arg) if path_arg else None
                fallback_used = bool(result_data.get("fallback_used"))
                selected_method = str(result_data.get("edit_method_selected") or tool_name)
                _emit_event(
                    progress_callback,
                    "agent_step",
                    action="EDIT_METHOD_SELECTED",
                    message=f"Method selected: {selected_method}",
                    path=path_value,
                    step=step,
                    status="ok",
                )
                if result_data.get("no_change"):
                    _emit_event(
                        progress_callback,
                        "agent_step",
                        action="NO_CHANGE",
                        message=f"No content change required for {path_value or 'file'}.",
                        path=path_value,
                        step=step,
                        status="ok",
                    )
                if fallback_used:
                    _emit_event(
                        progress_callback,
                        "agent_step",
                        action="FALLBACK_EDIT",
                        message=f"Safe full-file replacement used for {path_value}",
                        path=path_value,
                        step=step,
                        status="ok",
                    )
                    _emit_event(
                        progress_callback,
                        "agent_step",
                        action="FALLBACK_USED",
                        message=f"Fallback method used for {path_value}",
                        path=path_value,
                        step=step,
                        status="ok",
                    )
                for op in (result_data.get("operations_executed") or []):
                    op_name = op.get("operation") if isinstance(op, dict) else ""
                    if not op_name:
                        continue
                    _emit_event(
                        progress_callback,
                        "agent_step",
                        action="EDIT_OPERATION",
                        message=f"Edit operation: {op_name}",
                        path=path_value,
                        step=step,
                        status="ok",
                    )
                    _emit_event(
                        progress_callback,
                        "agent_step",
                        action="OPERATION_EXECUTED",
                        message=f"Executed operation: {op_name}",
                        path=path_value,
                        step=step,
                        status="ok",
                    )
                if tool_name == "apply_patch":
                    diff_source = result_data.get("diff_preview") or args.get("diff", "")
                    added, removed, preview = _diff_preview_stats(diff_source)
                    edit_action = "FALLBACK_EDIT" if fallback_used else "EDIT"
                    _emit_event(progress_callback, "file_edit", action=edit_action, path=path_value, added=added, removed=removed)
                    _emit_event(progress_callback, "diff_update", path=path_value, preview=preview, added=added, removed=removed)
                elif tool_name == "create_file":
                    added, removed, preview = _preview_from_content(args.get("content", ""))
                    _emit_event(progress_callback, "file_edit", action="CREATE", path=path_value, added=added, removed=removed)
                    _emit_event(progress_callback, "diff_update", path=path_value, preview=preview, added=added, removed=removed)
                    if state.project_creation_mode:
                        _emit_event(
                            progress_callback,
                            "agent_step",
                            action="GENERATE",
                            message=f"Generated project file: {path_value}",
                            path=path_value,
                            step=step,
                            status="ok",
                        )
                elif tool_name == "write_file":
                    added, removed, preview = _preview_from_content(args.get("content", ""))
                    _emit_event(progress_callback, "file_edit", action="EDIT", path=path_value, added=added, removed=removed)
                    _emit_event(progress_callback, "diff_update", path=path_value, preview=preview, added=added, removed=removed)
                elif tool_name == "replace_in_file":
                    find_text = str(args.get("find", ""))
                    replace_text = str(args.get("replace", ""))
                    added = len(replace_text.splitlines())
                    removed = len(find_text.splitlines())
                    preview_lines: List[str] = []
                    for ln in find_text.splitlines()[:6]:
                        preview_lines.append(f"-{ln}")
                    for ln in replace_text.splitlines()[:6]:
                        preview_lines.append(f"+{ln}")
                    _emit_event(progress_callback, "file_edit", action="EDIT", path=path_value, added=added, removed=removed)
                    _emit_event(progress_callback, "diff_update", path=path_value, preview="\n".join(preview_lines), added=added, removed=removed)
                elif tool_name == "structured_edit":
                    added = int(result_data.get("lines_added") or 0)
                    removed = int(result_data.get("lines_removed") or 0)
                    _emit_event(progress_callback, "file_edit", action="EDIT", path=path_value, added=added, removed=removed)
                    _emit_event(
                        progress_callback,
                        "diff_update",
                        path=path_value,
                        preview=str(result_data.get("diff_preview") or ""),
                        added=added,
                        removed=removed,
                    )
                elif tool_name == "replace_file_safely":
                    new_lines = result_data.get("new_lines") or len(str(args.get("content", "")).splitlines())
                    prev_lines = result_data.get("prev_lines") or 0
                    edit_action = "FALLBACK_EDIT" if result_data.get("fallback_used") else "EDIT"
                    _emit_event(progress_callback, "file_edit", action=edit_action, path=path_value, added=new_lines, removed=prev_lines)
                    preview = result_data.get("diff_preview") or "\n".join([f"+{ln}" for ln in str(args.get("content", "")).splitlines()[:12]])
                    _emit_event(progress_callback, "diff_update", path=path_value, preview=preview, added=new_lines, removed=prev_lines)
                elif tool_name == "delete_file":
                    _emit_event(progress_callback, "file_edit", action="DELETE", path=path_value)

                if path_value:
                    _emit_event(
                        progress_callback,
                        "agent_step",
                        action="VERIFY",
                        message=f"Verifying edits in {path_value}",
                        path=path_value,
                        step=step,
                        status="running",
                    )
                    verify_result = tools.read_file(path_value)
                    state.tool_history.append(
                        ToolCall(name="read_file(verify)", args={"path": path_value}, observation=verify_result.observation)
                    )
                    if not verify_result.ok:
                        _emit_event(
                            progress_callback,
                            "error",
                            message=f"Verify read failed for {path_value}: {verify_result.observation}",
                            path=path_value,
                            step=step,
                        )
                    else:
                        verify_content = str((verify_result.data or {}).get("content", ""))
                        verify_failed = False
                        if tool_name == "replace_in_file":
                            find_text = str(args.get("find", ""))
                            replace_text = str(args.get("replace", ""))
                            if find_text and find_text in verify_content:
                                verify_failed = True
                                _emit_event(
                                    progress_callback,
                                    "error",
                                    message=f"VERIFY failed: old anchor still present in {path_value}",
                                    path=path_value,
                                    step=step,
                                )
                                _emit_event(
                                    progress_callback,
                                    "agent_step",
                                    action="VERIFY_FAILED",
                                    message=f"Old anchor still present in {path_value}",
                                    path=path_value,
                                    step=step,
                                    status="failed",
                                )
                            if replace_text and replace_text not in verify_content:
                                verify_failed = True
                                _emit_event(
                                    progress_callback,
                                    "error",
                                    message=f"VERIFY failed: expected replacement missing in {path_value}",
                                    path=path_value,
                                    step=step,
                                )
                                _emit_event(
                                    progress_callback,
                                    "agent_step",
                                    action="VERIFY_FAILED",
                                    message=f"Expected replacement missing in {path_value}",
                                    path=path_value,
                                    step=step,
                                    status="failed",
                                )
                        if not verify_failed:
                            _emit_event(
                                progress_callback,
                                "agent_step",
                                action="VERIFY_SUCCESS",
                                message=f"Verification checks passed for {path_value}",
                                path=path_value,
                                step=step,
                                status="ok",
                            )
                    validate = tools.validate_file(path_value)
                    _emit_event(
                        progress_callback,
                        "agent_step",
                        action="TEST",
                        message=f"Validation: {validate.observation}",
                        path=path_value,
                        step=step,
                        status="ok" if validate.ok else "failed",
                    )
                    _emit_event(
                        progress_callback,
                        "agent_step",
                        action="VALIDATION_RESULT",
                        message=validate.observation,
                        path=path_value,
                        step=step,
                        status="ok" if validate.ok else "failed",
                    )
                    if state.project_creation_mode:
                        _emit_event(
                            progress_callback,
                            "agent_step",
                            action="VALIDATE",
                            message=f"Project file validation: {path_value}",
                            path=path_value,
                            step=step,
                            status="ok" if validate.ok else "failed",
                        )
                    state.tool_history.append(
                        ToolCall(name="validate_file", args={"path": path_value}, observation=validate.observation)
                    )
                    if not validate.ok:
                        state.validation_failures += 1
                        state.validation_failures_by_file[path_value] = state.validation_failures_by_file.get(path_value, 0) + 1
                        _emit_event(
                            progress_callback,
                            "agent_step",
                            action="FIX",
                            message=f"Validation failed for {path_value}; retrying with safer strategy.",
                            path=path_value,
                            step=step,
                            status="failed",
                        )
                        if state.validation_failures_by_file[path_value] >= MAX_VALIDATION_FAILURES_PER_FILE:
                            return self._finalize_with_report(
                                state,
                                progress_callback=progress_callback,
                                step=step,
                                final_message=(
                                    f"Agent stopped: validation failed repeatedly for {path_value}. "
                                    f"Last validation error: {validate.observation}"
                                ),
                                completion_hint="failed",
                                failure_reason=validate.observation,
                            )
            elif tool_result.ok and tool_name in {"run_tests", "run_project"}:
                _emit_event(
                    progress_callback,
                    "system_log",
                    message=tool_result.observation,
                    tool=tool_name,
                    step=step,
                )

            if tool_name in WRITE_TOOLS:
                state.total_edit_attempts += 1
                if state.total_edit_attempts > MAX_TOTAL_EDIT_ATTEMPTS:
                    return self._finalize_with_report(
                        state,
                        progress_callback=progress_callback,
                        step=step,
                        final_message=(
                            f"Agent stopped: reached total edit attempt limit ({MAX_TOTAL_EDIT_ATTEMPTS}). "
                            "Edits were failing repeatedly; please narrow the request or inspect the latest error observation."
                        ),
                        completion_hint="failed",
                        failure_reason=f"total edit attempts exceeded ({MAX_TOTAL_EDIT_ATTEMPTS})",
                    )

                if tool_result.ok:
                    state.no_progress_cycles = 0
                    state.last_changes.append(f"{tool_name}: {args}")
                    changed_path = _norm_rel((tool_result.data or {}).get("path"))
                    if changed_path and not (tool_result.data or {}).get("no_change") and changed_path not in state.changed_files:
                        state.changed_files.append(changed_path)
                    if changed_path:
                        if tool_name == "create_file" and changed_path not in state.project_structure:
                            state.project_structure.append(changed_path)
                            state.project_structure.sort()
                        elif tool_name == "delete_file":
                            state.project_structure = [p for p in state.project_structure if _norm_rel(p) != changed_path]
                        # File changed: allow one fresh read if model needs verification.
                        state.read_once_paths.discard(changed_path)
                        state.analyzed_paths.discard(changed_path)
                else:
                    state.no_progress_cycles += 1
                    state.total_retries += 1
                    state.last_changes.append(f"{tool_name} failed: {tool_result.observation}")
                    if state.total_retries > MAX_TOTAL_RETRIES:
                        return self._finalize_with_report(
                            state,
                            progress_callback=progress_callback,
                            step=step,
                            final_message=(
                                f"Agent stopped: retry budget exceeded ({MAX_TOTAL_RETRIES}). "
                                f"Last error: {tool_result.observation}"
                            ),
                            completion_hint="failed",
                            failure_reason=tool_result.observation,
                        )
            else:
                if tool_name in {"list_files", "read_file", "get_project_symbols", "analyze_file_structure", "choose_hybrid_edit_strategy", "search_code"}:
                    state.no_progress_cycles += 1

            obs_payload = self._build_observation_payload(state, tool_name, args, tool_result)

            hint = _edit_strategy_hint(state, args.get("path"))
            if hint:
                obs_payload["strategy_hint"] = hint

            messages.append({"role": "assistant", "content": raw})
            messages.append({"role": "user", "content": f"OBSERVATION:\n{json.dumps(obs_payload, ensure_ascii=False)}"})
            messages = self._compress_messages(messages)
            messages = self._enforce_token_budget(messages, self.system_prompt)

        return self._finalize_with_report(
            state,
            progress_callback=progress_callback,
            step=self.max_steps,
            final_message="Agent stopped: reached max_steps without FINAL_ANSWER.",
            completion_hint="partial",
            failure_reason="reached max_steps",
        )

    def _auto_fallback_replace(
        self,
        tools: AgentTools,
        state: AgentState,
        *,
        source_method: str,
        path: str,
        args: Dict[str, Any],
        prior_error: str,
    ) -> ToolResult:
        normalized_path = _norm_rel(path)
        latest = tools.read_file(normalized_path)
        if not latest.ok:
            return ToolResult(
                False,
                f"{source_method} failed: {prior_error}. Fallback could not read latest file: {latest.observation}",
            )

        latest_sha = (latest.data or {}).get("sha256")
        content_arg = args.get("new_content")
        if content_arg is None:
            content_arg = args.get("content")

        if source_method == "apply_patch":
            build = tools.build_updated_content(
                normalized_path,
                diff=args.get("diff", ""),
                operation=args.get("operation"),
                content=content_arg,
            )
        elif source_method == "replace_in_file":
            build = tools.build_updated_content(
                normalized_path,
                find=args.get("find", ""),
                replace=args.get("replace", ""),
                count=int(args.get("count", 1) or 1),
                content=content_arg,
            )
        else:
            build = tools.build_updated_content(normalized_path, content=content_arg)

        if not build.ok:
            return ToolResult(
                False,
                f"{source_method} failed: {prior_error}. Fallback could not build updated content: {build.observation}",
            )

        build_data = build.data or {}
        if build_data.get("no_change"):
            _record_edit_success(state, normalized_path, source_method, fallback_used=True)
            return ToolResult(
                True,
                f"NO_CHANGE: {normalized_path} already matches requested content.",
                {"path": normalized_path, "no_change": True, "fallback_used": True, "fallback_source": source_method},
            )

        updated = str(build_data.get("updated", ""))
        if not updated.strip():
            return ToolResult(
                False,
                f"{source_method} failed: {prior_error}. Fallback refused to write empty content for {normalized_path}.",
            )

        replace = tools.replace_file_safely(
            path=normalized_path,
            content=updated,
            expected_sha256=latest_sha,
            fallback_source=source_method,
            sha_retry=False,
        )
        replace_observation = (replace.observation or "").lower()
        if (not replace.ok) and ("sha mismatch" in replace_observation):
            # Recover deterministically from concurrent edits:
            # 1) re-read latest, 2) rebuild full content, 3) retry exactly once.
            latest_retry = tools.read_file(normalized_path)
            if latest_retry.ok:
                retry_sha = (latest_retry.data or {}).get("sha256")
                if source_method == "apply_patch":
                    rebuild = tools.build_updated_content(
                        normalized_path,
                        diff=args.get("diff", ""),
                        operation=args.get("operation"),
                        content=content_arg,
                    )
                elif source_method == "replace_in_file":
                    rebuild = tools.build_updated_content(
                        normalized_path,
                        find=args.get("find", ""),
                        replace=args.get("replace", ""),
                        count=int(args.get("count", 1) or 1),
                        content=content_arg,
                    )
                else:
                    rebuild = tools.build_updated_content(normalized_path, content=content_arg)
                if rebuild.ok:
                    retry_updated = str((rebuild.data or {}).get("updated", ""))
                    if retry_updated.strip():
                        replace = tools.replace_file_safely(
                            path=normalized_path,
                            content=retry_updated,
                            expected_sha256=retry_sha,
                            fallback_source=source_method,
                            sha_retry=False,
                        )
        if replace.ok:
            _record_edit_success(state, normalized_path, source_method, fallback_used=True)
            _record_edit_success(state, normalized_path, "replace_file_safely", fallback_used=True)
            data = dict(replace.data or {})
            data["fallback_used"] = True
            data["fallback_source"] = source_method
            return ToolResult(
                True,
                f"FALLBACK_EDIT: Safe full-file replacement used for {normalized_path}.",
                data,
            )

        _record_edit_failure(state, normalized_path, "replace_file_safely", replace.observation)
        return ToolResult(
            False,
            f"{source_method} failed: {prior_error}. Fallback replace_file_safely failed: {replace.observation}",
            {"path": normalized_path, "method": source_method, "patch_failed": True},
        )

    def _execute_tool(self, tools: AgentTools, state: AgentState, name: str, args: Dict[str, Any], cancel_checker=None) -> ToolResult:
        if name == "list_files":
            state.list_files_calls += 1
            state.scan_counter += 1
            if state.scan_counter > SCAN_LIMIT:
                state.project_creation_mode = state.project_creation_mode or not bool(state.project_structure)
                if state.project_creation_mode and TEMPLATE_ENFORCEMENT and AUTO_SCAFFOLD_ENABLED and not state.required_project_files:
                    _, required, _ = _detect_template_and_requirements(state.goal)
                    state.required_project_files = list(required)
                return ToolResult(
                    True,
                    (
                        f"Policy: scan limit reached ({SCAN_LIMIT}). "
                        "Stop scanning and continue workflow."
                    ),
                    {
                        "cached": True,
                        "files": state.project_structure,
                        "scan_limit_reached": True,
                        "project_creation_mode": state.project_creation_mode,
                        "required_files": list(state.required_project_files or []),
                    },
                )
            if state.project_creation_mode and not state.project_structure:
                if TEMPLATE_ENFORCEMENT and AUTO_SCAFFOLD_ENABLED and not state.required_project_files:
                    _, required, _ = _detect_template_and_requirements(state.goal)
                    state.required_project_files = list(required)
                return ToolResult(
                    True,
                    (
                        "Policy: empty project detected. PROJECT_CREATION_MODE active. "
                        "AUTO_SCAFFOLD_ENABLED=false means AGNT will not create files unless the model calls create_file."
                    ),
                    {
                        "cached": True,
                        "files": [],
                        "project_creation_mode": True,
                        "required_files": list(state.required_project_files),
                    },
                )
            if state.project_structure:
                return ToolResult(
                    True,
                    f"Policy: project structure already loaded ({len(state.project_structure)} files). Reusing cached list.",
                    {"cached": True, "files": state.project_structure},
                )
            res = tools.list_files(force_refresh=False)
            if res.ok:
                state.project_structure = (res.data or {}).get("files", [])
                if not state.project_structure:
                    _, required, _ = _detect_template_and_requirements(state.goal)
                    state.project_creation_mode = True
                    state.required_project_files = list(required) if (TEMPLATE_ENFORCEMENT and AUTO_SCAFFOLD_ENABLED) else []
                    data = dict(res.data or {})
                    data["project_creation_mode"] = True
                    data["required_files"] = list(state.required_project_files)
                    return ToolResult(
                        True,
                        (
                            "Listed 0 files. PROJECT_CREATION_MODE enabled in model-driven mode; "
                            "waiting for explicit create_file actions."
                        ),
                        data,
                    )
            return res

        if name == "read_file":
            path = args.get("path")
            normalized_path = _norm_rel(path)
            if not normalized_path:
                return ToolResult(False, "read_file: path is required")

            selected_set = {_norm_rel(p) for p in (state.selected_files or []) if str(p).strip()}
            if selected_set and normalized_path not in selected_set:
                return ToolResult(
                    False,
                    f"Policy: '{normalized_path}' is outside selected_files scope. Read selected files first.",
                )

            if normalized_path in state.read_once_paths:
                state.duplicate_read_skips += 1
                return ToolResult(
                    True,
                    f"Policy: '{normalized_path}' already read in this task and unchanged. Reusing cached context.",
                    {"path": normalized_path, "cached": True, "duplicate_skipped": True},
                )

            if len(state.read_once_paths) >= self.max_unique_reads:
                return ToolResult(
                    False,
                    (
                        f"Policy: unique read_file limit reached ({self.max_unique_reads}) for this task. "
                        "Use already-read files and apply_patch instead of scanning more files."
                    ),
                )

            result = tools.read_file(path=path)
            if result.ok:
                actual_path = _norm_rel((result.data or {}).get("path") or normalized_path)
                if actual_path:
                    state.read_once_paths.add(actual_path)
            return result

        if name == "get_project_symbols":
            normalized_path = _norm_rel(args.get("path") or "")
            if normalized_path:
                return tools.get_project_symbols(path=normalized_path)
            return tools.get_project_symbols(path=None)

        if name == "analyze_file_structure":
            path = args.get("path")
            normalized_path = _norm_rel(path)
            if not normalized_path:
                return ToolResult(False, "analyze_file_structure: path is required")

            selected_set = {_norm_rel(p) for p in (state.selected_files or []) if str(p).strip()}
            if selected_set and normalized_path not in selected_set:
                return ToolResult(
                    False,
                    f"Policy: '{normalized_path}' is outside selected_files scope. Analyze selected files first.",
                )

            result = tools.analyze_file_structure(path=normalized_path)
            if result.ok:
                actual_path = _norm_rel((result.data or {}).get("path") or normalized_path)
                if actual_path:
                    state.analyzed_paths.add(actual_path)
            return result

        if name == "choose_hybrid_edit_strategy":
            path = args.get("path")
            if not path:
                return ToolResult(False, "choose_hybrid_edit_strategy: path is required")
            normalized_path = _norm_rel(path)
            return tools.choose_hybrid_edit_strategy(
                path=normalized_path,
                desired_content=args.get("desired_content"),
                operations=args.get("operations"),
                patch_text=str(args.get("patch_text", "") or ""),
            )

        if name == "structured_edit":
            path = args.get("path")
            if not path:
                return ToolResult(False, "structured_edit: path is required")
            normalized_path = _norm_rel(path)
            economy_violation = self._enforce_economy_single_file(state, normalized_path)
            if economy_violation:
                return economy_violation
            exists = normalized_path in set(state.project_structure or [])
            if exists and normalized_path not in state.read_once_paths:
                return ToolResult(False, f"Policy: must read_file('{path}') before structured_edit on existing files.")
            if self.local_safe_mode and exists and normalized_path not in state.analyzed_paths:
                return ToolResult(
                    False,
                    f"Policy: in LOCAL_SAFE_MODE call analyze_file_structure('{path}') before structured_edit.",
                )

            if _is_method_banned(state, normalized_path, "structured_edit"):
                return self._auto_fallback_replace(
                    tools,
                    state,
                    source_method="structured_edit",
                    path=normalized_path,
                    args=args,
                    prior_error="structured_edit banned after repeated failures",
                )

            operations = args.get("operations")
            if isinstance(operations, str):
                try:
                    operations = json.loads(operations)
                except Exception:
                    operations = None
            if not isinstance(operations, list) or not operations:
                _record_edit_failure(state, normalized_path, "structured_edit", "operations missing")
                return ToolResult(False, "structured_edit: operations must be a non-empty JSON list")

            result = tools.structured_edit(
                path=normalized_path,
                operations=operations,
                expected_sha256=args.get("expected_sha256"),
            )
            if result.ok:
                _record_edit_success(
                    state,
                    normalized_path,
                    "structured_edit",
                    fallback_used=bool((result.data or {}).get("fallback_used")),
                )
                return result

            _record_edit_failure(state, normalized_path, "structured_edit", result.observation)
            if _is_method_banned(state, normalized_path, "structured_edit"):
                return self._auto_fallback_replace(
                    tools,
                    state,
                    source_method="structured_edit",
                    path=normalized_path,
                    args=args,
                    prior_error=result.observation,
                )
            return ToolResult(
                False,
                result.observation,
                {"path": normalized_path, "method": "structured_edit", "patch_failed": True},
            )

        if name == "apply_patch":
            path = args.get("path")
            if not path:
                return ToolResult(False, "apply_patch: path is required")
            normalized_path = _norm_rel(path)
            economy_violation = self._enforce_economy_single_file(state, normalized_path)
            if economy_violation:
                return economy_violation
            exists = normalized_path in set(state.project_structure or [])
            if exists and normalized_path not in state.read_once_paths:
                return ToolResult(False, f"Policy: must read_file('{path}') before apply_patch on existing files.")
            if self.local_safe_mode and len(str(args.get("diff", "") or "")) > 2400 and not args.get("operation"):
                return ToolResult(
                    False,
                    "Policy: LOCAL_SAFE_MODE blocks large free-form diffs. Use analyze_file_structure + structured_edit.",
                )

            if _is_method_banned(state, normalized_path, "apply_patch"):
                return self._auto_fallback_replace(
                    tools,
                    state,
                    source_method="apply_patch",
                    path=normalized_path,
                    args=args,
                    prior_error="apply_patch banned after repeated failures",
                )

            diff_text = str(args.get("diff", "") or "")
            operation = args.get("operation")
            new_content = args.get("new_content")
            if new_content is None:
                new_content = args.get("content")

            if not operation and not diff_text.strip():
                if new_content is None:
                    _record_edit_failure(state, normalized_path, "apply_patch", "diff is empty")
                    return ToolResult(
                        False,
                        f"apply_patch failed: diff is empty for {normalized_path}. Provide operation or desired content.",
                        {"path": normalized_path, "method": "apply_patch", "patch_failed": True},
                    )
                fallback = self._auto_fallback_replace(
                    tools,
                    state,
                    source_method="apply_patch",
                    path=normalized_path,
                    args={"path": normalized_path, "content": new_content},
                    prior_error="diff is empty",
                )
                return fallback

            result = tools.apply_patch(path=normalized_path, diff=diff_text, operation=operation)
            if result.ok:
                _record_edit_success(state, normalized_path, "apply_patch")
                return result

            _record_edit_failure(state, normalized_path, "apply_patch", result.observation)
            msg = (result.observation or "").lower()
            fallback_trigger = (
                _is_method_banned(state, normalized_path, "apply_patch")
                or "context mismatch" in msg
                or "anchor not found" in msg
                or "delete mismatch" in msg
                or "diff is empty" in msg
            )
            if fallback_trigger:
                return self._auto_fallback_replace(
                    tools,
                    state,
                    source_method="apply_patch",
                    path=normalized_path,
                    args=args,
                    prior_error=result.observation,
                )
            return ToolResult(
                False,
                result.observation,
                {"path": normalized_path, "method": "apply_patch", "patch_failed": True},
            )

        if name == "replace_in_file":
            path = args.get("path")
            if not path:
                return ToolResult(False, "replace_in_file: path is required")
            normalized_path = _norm_rel(path)
            economy_violation = self._enforce_economy_single_file(state, normalized_path)
            if economy_violation:
                return economy_violation
            exists = normalized_path in set(state.project_structure or [])
            if exists and normalized_path not in state.read_once_paths:
                return ToolResult(False, f"Policy: must read_file('{path}') before replace_in_file on existing files.")
            if self.local_safe_mode and len(str(args.get("find", "") or "")) > 1600:
                return ToolResult(
                    False,
                    "Policy: LOCAL_SAFE_MODE blocks large anchor replacements. Use structured_edit or replace_file_safely.",
                )

            if _is_method_banned(state, normalized_path, "replace_in_file"):
                return self._auto_fallback_replace(
                    tools,
                    state,
                    source_method="replace_in_file",
                    path=normalized_path,
                    args=args,
                    prior_error="replace_in_file banned after repeated failures",
                )

            result = tools.replace_in_file(
                path=normalized_path,
                find=args.get("find", ""),
                replace=args.get("replace", ""),
                count=int(args.get("count", 1) or 1),
            )
            if result.ok:
                _record_edit_success(state, normalized_path, "replace_in_file")
                return result

            _record_edit_failure(state, normalized_path, "replace_in_file", result.observation)
            msg = (result.observation or "").lower()
            if _is_method_banned(state, normalized_path, "replace_in_file") or "anchor not found" in msg:
                return self._auto_fallback_replace(
                    tools,
                    state,
                    source_method="replace_in_file",
                    path=normalized_path,
                    args=args,
                    prior_error=result.observation,
                )
            return ToolResult(
                False,
                result.observation,
                {"path": normalized_path, "method": "replace_in_file", "patch_failed": True},
            )

        if name == "replace_file_safely":
            path = args.get("path")
            if not path:
                return ToolResult(False, "replace_file_safely: path is required")
            normalized_path = _norm_rel(path)
            economy_violation = self._enforce_economy_single_file(state, normalized_path)
            if economy_violation:
                return economy_violation
            exists = normalized_path in set(state.project_structure or [])
            if exists and normalized_path not in state.read_once_paths:
                return ToolResult(False, f"Policy: must read_file('{path}') before replace_file_safely on existing files.")
            if _is_method_banned(state, normalized_path, "replace_file_safely"):
                return ToolResult(
                    False,
                    (
                        f"Policy: replace_file_safely has failed repeatedly on '{normalized_path}'. "
                        "Stop retrying and provide a clear failure explanation."
                    ),
                )

            result = tools.replace_file_safely(
                path=normalized_path,
                content=args.get("content", ""),
                expected_sha256=args.get("expected_sha256"),
                fallback_source=args.get("fallback_source"),
            )
            if result.ok:
                _record_edit_success(
                    state,
                    normalized_path,
                    "replace_file_safely",
                    fallback_used=bool((result.data or {}).get("fallback_used")),
                )
            else:
                _record_edit_failure(state, normalized_path, "replace_file_safely", result.observation)
            return result

        if name == "create_file":
            path = str(args.get("path") or "")
            economy_violation = self._enforce_economy_single_file(state, path)
            if economy_violation:
                return economy_violation
            allow_new = _goal_explicitly_allows_new_files(state.goal)
            edit_intent = _goal_requires_changes(state.goal) and not allow_new
            project_has_files = bool(state.project_structure)

            if path:
                filename = os.path.basename(path).lower()
                noisy_suffix = any(
                    s in filename
                    for s in ["-new", "_new", "new.", "-improved", "_improved", "-fixed", "_fixed", "v2."]
                )
                if noisy_suffix and not allow_new:
                    return ToolResult(False, f"Policy: avoid creating variant file '{path}'. Modify the original file instead.")

            if edit_intent and project_has_files and not state.project_creation_mode:
                return ToolResult(
                    False,
                    "Policy: create_file is blocked for edit/fix tasks in non-empty projects. Patch existing files instead.",
                )

            return tools.create_file(path=args.get("path"), content=args.get("content", ""))

        if name == "write_file":
            return ToolResult(False, "Policy: write_file is disabled. Use structured_edit/apply_patch or create_file for new files.")

        if name == "delete_file":
            return tools.delete_file(path=args.get("path"))

        if name == "search_code":
            return tools.search_code(query=args.get("query"))

        if name == "run_project":
            result = tools.run_project(cancel_checker=cancel_checker)
            if result.ok:
                state.detected_entrypoint = _norm_rel((result.data or {}).get("entrypoint") or state.detected_entrypoint or "")
                state.entrypoint_type = str((result.data or {}).get("entrypoint_type") or state.entrypoint_type or "")
            return result

        if name == "run_tests":
            return tools.run_tests(cancel_checker=cancel_checker)

        return ToolResult(False, f"Unknown tool: {name}")
