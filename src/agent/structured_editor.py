from __future__ import annotations

import ast
import json
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple


@dataclass
class StructuredEditResult:
    ok: bool
    updated_content: str
    operations_executed: List[Dict[str, Any]]
    verification: Dict[str, Any]
    error: Optional[str] = None


def _line_starts(text: str) -> List[int]:
    starts = [0]
    for i, ch in enumerate(text):
        if ch == "\n":
            starts.append(i + 1)
    return starts


def _offset_for_line_col(text: str, line: int, col: int = 0) -> int:
    starts = _line_starts(text)
    idx = max(1, int(line)) - 1
    if idx >= len(starts):
        return len(text)
    return min(len(text), starts[idx] + max(0, int(col)))


def _python_symbols(content: str) -> Dict[str, List[Dict[str, Any]]]:
    classes: List[Dict[str, Any]] = []
    functions: List[Dict[str, Any]] = []
    try:
        tree = ast.parse(content or "")
    except Exception:
        return {"classes": classes, "functions": functions}

    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            start = getattr(node, "lineno", None)
            end = getattr(node, "end_lineno", start)
            if start:
                classes.append({"name": node.name, "start_line": start, "end_line": end or start})
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            start = getattr(node, "lineno", None)
            end = getattr(node, "end_lineno", start)
            if start:
                functions.append({"name": node.name, "start_line": start, "end_line": end or start})

    return {"classes": sorted(classes, key=lambda x: x["start_line"]), "functions": sorted(functions, key=lambda x: x["start_line"])}


def _js_functions(content: str) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for m in re.finditer(r"\bfunction\s+([A-Za-z_]\w*)\s*\(", content or ""):
        out.append({"name": m.group(1), "offset": m.start()})
    for m in re.finditer(r"\b([A-Za-z_]\w*)\s*=\s*\([^)]*\)\s*=>", content or ""):
        out.append({"name": m.group(1), "offset": m.start()})
    return sorted(out, key=lambda x: x["offset"])


def _css_selectors(content: str) -> List[str]:
    selectors: List[str] = []
    for m in re.finditer(r"([^{]+)\{", content or ""):
        sel = " ".join(m.group(1).split()).strip()
        if sel and len(sel) < 120:
            selectors.append(sel)
    return selectors[:200]


def _html_sections(content: str) -> List[Dict[str, Any]]:
    sections: List[Dict[str, Any]] = []
    text = content or ""
    pattern = re.compile(r"<(section|div|main|form)([^>]*)>", re.IGNORECASE)
    for m in pattern.finditer(text):
        tag = m.group(1).lower()
        attrs = m.group(2) or ""
        id_m = re.search(r'\bid\s*=\s*["\']([^"\']+)["\']', attrs, re.IGNORECASE)
        cls_m = re.search(r'\bclass\s*=\s*["\']([^"\']+)["\']', attrs, re.IGNORECASE)
        name = id_m.group(1) if id_m else (cls_m.group(1).split()[0] if cls_m else "")
        sections.append({"tag": tag, "name": name, "start_offset": m.start()})
    return sections[:300]


def analyze_structure(path: str, content: str) -> Dict[str, Any]:
    lower = (path or "").lower()
    ext = lower.rsplit(".", 1)[-1] if "." in lower else ""
    out: Dict[str, Any] = {"path": path, "type": ext, "size": len(content or ""), "lines": len((content or "").splitlines())}

    if ext == "py":
        out.update(_python_symbols(content))
    elif ext in {"js", "mjs", "cjs", "ts", "tsx", "jsx"}:
        out["functions"] = _js_functions(content)
    elif ext in {"json"}:
        try:
            parsed = json.loads(content or "{}")
            if isinstance(parsed, dict):
                out["top_keys"] = sorted(list(parsed.keys()))[:300]
            else:
                out["top_keys"] = []
        except Exception:
            out["top_keys"] = []
    elif ext in {"css", "scss"}:
        out["selectors"] = _css_selectors(content)
    elif ext in {"html", "htm"}:
        out["sections"] = _html_sections(content)
    else:
        # generic fallback summary
        out["head"] = "\n".join((content or "").splitlines()[:30])
    return out


def _find_html_anchor_block(text: str, anchor_name: str, anchor_type: str = "section") -> Optional[Tuple[int, int]]:
    src = text or ""
    name = (anchor_name or "").strip()
    if not name:
        return None

    tag_order = [anchor_type, "section", "main", "div", "form"]
    tag_order = [t for t in tag_order if t]
    for tag in tag_order:
        open_pat = re.compile(
            rf"<{re.escape(tag)}\b[^>]*(id|class)\s*=\s*['\"][^'\"]*{re.escape(name)}[^'\"]*['\"][^>]*>",
            re.IGNORECASE,
        )
        m = open_pat.search(src)
        if not m:
            continue
        open_start = m.start()
        open_end = m.end()
        close_pat = re.compile(rf"</{re.escape(tag)}\s*>", re.IGNORECASE)
        close_m = close_pat.search(src, open_end)
        if close_m:
            return open_start, close_m.end()
        return open_start, open_end
    return None


def _replace_python_function(content: str, func_name: str, new_block: str) -> Tuple[bool, str]:
    text = content or ""
    symbols = _python_symbols(text)
    for item in symbols.get("functions", []):
        if item.get("name") != func_name:
            continue
        start = _offset_for_line_col(text, int(item["start_line"]), 0)
        end = _offset_for_line_col(text, int(item["end_line"]) + 1, 0)
        updated = text[:start] + (new_block or "") + ("\n" if new_block and not new_block.endswith("\n") else "") + text[end:]
        return True, updated
    return False, text


def _replace_python_class(content: str, class_name: str, new_block: str) -> Tuple[bool, str]:
    text = content or ""
    symbols = _python_symbols(text)
    for item in symbols.get("classes", []):
        if item.get("name") != class_name:
            continue
        start = _offset_for_line_col(text, int(item["start_line"]), 0)
        end = _offset_for_line_col(text, int(item["end_line"]) + 1, 0)
        updated = text[:start] + (new_block or "") + ("\n" if new_block and not new_block.endswith("\n") else "") + text[end:]
        return True, updated
    return False, text


def _update_json_key(content: str, key_path: str, value: Any) -> Tuple[bool, str]:
    try:
        parsed = json.loads(content or "{}")
    except Exception:
        return False, content
    if not isinstance(parsed, dict):
        return False, content

    keys = [k for k in str(key_path or "").split(".") if k]
    if not keys:
        return False, content
    cur: Any = parsed
    for k in keys[:-1]:
        if k not in cur or not isinstance(cur[k], dict):
            cur[k] = {}
        cur = cur[k]
    cur[keys[-1]] = value
    return True, json.dumps(parsed, ensure_ascii=False, indent=2) + "\n"


def validate_layout_visibility(content: str) -> Dict[str, Any]:
    text = content or ""
    warnings: List[str] = []
    low = text.lower()
    if "margin-top:-" in low or "margin-left:-" in low or "margin-right:-" in low or "margin-bottom:-" in low:
        warnings.append("negative margin detected")
    if re.search(r"\bdisplay\s*:\s*none\b", low):
        warnings.append("display:none detected")
    if re.search(r"\bvisibility\s*:\s*hidden\b", low):
        warnings.append("visibility:hidden detected")
    if re.search(r"\bopacity\s*:\s*0(\.0+)?\b", low):
        warnings.append("opacity:0 detected")
    if re.search(r"\bz-index\s*:\s*-\d+", low):
        warnings.append("negative z-index detected")
    if re.search(r"\bposition\s*:\s*absolute\b", low) and re.search(r"\btop\s*:\s*-\d", low):
        warnings.append("absolute positioned element with negative top")
    return {"ok": not warnings, "warnings": warnings}


def execute_operations(path: str, content: str, operations: List[Dict[str, Any]]) -> StructuredEditResult:
    text = content or ""
    ops = operations or []
    executed: List[Dict[str, Any]] = []
    expected_snippets: List[str] = []

    for raw in ops:
        op = dict(raw or {})
        name = str(op.get("operation") or "").strip().lower()
        if not name:
            continue

        if name == "insert_after":
            anchor_name = str(op.get("anchor_name") or op.get("anchor") or "")
            anchor_type = str(op.get("anchor_type") or "section")
            block = _find_html_anchor_block(text, anchor_name, anchor_type=anchor_type)
            if not block:
                return StructuredEditResult(False, content, executed, {"ok": False}, f"insert_after anchor not found: {anchor_name}")
            _, end = block
            insert = str(op.get("content") or "")
            text = text[:end] + ("\n" if not text[:end].endswith("\n") else "") + insert + ("\n" if insert and not insert.endswith("\n") else "") + text[end:]
            expected_snippets.append(insert.strip()[:120])
            executed.append({"operation": name, "anchor": anchor_name})

        elif name == "insert_before":
            anchor_name = str(op.get("anchor_name") or op.get("anchor") or "")
            anchor_type = str(op.get("anchor_type") or "section")
            block = _find_html_anchor_block(text, anchor_name, anchor_type=anchor_type)
            if not block:
                return StructuredEditResult(False, content, executed, {"ok": False}, f"insert_before anchor not found: {anchor_name}")
            start, _ = block
            insert = str(op.get("content") or "")
            text = text[:start] + insert + ("\n" if insert and not insert.endswith("\n") else "") + text[start:]
            expected_snippets.append(insert.strip()[:120])
            executed.append({"operation": name, "anchor": anchor_name})

        elif name == "replace_block":
            block_type = str(op.get("block_type") or "")
            block_name = str(op.get("block_name") or op.get("anchor_name") or "")
            new_content = str(op.get("content") or "")
            ok = False
            if (path or "").lower().endswith(".py"):
                if block_type == "class":
                    ok, text = _replace_python_class(text, block_name, new_content)
                else:
                    ok, text = _replace_python_function(text, block_name, new_content)
            elif (path or "").lower().endswith((".html", ".htm")):
                blk = _find_html_anchor_block(text, block_name, anchor_type=block_type or "section")
                if blk:
                    s, e = blk
                    text = text[:s] + new_content + ("\n" if new_content and not new_content.endswith("\n") else "") + text[e:]
                    ok = True
            if not ok:
                return StructuredEditResult(False, content, executed, {"ok": False}, f"replace_block target not found: {block_name}")
            expected_snippets.append(new_content.strip()[:120])
            executed.append({"operation": name, "target": block_name})

        elif name == "append_to_file":
            append_content = str(op.get("content") or "")
            if text and not text.endswith("\n"):
                text += "\n"
            text += append_content
            if append_content and not append_content.endswith("\n"):
                text += "\n"
            expected_snippets.append(append_content.strip()[:120])
            executed.append({"operation": name})

        elif name == "remove_block":
            anchor_name = str(op.get("anchor_name") or op.get("anchor") or "")
            anchor_type = str(op.get("anchor_type") or "section")
            blk = _find_html_anchor_block(text, anchor_name, anchor_type=anchor_type)
            if not blk:
                return StructuredEditResult(False, content, executed, {"ok": False}, f"remove_block target not found: {anchor_name}")
            s, e = blk
            text = text[:s] + text[e:]
            executed.append({"operation": name, "target": anchor_name})

        elif name == "update_json_key":
            key_path = str(op.get("key_path") or op.get("key") or "")
            ok, updated = _update_json_key(text, key_path, op.get("value"))
            if not ok:
                return StructuredEditResult(False, content, executed, {"ok": False}, f"update_json_key failed for {key_path}")
            text = updated
            executed.append({"operation": name, "target": key_path})

        elif name == "add_function":
            func_content = str(op.get("content") or "")
            if text and not text.endswith("\n"):
                text += "\n"
            text += func_content
            if func_content and not func_content.endswith("\n"):
                text += "\n"
            expected_snippets.append(func_content.strip()[:120])
            executed.append({"operation": name})

        elif name == "replace_function":
            fn_name = str(op.get("function_name") or op.get("anchor_name") or "")
            ok, updated = _replace_python_function(text, fn_name, str(op.get("content") or ""))
            if not ok:
                return StructuredEditResult(False, content, executed, {"ok": False}, f"replace_function target not found: {fn_name}")
            text = updated
            expected_snippets.append(str(op.get("content") or "").strip()[:120])
            executed.append({"operation": name, "target": fn_name})

        else:
            return StructuredEditResult(False, content, executed, {"ok": False}, f"unsupported operation: {name}")

    verification: Dict[str, Any] = {"ok": True, "expected_checks": []}
    if not text.strip():
        verification["ok"] = False
        verification["reason"] = "file became empty"
        return StructuredEditResult(False, content, executed, verification, "resulting file is empty")

    for snip in expected_snippets:
        if not snip:
            continue
        exists = snip in text
        verification["expected_checks"].append({"snippet": snip, "exists": exists})
        if not exists:
            verification["ok"] = False

    lower = (path or "").lower()
    if lower.endswith(".py"):
        try:
            ast.parse(text)
        except Exception as exc:
            verification["ok"] = False
            verification["syntax_error"] = str(exc)
    elif lower.endswith(".json"):
        try:
            json.loads(text)
        except Exception as exc:
            verification["ok"] = False
            verification["json_error"] = str(exc)
    elif lower.endswith((".html", ".htm")):
        low = text.lower()
        if "<html" not in low and "<body" not in low and "<!doctype html" not in low:
            verification["ok"] = False
            verification["html_error"] = "missing basic html/body structure"
        layout = validate_layout_visibility(text)
        verification["layout"] = layout
        if not layout.get("ok", True):
            verification["ok"] = False

    if not verification.get("ok", False):
        return StructuredEditResult(False, content, executed, verification, "verification failed")
    return StructuredEditResult(True, text, executed, verification)
