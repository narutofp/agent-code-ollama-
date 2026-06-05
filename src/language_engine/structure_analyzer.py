from __future__ import annotations

import ast
import hashlib
import json
import re
from typing import Any, Dict, List, Optional, Tuple

from src.app_logging import get_logger
from src.language_engine.language_parser import LanguageParser


def _line_starts(text: str) -> List[int]:
    starts = [0]
    for i, ch in enumerate(text):
        if ch == "\n":
            starts.append(i + 1)
    return starts


def _line_for_offset(starts: List[int], offset: int) -> int:
    if not starts:
        return 1
    lo = 0
    hi = len(starts) - 1
    target = max(0, int(offset))
    while lo <= hi:
        mid = (lo + hi) // 2
        if starts[mid] <= target:
            lo = mid + 1
        else:
            hi = mid - 1
    return max(1, hi + 1)


class StructureAnalyzer:
    """
    Multi-language structure extractor.
    Uses tree-sitter when available; falls back to language-specific heuristics.
    """

    def __init__(self, parser: Optional[LanguageParser] = None):
        self.logger = get_logger("ai_agnt.structure_analyzer")
        self.parser = parser or LanguageParser()

    def analyze(self, path: str, content: str) -> Dict[str, Any]:
        parse_result = self.parser.parse(path, content or "")
        language = parse_result.language
        text = content or ""
        source = parse_result.source_bytes

        structure: Dict[str, Any] = {
            "path": path,
            "language": language,
            "parser_backend": parse_result.parser_backend,
            "sha256": hashlib.sha256(source).hexdigest(),
            "size": len(source),
            "lines": len(text.splitlines()),
            "functions": [],
            "classes": [],
            "imports": [],
            "sections": [],
            "blocks": [],
            "selectors": [],
            "json_keys": [],
        }

        if parse_result.tree is not None:
            try:
                self._analyze_with_tree(path, text, parse_result.tree, structure)
            except Exception:
                self.logger.exception("Tree-sitter analysis failed for %s; falling back.", path)
                self._analyze_fallback(path, text, structure)
        else:
            self._analyze_fallback(path, text, structure)

        structure["dependencies"] = sorted({item.get("name", "") for item in structure["imports"] if item.get("name")})
        return structure

    def _analyze_with_tree(self, path: str, text: str, tree: Any, structure: Dict[str, Any]) -> None:
        language = structure.get("language", "text")
        root = tree.root_node
        starts = _line_starts(text)
        source = text.encode("utf-8", errors="ignore")

        def add_range(bucket: str, name: str, node: Any):
            if not name:
                return
            start_line = int(getattr(node, "start_point", (0, 0))[0]) + 1
            end_line = int(getattr(node, "end_point", (0, 0))[0]) + 1
            structure[bucket].append(
                {
                    "name": name,
                    "start_line": start_line,
                    "end_line": max(start_line, end_line),
                }
            )

        def node_text(node: Any) -> str:
            if node is None:
                return ""
            return source[int(node.start_byte): int(node.end_byte)].decode("utf-8", errors="ignore")

        def walk(node: Any):
            yield node
            for child in getattr(node, "children", []) or []:
                yield from walk(child)

        for node in walk(root):
            ntype = str(getattr(node, "type", ""))

            if language == "python":
                if ntype == "function_definition":
                    name_node = node.child_by_field_name("name")
                    add_range("functions", node_text(name_node), node)
                    add_range("blocks", node_text(name_node), node)
                elif ntype == "class_definition":
                    name_node = node.child_by_field_name("name")
                    add_range("classes", node_text(name_node), node)
                    add_range("blocks", node_text(name_node), node)
                elif ntype in {"import_statement", "import_from_statement"}:
                    raw = " ".join(node_text(node).split())
                    structure["imports"].append({"name": raw, "start_line": node.start_point[0] + 1, "end_line": node.end_point[0] + 1})

            elif language in {"javascript", "typescript"}:
                if ntype in {"function_declaration", "method_definition"}:
                    name_node = node.child_by_field_name("name")
                    add_range("functions", node_text(name_node), node)
                    add_range("blocks", node_text(name_node), node)
                elif ntype == "class_declaration":
                    name_node = node.child_by_field_name("name")
                    add_range("classes", node_text(name_node), node)
                    add_range("blocks", node_text(name_node), node)
                elif ntype == "import_statement":
                    raw = " ".join(node_text(node).split())
                    structure["imports"].append({"name": raw, "start_line": node.start_point[0] + 1, "end_line": node.end_point[0] + 1})

            elif language == "json":
                if ntype == "pair":
                    key_node = node.child_by_field_name("key")
                    key = node_text(key_node).strip().strip('"')
                    if key:
                        structure["json_keys"].append(key)
                        add_range("blocks", key, node)

        if language in {"html", "css"}:
            # HTML/CSS extraction is more reliable via regex fallback in this codebase.
            self._extract_html_css_fallback(text, structure, starts)

        # De-duplicate and sort.
        for bucket in ("functions", "classes", "imports", "sections", "blocks", "selectors"):
            items = structure.get(bucket, [])
            if not isinstance(items, list):
                continue
            seen = set()
            normalized = []
            for item in items:
                sig = (item.get("name"), item.get("start_line"), item.get("end_line"))
                if sig in seen:
                    continue
                seen.add(sig)
                normalized.append(item)
            normalized.sort(key=lambda x: (x.get("start_line", 0), x.get("name", "")))
            structure[bucket] = normalized

        if structure.get("json_keys"):
            structure["json_keys"] = sorted(set(structure["json_keys"]))

    def _analyze_fallback(self, path: str, text: str, structure: Dict[str, Any]) -> None:
        language = structure.get("language", "text")
        if language == "python":
            self._fallback_python(text, structure)
            return
        if language in {"javascript", "typescript"}:
            self._fallback_javascript(text, structure)
            return
        if language in {"html", "css"}:
            starts = _line_starts(text)
            self._extract_html_css_fallback(text, structure, starts)
            return
        if language == "json":
            self._fallback_json(text, structure)
            return
        self._fallback_text(text, structure)

    def _fallback_python(self, text: str, structure: Dict[str, Any]) -> None:
        try:
            tree = ast.parse(text or "")
        except Exception:
            self._fallback_text(text, structure)
            return

        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                structure["functions"].append(
                    {
                        "name": node.name,
                        "start_line": int(getattr(node, "lineno", 1)),
                        "end_line": int(getattr(node, "end_lineno", getattr(node, "lineno", 1))),
                    }
                )
            elif isinstance(node, ast.ClassDef):
                structure["classes"].append(
                    {
                        "name": node.name,
                        "start_line": int(getattr(node, "lineno", 1)),
                        "end_line": int(getattr(node, "end_lineno", getattr(node, "lineno", 1))),
                    }
                )
            elif isinstance(node, ast.Import):
                names = ", ".join(alias.name for alias in node.names)
                structure["imports"].append({"name": f"import {names}", "start_line": node.lineno, "end_line": node.lineno})
            elif isinstance(node, ast.ImportFrom):
                names = ", ".join(alias.name for alias in node.names)
                module = node.module or ""
                structure["imports"].append({"name": f"from {module} import {names}", "start_line": node.lineno, "end_line": node.lineno})

        structure["blocks"] = sorted(structure["functions"] + structure["classes"], key=lambda x: x.get("start_line", 0))

    def _fallback_javascript(self, text: str, structure: Dict[str, Any]) -> None:
        lines = text.splitlines()

        for i, line in enumerate(lines, start=1):
            m = re.search(r"\bimport\s+.*\s+from\s+['\"][^'\"]+['\"]", line)
            if m:
                structure["imports"].append({"name": " ".join(m.group(0).split()), "start_line": i, "end_line": i})
            m2 = re.search(r"\bimport\s+['\"][^'\"]+['\"]", line)
            if m2:
                structure["imports"].append({"name": " ".join(m2.group(0).split()), "start_line": i, "end_line": i})

            fn = re.search(r"\bfunction\s+([A-Za-z_]\w*)\s*\(", line)
            if fn:
                structure["functions"].append({"name": fn.group(1), "start_line": i, "end_line": i})
            arrow = re.search(r"\b([A-Za-z_]\w*)\s*=\s*\([^)]*\)\s*=>", line)
            if arrow:
                structure["functions"].append({"name": arrow.group(1), "start_line": i, "end_line": i})
            cls = re.search(r"\bclass\s+([A-Za-z_]\w*)\b", line)
            if cls:
                structure["classes"].append({"name": cls.group(1), "start_line": i, "end_line": i})

        structure["blocks"] = sorted(structure["functions"] + structure["classes"], key=lambda x: x.get("start_line", 0))

    def _extract_html_css_fallback(self, text: str, structure: Dict[str, Any], starts: Optional[List[int]] = None) -> None:
        starts = starts or _line_starts(text)
        if structure.get("language") == "html":
            for m in re.finditer(r"<(section|div|main|form)\b([^>]*)>", text or "", re.IGNORECASE):
                tag = m.group(1).lower()
                attrs = m.group(2) or ""
                id_m = re.search(r'\bid\s*=\s*["\']([^"\']+)["\']', attrs, re.IGNORECASE)
                cls_m = re.search(r'\bclass\s*=\s*["\']([^"\']+)["\']', attrs, re.IGNORECASE)
                name = id_m.group(1) if id_m else (cls_m.group(1).split()[0] if cls_m else tag)
                line = _line_for_offset(starts, m.start())
                structure["sections"].append({"name": name, "start_line": line, "end_line": line})
                structure["blocks"].append({"name": f"{tag}:{name}", "start_line": line, "end_line": line})
        elif structure.get("language") == "css":
            for m in re.finditer(r"([^{]+)\{", text or ""):
                selector = " ".join(m.group(1).split()).strip()
                if not selector:
                    continue
                line = _line_for_offset(starts, m.start())
                structure["selectors"].append({"name": selector, "start_line": line, "end_line": line})
                structure["blocks"].append({"name": selector, "start_line": line, "end_line": line})

    def _fallback_json(self, text: str, structure: Dict[str, Any]) -> None:
        try:
            parsed = json.loads(text or "{}")
        except Exception:
            return
        if isinstance(parsed, dict):
            keys = sorted(parsed.keys())
            structure["json_keys"] = keys
            for idx, key in enumerate(keys, start=1):
                structure["blocks"].append({"name": str(key), "start_line": idx, "end_line": idx})

    def _fallback_text(self, text: str, structure: Dict[str, Any]) -> None:
        lines = text.splitlines()
        block_lines: List[Tuple[str, int]] = []
        for i, line in enumerate(lines, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            if stripped.startswith(("def ", "class ", "function ", "import ", "from ")):
                block_lines.append((stripped[:120], i))
        for name, line in block_lines[:200]:
            structure["blocks"].append({"name": name, "start_line": line, "end_line": line})
