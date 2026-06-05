from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

from src.app_logging import get_logger


@dataclass
class ParseResult:
    language: str
    parser_backend: str
    tree: Optional[Any]
    source_bytes: bytes
    error: Optional[str] = None


class LanguageParser:
    """
    Tree-sitter based parser with graceful fallback when language bindings are absent.
    """

    SUPPORTED_LANGS: Dict[str, str] = {
        ".py": "python",
        ".js": "javascript",
        ".mjs": "javascript",
        ".cjs": "javascript",
        ".ts": "typescript",
        ".tsx": "typescript",
        ".jsx": "javascript",
        ".html": "html",
        ".htm": "html",
        ".css": "css",
        ".json": "json",
        ".cpp": "cpp",
        ".cc": "cpp",
        ".cxx": "cpp",
        ".java": "java",
        ".go": "go",
    }

    def __init__(self):
        self.logger = get_logger("ai_agnt.language_parser")
        self._parser_cls = None
        self._language_modules: Dict[str, Any] = {}
        self._parsers: Dict[str, Any] = {}
        self._tree_sitter_ready = False
        self._load_tree_sitter()

    @property
    def tree_sitter_ready(self) -> bool:
        return self._tree_sitter_ready

    def detect_language(self, path: str) -> str:
        ext = Path(str(path or "")).suffix.lower()
        return self.SUPPORTED_LANGS.get(ext, "text")

    def parse(self, path: str, content: str) -> ParseResult:
        language = self.detect_language(path)
        source_bytes = (content or "").encode("utf-8", errors="ignore")
        if not self._tree_sitter_ready:
            return ParseResult(language=language, parser_backend="fallback", tree=None, source_bytes=source_bytes)
        parser = self._get_parser(language)
        if parser is None:
            return ParseResult(language=language, parser_backend="fallback", tree=None, source_bytes=source_bytes)
        try:
            tree = parser.parse(source_bytes)
            return ParseResult(language=language, parser_backend="tree-sitter", tree=tree, source_bytes=source_bytes)
        except Exception as exc:
            self.logger.exception("Tree-sitter parse failed for %s", path)
            return ParseResult(
                language=language,
                parser_backend="fallback",
                tree=None,
                source_bytes=source_bytes,
                error=str(exc),
            )

    def _load_tree_sitter(self) -> None:
        try:
            from tree_sitter import Parser  # type: ignore

            self._parser_cls = Parser
            self._tree_sitter_ready = True
        except Exception:
            self._tree_sitter_ready = False
            self.logger.info("Tree-sitter runtime not available; using fallback parser mode.")
            return

        modules = {
            "python": "tree_sitter_python",
            "javascript": "tree_sitter_javascript",
            "typescript": "tree_sitter_typescript",
            "html": "tree_sitter_html",
            "css": "tree_sitter_css",
            "json": "tree_sitter_json",
            "cpp": "tree_sitter_cpp",
            "java": "tree_sitter_java",
            "go": "tree_sitter_go",
        }
        for lang, mod_name in modules.items():
            try:
                module = __import__(mod_name)
                self._language_modules[lang] = module
            except Exception:
                continue

        if not self._language_modules:
            self.logger.info("No language bindings detected for tree-sitter; falling back to regex/AST.")

    def _resolve_language_object(self, language: str) -> Optional[Any]:
        module = self._language_modules.get(language)
        if module is None:
            return None

        # Most bindings expose language().
        if hasattr(module, "language"):
            try:
                return module.language()
            except Exception:
                pass

        # tree_sitter_typescript may expose language_typescript()/language_tsx().
        if language == "typescript":
            for attr in ("language_typescript", "language_tsx"):
                if hasattr(module, attr):
                    try:
                        return getattr(module, attr)()
                    except Exception:
                        continue

        return None

    def _get_parser(self, language: str) -> Optional[Any]:
        if language in self._parsers:
            return self._parsers[language]
        if not self._tree_sitter_ready or self._parser_cls is None:
            return None
        language_obj = self._resolve_language_object(language)
        if language_obj is None:
            return None

        parser = self._parser_cls()
        try:
            # Newer API
            parser.language = language_obj
        except Exception:
            try:
                # Older API
                parser.set_language(language_obj)
            except Exception:
                return None

        self._parsers[language] = parser
        return parser
