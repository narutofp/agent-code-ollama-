from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

from src.validators.syntax_validator import SyntaxValidationEngine


@dataclass
class ValidationResult:
    ok: bool
    message: str
    details: Dict[str, object]


class EditValidationEngine:
    def __init__(self, syntax_validator: Optional[SyntaxValidationEngine] = None):
        self.syntax_validator = syntax_validator or SyntaxValidationEngine()

    def verify_content(self, content: str, *, required_snippets: Optional[List[str]] = None, forbidden_snippets: Optional[List[str]] = None) -> ValidationResult:
        text = str(content or "")
        required = [s for s in (required_snippets or []) if s]
        forbidden = [s for s in (forbidden_snippets or []) if s]
        missing = [s for s in required if s not in text]
        present_forbidden = [s for s in forbidden if s in text]
        if not text.strip():
            return ValidationResult(False, "Resulting content is empty.", {"missing": missing, "forbidden_present": present_forbidden})
        if missing:
            return ValidationResult(False, "Required snippets missing after edit.", {"missing": missing, "forbidden_present": present_forbidden})
        if present_forbidden:
            return ValidationResult(False, "Forbidden snippets still present after edit.", {"missing": missing, "forbidden_present": present_forbidden})
        return ValidationResult(True, "Verification checks passed.", {"missing": [], "forbidden_present": []})

    def validate_syntax_for_path(self, path: str, content: str) -> ValidationResult:
        result = self.syntax_validator.validate_text_for_path(path, content)
        return ValidationResult(bool(result.get("ok", False)), str(result.get("message", "")), dict(result))
