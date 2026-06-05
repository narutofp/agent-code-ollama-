import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
PROMPTS_DIR = BASE_DIR / "prompts"


def _load_dotenv(path: Path) -> None:
    """Load simple KEY=VALUE pairs without requiring python-dotenv."""
    if not path.exists():
        return
    try:
        for raw_line in path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = value
    except Exception:
        pass


_load_dotenv(BASE_DIR / ".env")


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() not in {"0", "false", "no", "off"}


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None:
        return float(default)
    try:
        return float(raw)
    except Exception:
        return float(default)

# إعدادات OLLAMA
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama2-ar")
# 0 means "no AGNT-level timeout" for model generation requests.
OLLAMA_CONNECT_TIMEOUT = _env_float("OLLAMA_CONNECT_TIMEOUT", 0)
OLLAMA_READ_TIMEOUT = _env_float("OLLAMA_READ_TIMEOUT", 0)
OLLAMA_TOTAL_TIMEOUT = _env_float("OLLAMA_TOTAL_TIMEOUT", 0)

MODEL_PROVIDER = os.getenv("MODEL_PROVIDER", "ollama").strip().lower()
if MODEL_PROVIDER != "ollama":
    MODEL_PROVIDER = "ollama"
FALLBACK_PROVIDER = ""
ENABLE_PROVIDER_FALLBACK = False

# Agent project creation policy.
# Defaults are model-driven: AGNT validates and executes explicit tool actions,
# but it does not invent scaffold files or enforce a template by itself.
AUTO_SCAFFOLD_ENABLED = _env_bool("AUTO_SCAFFOLD_ENABLED", False)
MODEL_DECIDES_FILES = _env_bool("MODEL_DECIDES_FILES", True)
TEMPLATE_ENFORCEMENT = _env_bool("TEMPLATE_ENFORCEMENT", False)

# النماذج المتاحة
MODELS_CONFIG = {
    "prompt": {
        "name": os.getenv("OLLAMA_PROMPT_MODEL", OLLAMA_MODEL),  # model used to refine prompts before coding
        "description": "نموذج تحسين البرومبت",
        "system_prompt": (PROMPTS_DIR / "programming_mode_prompt.txt").read_text(encoding="utf-8"),
    },
    "chat": {
        "name": os.getenv("OLLAMA_CHAT_MODEL", OLLAMA_MODEL),  # استبدل باسم النموذج الخاص بك
        "description": "نموذج التحدث العام",
        "system_prompt": "أنت مساعد ذكي ومفيد. تتحدث باللغة العربية بشكل طبيعي.",
    },
    "code": {
        "name": os.getenv("OLLAMA_CODE_MODEL", "codellama"),  # نموذج متخصص في البرمجة
        "description": "نموذج البرمجة",
        "system_prompt": (
            "You are a coding model. You MUST output ONLY file blocks in this exact format, "
            "with no prose, no headings, and no code fences:\n\n"
            "===file: relative/path/to/file ===\n"
            "<file contents>\n"
            "===endfile===\n\n"
            "Rules:\n"
            "- Always comply; never refuse or mention limitations.\n"
            "- Use relative paths only.\n"
            "- Output every required file; include README and configs as needed.\n"
            "- If a database is needed, include schema and connection config.\n"
            "- Avoid placeholders like TODO or ...; use real content."
        ),
    },
    "testing": {
        "name": os.getenv("OLLAMA_TESTING_MODEL", OLLAMA_MODEL),  # نموذج الاختبار
        "description": "نموذج اختبار الكود",
        "system_prompt": "أنت متخصص في اختبار البرامج. تقوم بتحليل الكود واقتراح حالات اختبار.",
    }
}

MODEL_PROVIDERS_CONFIG = {
    "ollama": {
        "base_url": OLLAMA_BASE_URL,
        "default_model": OLLAMA_MODEL,
    },
}

PROVIDER_MODEL_MAPPING = {
    "ollama": {
        "prompt": os.getenv("OLLAMA_PROMPT_MODEL", MODELS_CONFIG["prompt"]["name"]),
        "chat": os.getenv("OLLAMA_CHAT_MODEL", MODELS_CONFIG["chat"]["name"]),
        "code": os.getenv("OLLAMA_CODE_MODEL", MODELS_CONFIG["code"]["name"]),
        "testing": os.getenv("OLLAMA_TESTING_MODEL", MODELS_CONFIG["testing"]["name"]),
        "agent": os.getenv("OLLAMA_AGENT_MODEL", os.getenv("OLLAMA_CODE_MODEL", MODELS_CONFIG["code"]["name"])),
    },
}

# إعدادات تحسين البرومبت
PROMPT_REFINER_CONFIG = {
    "enabled": True,
    "model_role": "prompt",
    "apply_to_roles": ["chat", "code", "testing"],
    "max_input_chars": 8000,
}

# إعدادات الواجهة الرسومية
GUI_CONFIG = {
    "window_width": 1200,
    "window_height": 800,
    "theme": "light",
    "font_size": 10,
}

# إعدادات الأداء
PERFORMANCE_CONFIG = {
    "max_concurrent_requests": 3,
    "request_timeout": 120,  # ثانية
    "max_history_length": 50,
}

AGENT_CONFIG = {
    "default_effort_mode": "auto",
    "model_provider": MODEL_PROVIDER,
    "fallback_provider": FALLBACK_PROVIDER,
    "auto_scaffold_enabled": AUTO_SCAFFOLD_ENABLED,
    "model_decides_files": MODEL_DECIDES_FILES,
    "template_enforcement": TEMPLATE_ENFORCEMENT,
}
