import requests
import json
import asyncio
import aiohttp
import os
import re
import traceback
from typing import Optional, List
from langdetect import detect, LangDetectException
from config.settings import (
    MODEL_PROVIDER,
    OLLAMA_BASE_URL,
    MODELS_CONFIG,
    PROMPT_REFINER_CONFIG,
    AGENT_CONFIG,
    PROVIDER_MODEL_MAPPING,
)
from src.app_logging import get_logger
from src.path_safety import safe_join_project
from src.project_builder import ProjectPlanner, ScaffoldGenerator, CodeGenerator, ProjectValidationRunner
from src.providers import ProviderError, ProviderManager


class OllamaClient:
    """Ø¹Ù…ÙŠÙ„ Ù„Ù„Ø§ØªØµØ§Ù„ Ø¨Ù€ OLLAMA Ù…Ø­Ù„ÙŠØ§"""
    
    def __init__(self, base_url: str = OLLAMA_BASE_URL):
        self.logger = get_logger("ai_agnt.ollama_client")
        self.base_url = base_url
        self.session: Optional[aiohttp.ClientSession] = None
        
    async def init_session(self):
        """ØªÙ‡ÙŠØ¦Ø© Ø¬Ù„Ø³Ø© aiohttp"""
        if self.session is None:
            self.session = aiohttp.ClientSession()
    
    async def close_session(self):
        """Ø¥ØºÙ„Ø§Ù‚ Ø§Ù„Ø¬Ù„Ø³Ø©"""
        if self.session:
            await self.session.close()
            self.session = None
    
    def is_running(self) -> bool:
        """Ø§Ù„ØªØ­Ù‚Ù‚ Ù…Ù† Ø£Ù† OLLAMA ÙŠØ¹Ù…Ù„"""
        try:
            response = requests.get(f"{self.base_url}/api/tags", timeout=5)
            return response.status_code == 200
        except Exception:
            self.logger.exception("Ollama availability check failed")
            return False
    
    async def get_models(self) -> List[str]:
        """Ø§Ù„Ø­ØµÙˆÙ„ Ø¹Ù„Ù‰ Ù‚Ø§Ø¦Ù…Ø© Ø§Ù„Ù†Ù…Ø§Ø°Ø¬ Ø§Ù„Ù…ØªØ§Ø­Ø©"""
        try:
            await self.init_session()
            # Try multiple possible endpoints to be resilient to API differences
            endpoints = ["/api/models", "/models", "/api/tags"]
            for ep in endpoints:
                async with self.session.get(f"{self.base_url}{ep}") as response:
                    if response.status == 200:
                        data = await response.json()
                        # data may be a list or dict
                        if isinstance(data, list):
                            # assume list of model names or dicts with 'name'
                            results = []
                            for item in data:
                                if isinstance(item, str):
                                    results.append(item)
                                elif isinstance(item, dict) and "name" in item:
                                    results.append(item["name"])
                            if results:
                                return results
                        elif isinstance(data, dict):
                            models = data.get("models") or data.get("tags")
                            if isinstance(models, list):
                                names = [m.get("name") if isinstance(m, dict) else m for m in models]
                                return [n for n in names if n]
        except Exception:
            self.logger.exception("Failed to fetch models asynchronously")
        return []

    def get_models_sync(self) -> List[str]:
        """Synchronous method to get models for use in the GUI thread.

        Tries several endpoints and formats to be tolerant of different Ollama versions.
        """
        endpoints = ["/api/models", "/models", "/api/tags"]
        for ep in endpoints:
            try:
                resp = requests.get(f"{self.base_url}{ep}", timeout=5)
                if resp.status_code == 200:
                    data = resp.json()
                    if isinstance(data, list):
                        results = []
                        for item in data:
                            if isinstance(item, str):
                                results.append(item)
                            elif isinstance(item, dict) and "name" in item:
                                results.append(item["name"])
                        if results:
                            return results
                    elif isinstance(data, dict):
                        models = data.get("models") or data.get("tags")
                        if isinstance(models, list):
                            names = [m.get("name") if isinstance(m, dict) else m for m in models]
                            return [n for n in names if n]
            except Exception:
                continue
        return []
    
    async def generate_response(self, model: str, messages: List[dict],
                               system_prompt: Optional[str] = None, cancel_checker=None) -> str:
        """
        Ø§Ù„Ø­ØµÙˆÙ„ Ø¹Ù„Ù‰ Ø±Ø¯ Ù…Ù† Ø§Ù„Ù†Ù…ÙˆØ°Ø¬
        
        Args:
            model: Ø§Ø³Ù… Ø§Ù„Ù†Ù…ÙˆØ°Ø¬
            messages: Ù‚Ø§Ø¦Ù…Ø© Ø§Ù„Ø±Ø³Ø§Ø¦Ù„ Ø¨ØµÙŠØºØ© [{role: "user"/"assistant", content: "..."}]
            system_prompt: Ø§Ù„ØªØ¹Ù„ÙŠÙ…Ø§Øª Ø§Ù„Ù†Ø¸Ø§Ù…ÙŠØ©
        """
        try:
            # Ø§Ø³ØªØ®Ø¯Ø§Ù… Ø¬Ù„Ø³Ø© Ù…Ø¤Ù‚ØªØ© Ù…Ø±ØªØ¨Ø·Ø© Ø¨Ø­Ù„Ù‚Ø© Ø§Ù„Ø­Ø¯Ø« Ø§Ù„Ø­Ø§Ù„ÙŠØ©
            # (Ù„Ø§ Ù†Ø³ØªØ®Ø¯Ù… self.session Ù‡Ù†Ø§ Ù„Ø£Ù† Ø¥Ø¹Ø§Ø¯Ø© Ø§Ø³ØªØ®Ø¯Ø§Ù… Ø¬Ù„Ø³Ø© Ø¹Ø¨Ø± Ø­Ù„Ù‚Ø§Øª
            # Ù…Ø®ØªÙ„ÙØ© ÙŠØ¤Ø¯ÙŠ Ø¥Ù„Ù‰ Ø®Ø·Ø£ 'Event loop is closed')
            
            # Ø¨Ù†Ø§Ø¡ Ø§Ù„Ø³ÙŠØ§Ù‚
            prompt = ""
            if system_prompt:
                prompt += f"[SYSTEM]\n{system_prompt}\n\n"
            
            for msg in messages:
                role = msg.get("role", "user")
                content = msg.get("content", "")
                prompt += f"[{role.upper()}]\n{content}\n\n"
            
            prompt += "[ASSISTANT]\n"
            
            # Ø·Ù„Ø¨ Ø§Ù„Ù†Ù…ÙˆØ°Ø¬ Ø¨Ø§Ø³ØªØ®Ø¯Ø§Ù… Ø¬Ù„Ø³Ø© Ø¬Ø¯ÙŠØ¯Ø© Ù„ÙƒÙ„ Ø·Ù„Ø¨
            url = f"{self.base_url}/api/generate"
            payload = {
                "model": model,
                "prompt": prompt,
                "stream": False,
            }
            if cancel_checker and cancel_checker():
                raise asyncio.CancelledError()

            try:
                async with aiohttp.ClientSession() as session:
                    async with session.post(url, json=payload) as response:
                        if cancel_checker and cancel_checker():
                            raise asyncio.CancelledError()
                        text_status = response.status
                        try:
                            data = await response.json()
                        except Exception:
                            data = None
                        self.logger.info("Ollama request model=%s status=%s", model, text_status)
                        if response.status == 200:
                            if isinstance(data, dict):
                                return (data.get("response") or data.get("output") or "").strip()
                            else:
                                return str(data).strip()
                        else:
                            # provide clearer error for 404 (model not found) and other statuses
                            if response.status == 404:
                                return f"Ø®Ø·Ø£: 404 (Model '{model}' not found at Ollama). Ø§Ø®ØªØ± Ù…ÙˆØ¯ÙŠÙ„Ù‹Ø§ Ù…ÙˆØ¬ÙˆØ¯Ù‹Ø§ Ø£Ùˆ Ø­Ø¯Ù‘Ø« ØªØ¹ÙŠÙŠÙ† Ø§Ù„Ù†Ù…Ø§Ø°Ø¬."
                            return f"Ø®Ø·Ø£: {response.status}"
            except asyncio.CancelledError:
                raise
            except Exception as e:
                err_type = type(e).__name__
                err_repr = repr(e)
                self.logger.exception("Ollama request failed")
                return f"Ø®Ø·Ø£ ÙÙŠ Ø§Ù„Ø§ØªØµØ§Ù„: {err_type} {err_repr}"
        except asyncio.CancelledError:
            raise
        except Exception as e:
            err_type = type(e).__name__
            err_repr = repr(e)
            return f"Ø®Ø·Ø£ ÙÙŠ Ø§Ù„Ø§ØªØµØ§Ù„: {err_type} {err_repr}"
    
    async def generate_response_stream(self, model: str, messages: List[dict],
                                      system_prompt: Optional[str] = None, cancel_checker=None):
        """
        Ø§Ù„Ø­ØµÙˆÙ„ Ø¹Ù„Ù‰ Ø±Ø¯ Ù…Ù† Ø§Ù„Ù†Ù…ÙˆØ°Ø¬ Ø¨Ø´ÙƒÙ„ Ù…ØªØ¯ÙÙ‚
        """
        try:
            # use a temporary session in the current loop to avoid loop-crossing
            
            prompt = ""
            if system_prompt:
                prompt += f"[SYSTEM]\n{system_prompt}\n\n"
            
            for msg in messages:
                role = msg.get("role", "user")
                content = msg.get("content", "")
                prompt += f"[{role.upper()}]\n{content}\n\n"
            
            prompt += "[ASSISTANT]\n"

            if cancel_checker and cancel_checker():
                raise asyncio.CancelledError()
            
            async with aiohttp.ClientSession() as session:
                async with session.post(
                    f"{self.base_url}/api/generate",
                    json={
                        "model": model,
                        "prompt": prompt,
                        "stream": True,
                    }
                ) as response:
                    if response.status == 200:
                        async for line in response.content:
                            if cancel_checker and cancel_checker():
                                raise asyncio.CancelledError()
                            if line:
                                try:
                                    data = json.loads(line.decode('utf-8'))
                                except Exception:
                                    data = None
                                if isinstance(data, dict):
                                    yield data.get("response") or data.get("output") or ""
                                elif isinstance(data, str):
                                    yield data
                    elif response.status == 404:
                        yield f"Ø®Ø·Ø£: 404 (Model '{model}' not found at Ollama)."
                    else:
                        yield f"Ø®Ø·Ø£: {response.status}"
        except asyncio.CancelledError:
            return
        except Exception as e:
            err_type = type(e).__name__
            err_repr = repr(e)
            yield f"Ø®Ø·Ø£: {err_type} {err_repr}"


class ModelOrchestrator:
    """Ù…Ù†Ø³Ù‚ Ù„Ù„ØªÙˆØ§ØµÙ„ Ø¨ÙŠÙ† Ø§Ù„Ù†Ù…Ø§Ø°Ø¬ Ø§Ù„Ù…Ø®ØªÙ„ÙØ©"""
    
    def __init__(self):
        self.logger = get_logger("ai_agnt.orchestrator")
        self.client = ProviderManager()
        self.conversation_history = {
            "chat": [],
            "code": [],
            "testing": [],
            "general": [],
            "prompt": [],
            "agent": [],
        }
        # mapping from role to actual model key in MODELS_CONFIG
        # defaults to role names (assumes MODELS_CONFIG has same keys)
        self.model_mapping = {role: role for role in self.conversation_history.keys()}

    def set_model_mapping(self, mapping: dict):
        """ØªØ¹ÙŠÙŠÙ† Ø®Ø±ÙŠØ·Ø© Ø§Ù„Ù†Ù…Ø§Ø°Ø¬ Ù„Ù„Ø£Ø¯ÙˆØ§Ø± Ù…Ø«Ù„ {'chat': 'chat_model_key', ...} """
        for k, v in mapping.items():
            if k in self.model_mapping:
                self.model_mapping[k] = v

    def _resolve_model(self, role: str):
        mapped = self.model_mapping.get(role, role)
        config = MODELS_CONFIG.get(mapped)
        provider_name = getattr(self.client, "primary_provider_name", MODEL_PROVIDER)
        provider_models = PROVIDER_MODEL_MAPPING.get(provider_name, {})
        if config:
            return provider_models.get(role) or config.get("name"), config.get("system_prompt")
        if mapped == role:
            return provider_models.get(role) or mapped, MODELS_CONFIG.get(role, {}).get("system_prompt")
        return mapped, MODELS_CONFIG.get(role, {}).get("system_prompt")

    def set_provider(self, provider_name: str, fallback_provider: Optional[str] = None):
        """Select the active model provider without changing the rest of the app."""
        if hasattr(self.client, "select_provider"):
            self.client.select_provider(provider_name, fallback_provider=fallback_provider)

    def detect_model_capability(self, model_name: str) -> dict:
        raw = str(model_name or "").strip().lower()
        if not raw:
            capability = "unknown"
        else:
            cloud_markers = ("gpt-", "gemini", "openai", "cloud", "o3", "o4")
            if any(marker in raw for marker in cloud_markers):
                capability = "cloud_strong"
            else:
                size_match = re.search(r"(\d+(?:\.\d+)?)\s*b", raw)
                if size_match:
                    try:
                        size = float(size_match.group(1))
                        if size <= 8:
                            capability = "local_weak"
                        elif size <= 34:
                            capability = "local_medium"
                        else:
                            capability = "local_strong"
                    except Exception:
                        capability = "local_medium"
                elif any(marker in raw for marker in ("tiny", "mini", "small", "1b", "2b", "3b", "4b", "7b", "8b")):
                    capability = "local_weak"
                elif any(marker in raw for marker in ("13b", "14b", "15b", "16b", "20b", "32b")):
                    capability = "local_medium"
                else:
                    capability = "local_medium"

        local_safe_mode = capability == "local_weak"
        return {
            "capability": capability,
            "local_safe_mode": local_safe_mode,
            "source": "cloud" if capability.startswith("cloud_") else "local",
        }

    async def _refine_prompt(self, user_message: str, target_role: str, cancel_checker=None) -> Optional[str]:
        cfg = PROMPT_REFINER_CONFIG or {}
        if not cfg.get("enabled", False):
            return None
        apply_roles = cfg.get("apply_to_roles") or []
        if target_role not in apply_roles:
            return None

        prompt_role = cfg.get("model_role", "prompt")
        if prompt_role == target_role:
            return None

        model_name, system_prompt = self._resolve_model(prompt_role)
        if not model_name:
            return None

        max_chars = int(cfg.get("max_input_chars", 8000))
        trimmed = (user_message or "")[:max_chars]
        refine_request = (
            f"Target role: {target_role}\n"
            f"User request:\n{trimmed}\n\n"
            "Return only the improved prompt text."
        )

        response = await self.client.generate_response(
            model=model_name,
            messages=[{"role": "user", "content": refine_request}],
            system_prompt=system_prompt,
            cancel_checker=cancel_checker,
        )
        refined = (response or "").strip()
        return refined or None

    async def generate_chat_title(self, user_message: str, cancel_checker=None) -> str:
        """ØªÙˆÙ„ÙŠØ¯ Ø¹Ù†ÙˆØ§Ù† Ù…Ø®ØªØµØ± Ù„Ù„Ù…Ø­Ø§Ø¯Ø«Ø© Ø¨Ø¯ÙˆÙ† ØªØ¹Ø¯ÙŠÙ„ Ø³Ø¬Ù„ Ø§Ù„Ù…Ø­Ø§Ø¯Ø«Ø©."""
        prompt = (
            "Generate a short Arabic title (3-6 words) that summarizes this request. "
            "Return ONLY the title text, no punctuation or extra words.\n\n"
            f"Request: {user_message}"
        )
        model_name, _ = self._resolve_model("chat")
        response = await self.client.generate_response(
            model=model_name,
            messages=[{"role": "user", "content": prompt}],
            system_prompt=None,
            cancel_checker=cancel_checker,
        )
        return (response or "").strip()

    def export_state(self) -> dict:
        """ØªØµØ¯ÙŠØ± Ø­Ø§Ù„Ø© Ø§Ù„Ù…Ø­Ø§Ø¯Ø«Ø§Øª Ø§Ù„Ø­Ø§Ù„ÙŠØ©."""
        return {
            "conversation_history": self.conversation_history,
            "model_mapping": self.model_mapping,
            "model_provider": getattr(self.client, "primary_provider_name", None),
        }

    def import_state(self, data: dict):
        """Ø§Ø³ØªÙŠØ±Ø§Ø¯ Ø­Ø§Ù„Ø© Ù…Ø­Ø§Ø¯Ø«Ø§Øª Ù…Ø­ÙÙˆØ¸Ø©."""
        if not isinstance(data, dict):
            return
        history = data.get("conversation_history")
        mapping = data.get("model_mapping")
        provider = data.get("model_provider")
        if isinstance(history, dict):
            self.conversation_history = history
        if isinstance(mapping, dict):
            self.model_mapping.update(mapping)
        if isinstance(provider, str):
            try:
                self.set_provider(provider)
            except Exception:
                self.logger.exception("Failed to restore model provider")
    
    def _truncate_memory_text(self, text: str, limit: int = 900) -> str:
        value = str(text or "").strip()
        if len(value) <= limit:
            return value
        return value[:limit].rstrip() + "..."

    def _conversation_entries_for_agent(self) -> List[dict]:
        entries: List[dict] = []
        for bucket in ("agent", "chat", "general"):
            for item in self.conversation_history.get(bucket, []) or []:
                if not isinstance(item, dict):
                    continue
                role = str(item.get("role") or "").strip() or "unknown"
                content = str(item.get("content") or "").strip()
                if not content:
                    continue
                entries.append({"bucket": bucket, "role": role, "content": content})
        return entries

    def _extract_report_facts(self, content: str) -> List[str]:
        facts: List[str] = []
        interesting_prefixes = (
            "Project status:",
            "Files Changed:",
            "Completed Work:",
            "Notes:",
            "- Created",
            "- Modified",
            "- Deleted",
            "- Error:",
            "- No project changes",
        )
        for raw_line in str(content or "").splitlines():
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith(interesting_prefixes):
                facts.append(line)
            elif re.search(r"[\w\-/]+\.(html|css|js|jsx|tsx|ts|py|json|yml|yaml|md|env|dockerfile)\b", line, re.IGNORECASE):
                facts.append(line[:220])
            if len(facts) >= 10:
                break
        return facts

    def build_agent_conversation_context(self, max_recent: int = 10, max_chars: int = 6000) -> str:
        """Build compact project memory for coding-agent continuation tasks."""
        entries = self._conversation_entries_for_agent()
        if not entries:
            return ""

        older = entries[:-max_recent] if len(entries) > max_recent else []
        recent = entries[-max_recent:]
        lines: List[str] = []

        if older:
            lines.append("OLDER_CONVERSATION_SUMMARY:")
            user_requests = [e["content"] for e in older if e["role"] == "user"]
            if user_requests:
                lines.append(f"- Earlier user requests: {len(user_requests)}")
                for req in user_requests[-6:]:
                    lines.append(f"- Request: {self._truncate_memory_text(req, 240)}")
            report_facts: List[str] = []
            for entry in older:
                content = entry["content"]
                if "TASK COMPLETION REPORT" in content or "Project status:" in content:
                    report_facts.extend(self._extract_report_facts(content))
            for fact in report_facts[-14:]:
                lines.append(f"- Prior result: {fact}")
            lines.append("")

        lines.append("RECENT_CONVERSATION:")
        for entry in recent:
            role = entry["role"]
            bucket = entry["bucket"]
            content = self._truncate_memory_text(entry["content"], 650)
            lines.append(f"- {bucket}/{role}: {content}")

        text = "\n".join(lines).strip()
        if len(text) > max_chars:
            text = text[-max_chars:]
            text = "TRUNCATED_PROJECT_MEMORY:\n" + text
        return text

    def build_project_continuation_context(self, project_dir: str, max_files: int = 80) -> str:
        try:
            root = safe_join_project(project_dir, ".")
        except Exception:
            return ""
        if not os.path.isdir(root):
            return ""

        ignored_dirs = {".git", ".venv", "__pycache__", "node_modules", ".agnt_backups", "dist", "build", "logs"}
        files: List[str] = []
        for current_root, dirs, names in os.walk(root):
            dirs[:] = [d for d in dirs if d not in ignored_dirs]
            for name in names:
                rel = os.path.relpath(os.path.join(current_root, name), root).replace("\\", "/")
                low = rel.lower()
                if low.endswith((".bak", ".tmp", ".patch", ".diff", ".log")):
                    continue
                files.append(rel)
                if len(files) >= max_files:
                    break
            if len(files) >= max_files:
                break
        files.sort()
        if not files:
            return "No existing project files were found."

        entrypoints = [p for p in files if p in {"index.html", "public/index.html", "package.json", "docker-compose.yml", "main.py", "app.py"}]
        likely_frontend = [p for p in files if p.endswith((".html", ".css", ".js", ".jsx", ".tsx"))][:20]
        likely_backend = [p for p in files if p.endswith((".py", ".json", ".yml", ".yaml"))][:20]

        lines = [
            "Existing project detected. Continue these files; do not start a new unrelated project.",
            f"File count scanned: {len(files)}",
        ]
        if entrypoints:
            lines.append("Likely entry/config files: " + ", ".join(entrypoints[:12]))
        if likely_frontend:
            lines.append("Likely frontend files: " + ", ".join(likely_frontend))
        if likely_backend:
            lines.append("Likely backend/config files: " + ", ".join(likely_backend))
        lines.append("Continuation rule: read relevant existing files first, identify missing/incomplete sections, then edit or create only needed files.")
        return "\n".join(lines)
    async def chat_with_model(self, model_type: str, user_message: str, progress_callback=None, refine: bool = True, cancel_checker=None) -> str:
        """Ø§Ù„ØªØ­Ø¯Ø« Ù…Ø¹ Ù†Ù…ÙˆØ°Ø¬ Ù…Ø¹ÙŠÙ†.

        Ø¥Ø°Ø§ ØªÙ… ØªÙ…Ø±ÙŠØ± `progress_callback` Ø³ÙŠØªÙ… Ø§Ø³ØªØ®Ø¯Ø§Ù… ÙˆØ§Ø¬Ù‡Ø© Ø§Ù„Ø¨Ø« `generate_response_stream`
        Ù„Ø¥Ø±Ø³Ø§Ù„ Ø£Ø¬Ø²Ø§Ø¡ Ù…Ù† Ø§Ù„Ø±Ø¯ Ø£Ø«Ù†Ø§Ø¡ ØªÙˆÙ„ÙŠØ¯Ù‡ØŒ ÙˆØ¥Ø±Ø³Ø§Ù„ ÙƒÙ„ Ø¬Ø²Ø¡ Ø¹Ø¨Ø± `progress_callback`.
        """
        # model_type may be a role (chat/code/testing) mapped to an actual model key
        model_name, system_prompt = self._resolve_model(model_type)
        if cancel_checker and cancel_checker():
            raise asyncio.CancelledError()

        # Language detection logic
        try:
            detected_lang = detect(user_message)
            if detected_lang == 'ar':
                lang_instruction = "Ø§Ù„Ø±Ø¬Ø§Ø¡ Ø§Ù„Ø±Ø¯ Ø¨Ø§Ù„Ù„ØºØ© Ø§Ù„Ø¹Ø±Ø¨ÙŠØ©."
                if system_prompt:
                    system_prompt = f"{lang_instruction}\n\n{system_prompt}"
                else:
                    system_prompt = lang_instruction
            elif detected_lang == 'en':
                lang_instruction = "Please respond in English."
                if system_prompt:
                    system_prompt = f"{lang_instruction}\n\n{system_prompt}"
                else:
                    system_prompt = lang_instruction
        except LangDetectException:
            # Could not detect language, proceed without instruction
            pass

        refined_prompt = None
        if refine:
            refined_prompt = await self._refine_prompt(user_message, model_type, cancel_checker=cancel_checker)
        if cancel_checker and cancel_checker():
            raise asyncio.CancelledError()

        # ensure history list exists for this role
        if model_type not in self.conversation_history:
            self.conversation_history[model_type] = []

        # Ø¥Ø¶Ø§ÙØ© Ø§Ù„Ø±Ø³Ø§Ù„Ø© Ù…Ù† Ø§Ù„Ù…Ø³ØªØ®Ø¯Ù… Ø¥Ù„Ù‰ Ø§Ù„Ø³Ø¬Ù„
        self.conversation_history[model_type].append({
            "role": "user",
            "content": user_message
        })

        # combine general context + role-specific history so models can see shared files
        messages_to_send = []
        if 'general' in self.conversation_history:
            messages_to_send.extend(self.conversation_history['general'])
        messages_to_send.extend(self.conversation_history[model_type])

        if refined_prompt:
            # Replace the last user message for the model call only
            for idx in range(len(messages_to_send) - 1, -1, -1):
                if messages_to_send[idx].get("role") == "user":
                    messages_to_send[idx] = {
                        "role": "user",
                        "content": refined_prompt
                    }
                    break

        # Ø¥Ø°Ø§ ØªÙ… ØªÙ…Ø±ÙŠØ± progress_callback Ù†Ø³ØªØ®Ø¯Ù… Ø·Ø±ÙŠÙ‚Ø© Ø§Ù„Ø¨Ø« Ù„Ø¥Ø±Ø¬Ø§Ø¹ Ø£Ø¬Ø²Ø§Ø¡
        if progress_callback:
            accumulated = ""
            try:
                async for chunk in self.client.generate_response_stream(
                        model=model_name,
                        messages=messages_to_send,
                        system_prompt=system_prompt,
                        cancel_checker=cancel_checker,
                    ):
                    if not chunk:
                        continue
                    if cancel_checker and cancel_checker():
                        raise asyncio.CancelledError()
                    try:
                        progress_callback(chunk)
                    except Exception:
                        pass
                    accumulated += chunk
            except Exception as e:
                # ÙÙŠ Ø­Ø§Ù„ Ø­Ø¯Ø« Ø®Ø·Ø£ Ø£Ø«Ù†Ø§Ø¡ Ø§Ù„Ø¨Ø«ØŒ Ø­Ø§ÙˆÙ„ Ø¥Ø±Ø¬Ø§Ø¹ Ø±Ø³Ø§Ù„Ø© Ø®Ø·Ø£
                err = f"Ø®Ø·Ø£ Ø£Ø«Ù†Ø§Ø¡ Ø§Ù„Ø¨Ø«: {e}"
                try:
                    progress_callback(err)
                except Exception:
                    pass
                accumulated += "\n" + err

            response = accumulated.strip()
        else:
            if cancel_checker and cancel_checker():
                raise asyncio.CancelledError()
            # Ø§Ù„Ø­ØµÙˆÙ„ Ø¹Ù„Ù‰ Ø±Ø¯ ÙƒØ§Ù…Ù„ Ø¨Ø¯ÙˆÙ† Ø¨Ø«
            response = await self.client.generate_response(
                model=model_name,
                messages=messages_to_send,
                system_prompt=system_prompt,
                cancel_checker=cancel_checker,
            )

        # Ø¥Ø¶Ø§ÙØ© Ø§Ù„Ø±Ø¯ Ø§Ù„Ù†Ù‡Ø§Ø¦ÙŠ Ø¥Ù„Ù‰ Ø§Ù„Ø³Ø¬Ù„
        self.conversation_history[model_type].append({
            "role": "assistant",
            "content": response
        })

        return response

    async def _llm_call_agent(self, *, model_name: str, messages: List[dict], system_prompt: Optional[str], cancel_checker=None) -> str:
        if cancel_checker and cancel_checker():
            raise asyncio.CancelledError()
        return await self.client.generate_response(
            model=model_name,
            messages=messages,
            system_prompt=system_prompt,
            cancel_checker=cancel_checker,
        )

    async def run_coding_agent(
        self,
        goal: str,
        project_dir: str,
        selected_files=None,
        progress_callback=None,
        cancel_checker=None,
        effort_mode: str = AGENT_CONFIG.get("default_effort_mode", "auto"),
    ) -> str:
        """Run the tool-using coding agent loop for a given goal within `project_dir`."""
        from src.agent.agent_loop import CodingAgent, AgentFormatError

        selected_files = list(selected_files or [])
        conversation_context = self.build_agent_conversation_context()
        project_continuation_context = self.build_project_continuation_context(project_dir)
        model_name, _ = self._resolve_model("agent")
        planner_model_name, _ = self._resolve_model("chat")
        capability = self.detect_model_capability(model_name or "")
        if not model_name:
            raise RuntimeError("No agent model is configured.")

        self.logger.info(
            "Starting coding agent | provider=%s | fallback=%s | model=%s | project=%s | capability=%s | local_safe_mode=%s | effort_mode=%s",
            getattr(self.client, "primary_provider_name", "ollama"),
            getattr(self.client, "fallback_provider_name", None),
            model_name,
            project_dir,
            capability.get("capability"),
            capability.get("local_safe_mode"),
            effort_mode,
        )
        if progress_callback:
            try:
                progress_callback({"event": "status_change", "state": "Thinking"})
                progress_callback(
                    {
                        "event": "agent_step",
                        "action": "MODE_SELECTED",
                        "message": (
                            f"Model profile: {capability.get('capability')} "
                            f"(LOCAL_SAFE_MODE={'on' if capability.get('local_safe_mode') else 'off'}, "
                            f"EFFORT_MODE={effort_mode})"
                        ),
                        "status": "ok",
                    }
                )
                if conversation_context:
                    progress_callback(
                        {
                            "event": "agent_step",
                            "action": "MEMORY",
                            "message": "Loaded project conversation memory for this task.",
                            "status": "ok",
                        }
                    )
                if project_continuation_context:
                    progress_callback(
                        {
                            "event": "agent_step",
                            "action": "PLAN",
                            "message": "Loaded existing project continuation context.",
                            "status": "ok",
                        }
                    )
            except Exception:
                pass

        async def _agent_llm_call(model_name: str, messages: List[dict], system_prompt: Optional[str]) -> str:
            return await self._llm_call_agent(
                model_name=model_name,
                messages=messages,
                system_prompt=system_prompt,
                cancel_checker=cancel_checker,
            )

        agent = CodingAgent(
            llm_call=_agent_llm_call,
            model_name=model_name,
            planner_model_name=planner_model_name or model_name,
            model_capability=capability.get("capability"),
            local_safe_mode=bool(capability.get("local_safe_mode", False)),
            effort_mode=effort_mode,
        )
        try:
            final_text, state = await agent.run(
                goal=goal,
                project_dir=project_dir,
                selected_files=selected_files,
                conversation_context=conversation_context,
                project_continuation_context=project_continuation_context,
                progress_callback=progress_callback,
                cancel_checker=cancel_checker,
            )
            changed_count = len(getattr(state, "changed_files", []) or [])
            token_input = int(getattr(state, "total_input_tokens_est", 0) or 0)
            token_output = int(getattr(state, "total_output_tokens_est", 0) or 0)
            token_context = int(getattr(state, "total_context_tokens_est", 0) or 0)
            retries = int(getattr(state, "total_retries", 0) or 0)
            dedup = int(getattr(state, "deduplicated_observations", 0) or 0)
            effective_mode = str(getattr(state, "effort_mode", effort_mode) or effort_mode)
            self.logger.info("Agent completed | changed_files=%s", changed_count)
            return (
                f"{final_text}\n\n"
                "Execution Metrics:\n"
                f"- Changed files: {changed_count}\n"
                f"- Effort mode: {effective_mode}\n"
                f"- Token usage (estimated): input={token_input}, output={token_output}, context={token_context}\n"
                f"- Retries: {retries}, dedup hits: {dedup}"
            )
        except asyncio.CancelledError:
            self.logger.info("Agent cancelled by user")
            raise
        except AgentFormatError as exc:
            self.logger.exception("Agent parsing error")
            report = (
                "TASK COMPLETION REPORT\n\n"
                "Project status: failed\n\n"
                "Completed Work:\n"
                "- No project changes were applied because the model response could not be parsed.\n\n"
                "Files Changed:\n"
                "- None\n\n"
                "How to Run:\n"
                "- Resolve the model formatting issue, then run the agent again.\n\n"
                "How to Test:\n"
                "- Retry the same request after selecting a model that follows AGNT actions.\n\n"
                "Notes:\n"
                f"- Parser error: {exc}"
            )
            if progress_callback:
                try:
                    progress_callback({"event": "task_summary", "status": "failed", "report_text": report})
                except Exception:
                    pass
            return (
                "The agent failed to parse the model output in the required format\n"
                "(THOUGHT/ACTION/ARGS or FINAL_ANSWER).\n"
                f"Technical details: {exc}\n\n"
                "Try one of these:\n"
                "- Use a coding model that follows strict formatting better.\n"
                "- Split the request into smaller steps.\n"
            )
        except Exception as exc:
            self.logger.error("Agent execution failed: %s", exc)
            self.logger.debug("Agent traceback:\n%s", traceback.format_exc())
            report = (
                "TASK COMPLETION REPORT\n\n"
                "Project status: failed\n\n"
                "Completed Work:\n"
                "- No project changes were applied because the model provider request failed.\n\n"
                "Files Changed:\n"
                "- None\n\n"
                "How to Run:\n"
                "- Fix the Ollama model/provider issue, then run the agent again.\n\n"
                "How to Test:\n"
                "- Send a short Assistant message first to confirm Ollama responds.\n\n"
                "Notes:\n"
                f"- Error: {exc}"
            )
            if progress_callback:
                try:
                    progress_callback({"event": "task_summary", "status": "failed", "report_text": report})
                except Exception:
                    pass
            return f"{report}\n\nAgent execution failed: {exc}"
    
    async def orchestrate_task(self, task: str, user_message: str, progress_callback=None) -> dict:
        """
        ØªÙ†Ø³ÙŠÙ‚ Ù…Ù‡Ù…Ø© Ù…Ø¹Ù‚Ø¯Ø© Ø¨ÙŠÙ† Ø§Ù„Ù†Ù…Ø§Ø°Ø¬
        
        Ù…Ø«Ø§Ù„: ÙƒØªØ§Ø¨Ø© ÙƒÙˆØ¯ ÙˆØ§Ø®ØªØ¨Ø§Ø±Ù‡
        """
        results = {}
        
        # 1. Ù†Ù…ÙˆØ°Ø¬ Ø§Ù„ØªØ­Ø¯Ø« ÙŠØ­Ù„Ù„ Ø§Ù„Ø·Ù„Ø¨
        if progress_callback:
            try:
                progress_callback("Ø§Ù„Ù…Ø±Ø­Ù„Ø©: ØªØ­Ù„ÙŠÙ„ Ø§Ù„Ø·Ù„Ø¨...")
            except Exception:
                pass

        chat_response = await self.chat_with_model("chat", user_message)
        results["chat"] = chat_response

        if progress_callback:
            try:
                progress_callback("ØªÙ… Ø§Ù„ØªØ­Ù„ÙŠÙ„. ÙŠÙ†ØªÙ‚Ù„ Ù„ÙƒØªØ§Ø¨Ø© Ø§Ù„ÙƒÙˆØ¯...")
            except Exception:
                pass
        
        # 2. Ù†Ù…ÙˆØ°Ø¬ Ø§Ù„Ø¨Ø±Ù…Ø¬Ø© ÙŠÙƒØªØ¨ Ø§Ù„ÙƒÙˆØ¯ Ø¨Ù†Ø§Ø¡ Ø¹Ù„Ù‰ Ø§Ù„ØªØ­Ù„ÙŠÙ„
        code_prompt = f"Ø¨Ù†Ø§Ø¡ Ø¹Ù„Ù‰ Ø§Ù„ØªØ­Ù„ÙŠÙ„ Ø§Ù„ØªØ§Ù„ÙŠ: {chat_response}\n\nØ§ÙƒØªØ¨ Ø§Ù„ÙƒÙˆØ¯ Ø§Ù„Ù…Ø·Ù„ÙˆØ¨"
        code_response = await self.chat_with_model("code", code_prompt)
        results["code"] = code_response

        if progress_callback:
            try:
                progress_callback("Ø§Ù„Ø¨Ø±Ù…Ø¬Ø©: Ø§Ù†ØªÙ‡Ù‰ Ø¥Ù†Ø´Ø§Ø¡ Ø§Ù„ÙƒÙˆØ¯. ÙŠØ¨Ø¯Ø£ Ø§Ù„Ø§Ø®ØªØ¨Ø§Ø±...")
            except Exception:
                pass

        # 3. Ù†Ù…ÙˆØ°Ø¬ Ø§Ù„Ø§Ø®ØªØ¨Ø§Ø± ÙŠØ®ØªØ¨Ø± Ø§Ù„ÙƒÙˆØ¯
        test_prompt = f"Ø§Ø®ØªØ¨Ø± Ø§Ù„ÙƒÙˆØ¯ Ø§Ù„ØªØ§Ù„ÙŠ:\n{code_response}"
        test_response = await self.chat_with_model("testing", test_prompt)
        results["testing"] = test_response

        if progress_callback:
            try:
                progress_callback("Ø§Ù†ØªÙ‡Øª Ø¬Ù…ÙŠØ¹ Ø§Ù„Ù…Ø±Ø§Ø­Ù„.")
            except Exception:
                pass
        
        return results

    async def generate_project(self, task: str, project_dir: str, project_type: str = "auto", progress_callback=None) -> dict:
        """ÙŠØ·Ù„Ø¨ Ù…Ù† Ù†Ù…ÙˆØ°Ø¬ Ø§Ù„Ø¨Ø±Ù…Ø¬Ø© Ø¥Ù†Ø´Ø§Ø¡ Ù…Ù„ÙØ§Øª Ù…Ø´Ø±ÙˆØ¹ ÙƒØ§Ù…Ù„Ø©.

        ÙŠØªÙˆÙ‚Ø¹ Ø£Ù† ÙŠØ±Ø¯ Ø§Ù„Ù†Ù…ÙˆØ°Ø¬ Ø¨Ù†Øµ ÙŠØ­ØªÙˆÙŠ Ø£Ù‚Ø³Ø§Ù…Ù‹Ø§ ØªØ¨Ø¯Ø£ Ø¨Ù€ '===file: relative/path ===' ØªÙ„ÙŠÙ‡Ø§ Ø§Ù„Ù…Ø­ØªÙˆÙ‰.
        Ø§Ù„Ø¯Ø§Ù„Ø© ØªÙ‚ÙˆÙ… Ø¨ØªØ­Ù„ÙŠÙ„ Ù‡Ø°Ø§ Ø§Ù„Ù†Øµ ÙˆØ­ÙØ¸ Ø§Ù„Ù…Ù„ÙØ§Øª Ø¯Ø§Ø®Ù„ `project_dir` ÙÙ‚Ø·.
        ØªÙØ±Ø¬Ø¹ Ø®Ø±ÙŠØ·Ø© Ø§Ø³Ù… Ø§Ù„Ù…Ù„Ù -> Ù…Ø³Ø§Ø± Ø§Ù„Ø­ÙØ¸ Ø§Ù„ÙØ¹Ù„ÙŠ.
        """
        type_hints = {
            "mt5_ea": "MetaTrader 5 Expert Advisor (MQL5).",
            "mt5_indicator": "MetaTrader 5 Indicator (MQL5).",
            "mt5_script": "MetaTrader 5 Script (MQL5).",
            "web_app": "Web application (frontend + backend if needed).",
            "database": "Database project (schema, migrations, seeds).",
            "python_app": "Python application (packaging and entrypoint).",
            "auto": "Choose the most suitable project type.",
            "other": "Generic software project."
        }
        project_type_hint = type_hints.get(project_type, type_hints["auto"])

        def _minimum_files_for_type(pt: str) -> List[str]:
            key = str(pt or "auto").lower()
            if key in {"web", "web_app"}:
                return ["index.html", "style.css", "script.js"]
            if key in {"python", "python_app", "auto"}:
                return ["main.py"]
            return []

        def _default_content_for(rel: str) -> str:
            r = str(rel or "").replace("\\", "/").lower()
            if r.endswith("index.html"):
                return (
                    "<!doctype html>\n"
                    "<html>\n<head>\n  <meta charset=\"utf-8\">\n"
                    "  <meta name=\"viewport\" content=\"width=device-width,initial-scale=1\">\n"
                    "  <title>AGNT Generated Project</title>\n"
                    "  <link rel=\"stylesheet\" href=\"style.css\">\n"
                    "</head>\n<body>\n"
                    "  <h1>Project Ready</h1>\n"
                    "  <script src=\"script.js\"></script>\n"
                    "</body>\n</html>\n"
                )
            if r.endswith("style.css"):
                return "body { font-family: Arial, sans-serif; margin: 24px; }\n"
            if r.endswith("script.js"):
                return "console.log('AGNT project ready');\n"
            if r.endswith("main.py"):
                return "def main():\n    print('AGNT project ready')\n\n\nif __name__ == '__main__':\n    main()\n"
            return ""

        def _detect_entrypoint(project_root: str) -> Optional[str]:
            candidates = ["main.py", "app.py", "server.js", "index.html", "public/index.html"]
            for rel in candidates:
                try:
                    full = safe_join_project(project_root, rel)
                except Exception:
                    continue
                if os.path.exists(full):
                    return rel
            return None

        # ---------------- structured project builder workflow ---------------- #
        try:
            if progress_callback:
                progress_callback("Starting structured project builder workflow...")

            code_model_name, code_system_prompt = self._resolve_model("code")

            async def _builder_llm_call(*, model_name: str, messages: list, system_prompt: Optional[str] = None):
                return await self.client.generate_response(
                    model=model_name,
                    messages=messages,
                    system_prompt=system_prompt,
                )

            planner = ProjectPlanner()
            scaffold = ScaffoldGenerator()
            generator = CodeGenerator()
            validator = ProjectValidationRunner()

            plan = await planner.plan_project(
                task=task,
                project_type=project_type,
                llm_call=_builder_llm_call,
                model_name=code_model_name or self._resolve_model("chat")[0],
                system_prompt=code_system_prompt,
            )
            planned_files = list(plan.get("files") or [])
            for rel in _minimum_files_for_type(project_type):
                if rel not in planned_files:
                    planned_files.append(rel)
            if progress_callback:
                progress_callback(f"Project plan created with {len(planned_files)} files.")

            scaffold_result = scaffold.create(project_dir, planned_files)
            if progress_callback:
                progress_callback(
                    f"Scaffold complete: {len(scaffold_result.get('created', []))} created, "
                    f"{len(scaffold_result.get('failed', []))} failed."
                )

            generated = await generator.generate_files(
                project_dir=project_dir,
                task=task,
                project_plan=plan,
                files=planned_files,
                llm_call=_builder_llm_call,
                model_name=code_model_name or self._resolve_model("chat")[0],
                system_prompt=code_system_prompt,
                progress_callback=progress_callback,
            )

            written = dict(generated.get("written") or {})
            failed_generation = dict(generated.get("failed") or {})

            validation = validator.validate_files(project_dir, list(written.keys()))
            if progress_callback:
                progress_callback(
                    f"Validation complete: {len(validation.get('passed', []))} passed, "
                    f"{len(validation.get('failed', {}))} failed."
                )

            if validation.get("failed"):
                if progress_callback:
                    progress_callback("Attempting one automatic fix pass for failed files...")
                fix = await validator.attempt_fix_once(
                    project_dir=project_dir,
                    task=task,
                    failed_map=dict(validation.get("failed") or {}),
                    llm_call=_builder_llm_call,
                    model_name=code_model_name or self._resolve_model("chat")[0],
                    system_prompt=code_system_prompt,
                )
                if progress_callback:
                    progress_callback(
                        f"Fix pass: {len(fix.get('fixed', []))} fixed, "
                        f"{len(fix.get('failed', {}))} still failing."
                    )

            # Finalize baseline docs if absent.
            finalize_targets = {
                "README.md": (
                    f"# {plan.get('project_name') or 'Generated Project'}\n\n"
                    f"{plan.get('description') or 'Project generated by AGNT project builder.'}\n"
                ),
                "requirements.txt": "PyQt5\nrequests\naiohttp\nlangdetect\n",
            }
            for rel, content in finalize_targets.items():
                target = safe_join_project(project_dir, rel)
                if not os.path.exists(target):
                    os.makedirs(os.path.dirname(str(target)), exist_ok=True)
                    with open(target, "w", encoding="utf-8", newline="") as f:
                        f.write(content)
                    written[rel] = str(target)

            for rel in _minimum_files_for_type(project_type):
                target = safe_join_project(project_dir, rel)
                if not os.path.exists(target):
                    os.makedirs(os.path.dirname(str(target)), exist_ok=True)
                    with open(target, "w", encoding="utf-8", newline="") as f:
                        f.write(_default_content_for(rel))
                    written[rel] = str(target)

            entrypoint = _detect_entrypoint(project_dir)
            if not entrypoint:
                fallback_rel = "index.html" if "web" in str(project_type).lower() else "main.py"
                target = safe_join_project(project_dir, fallback_rel)
                os.makedirs(os.path.dirname(str(target)), exist_ok=True)
                with open(target, "w", encoding="utf-8", newline="") as f:
                    f.write(_default_content_for(fallback_rel))
                written[fallback_rel] = str(target)
                entrypoint = fallback_rel
            if progress_callback:
                progress_callback(f"Entrypoint detected: {entrypoint}")

            if written and not failed_generation:
                if progress_callback:
                    progress_callback("Structured project builder completed successfully.")
                return written
        except Exception:
            self.logger.exception("Structured project builder workflow failed; falling back to legacy generator.")

        # Ø£Ø·Ù„Ø¨ Ù…Ù† Ù†Ù…ÙˆØ°Ø¬ Ø§Ù„ÙƒÙˆØ¯ Ø¥Ù†Ø´Ø§Ø¡ Ù…Ø´Ø±ÙˆØ¹ Ù…ÙØµÙ„ ÙˆÙƒØ§Ù…Ù„
        prompt = (
            "You are generating a complete, runnable project with all required files.\n"
            f"Project type hint: {project_type_hint}\n"
            f"User request:\n{task}\n\n"
            "Requirements:\n"
            "- Include every necessary file for a full project (source, config, build/run scripts, README).\n"
            "- If a database is relevant, include schema/migrations/seed files and connection config.\n"
            "- Avoid placeholders like 'TODO' or '...'; provide real, working content.\n"
            "- Keep paths relative and safe (no absolute paths).\n"
            "- Do NOT use Markdown code fences (no ```).\n"
            "- Do NOT include Markdown headings or prose outside file blocks.\n"
            "- Return ONLY file blocks in the exact format below, no extra text.\n\n"
            "===file: relative/path/to/file ===\n"
            "<file contents>\n"
            "===endfile===\n"
        )

        # Ø§Ø³ØªØ¹Ù…Ù„ chat_with_model Ù„ØªÙˆÙ„ÙŠØ¯ Ø§Ù„Ù†ØµØŒ Ù…Ø¹ Ø¨Ø« Ø§Ù„ØªÙ‚Ø¯Ù… Ø¥Ù† ÙˆÙØ¬Ø¯
        full_response = await self.chat_with_model('code', prompt, progress_callback=progress_callback, refine=False)

        # Ø§Ù„Ø¢Ù† Ø­Ù„Ù„ Ø§Ù„Ù†Øµ Ù„Ø§Ø³ØªØ®Ø±Ø§Ø¬ Ø§Ù„Ø£Ù‚Ø³Ø§Ù…
        import re
        files = {}
        pattern = re.compile(r"===file:\s*(?P<path>[^=\n]+)===\n(?P<content>.*?)===endfile===", re.S)

        def _clean_fences(raw: str) -> str:
            if raw is None:
                return ""
            content = raw
            # remove a leading code fence line if present
            try:
                lines = content.splitlines()
                if lines and lines[0].lstrip().startswith("```"):
                    lines = lines[1:]
                # remove a trailing code fence line if present
                if lines and lines[-1].strip() == "```":
                    lines = lines[:-1]
                content = "\n".join(lines)
            except Exception:
                pass
            # remove any stray fence lines inside content
            try:
                content = "\n".join([ln for ln in content.splitlines() if ln.strip() != "```"])
            except Exception:
                pass
            return content

        def _extract_files(text: str) -> dict:
            extracted = {}
            for m in pattern.finditer(text or ""):
                relpath = m.group('path').strip()
                content = _clean_fences(m.group('content'))
                try:
                    target = safe_join_project(project_dir, relpath)
                except ValueError:
                    self.logger.warning("Skipped unsafe generated path: %s", relpath)
                    continue
                os.makedirs(os.path.dirname(str(target)), exist_ok=True)
                try:
                    with open(target, 'w', encoding='utf-8') as f:
                        f.write(content)
                    extracted[relpath] = str(target)
                except Exception as e:
                    self.logger.exception("Failed saving generated file: %s", relpath)
                    if progress_callback:
                        try:
                            progress_callback(f"ÙØ´Ù„ Ø¨Ø­ÙØ¸ Ø§Ù„Ù…Ù„Ù {relpath}: {e}")
                        except Exception:
                            pass
            return extracted


        files = _extract_files(full_response)

        if not files:
            # retry with a stricter instruction if the model ignored the format
            strict_prompt = (
                "You MUST return ONLY file blocks in the exact format below."
                " Do not include any other text, explanations, headings, or code fences.\n"
                "Every file must be wrapped in its own block.\n\n"
                f"Task:\n{task}\n\n"
                "===file: relative/path/to/file ===\n"
                "<file contents>\n"
                "===endfile===\n"
            )
            try:
                if progress_callback:
                    progress_callback("Ø¥Ø¹Ø§Ø¯Ø© Ø§Ù„Ù…Ø­Ø§ÙˆÙ„Ø© Ø¨ØªÙ†Ø³ÙŠÙ‚ Ù…Ù„ÙØ§Øª ØµØ§Ø±Ù…...")
            except Exception:
                pass
            full_response = await self.chat_with_model('code', strict_prompt, progress_callback=progress_callback, refine=False)
            files = _extract_files(full_response)

        if not files:
            # final attempt: ask the model to reformat its last reply into strict file blocks
            reformat_prompt = (
                "Convert the draft response below into ONLY file blocks.\n"
                "Rules:\n"
                "- Output only file blocks; no prose, no headings, no code fences.\n"
                "- Use relative file paths. If file paths are missing, infer reasonable ones.\n"
                "- Preserve the original content.\n\n"
                f"Draft response:\n{full_response}\n\n"
                "===file: relative/path/to/file ===\n"
                "<file contents>\n"
                "===endfile===\n"
            )
            try:
                if progress_callback:
                    progress_callback("ØªØ­ÙˆÙŠÙ„ Ø§Ù„Ø±Ø¯ Ø¥Ù„Ù‰ ØªÙ†Ø³ÙŠÙ‚ Ù…Ù„ÙØ§Øª ØµØ§Ø±Ù…...")
            except Exception:
                pass
            full_response = await self.chat_with_model('code', reformat_prompt, progress_callback=progress_callback, refine=False)
            files = _extract_files(full_response)


        if not files and progress_callback:
            try:
                progress_callback("Ù„Ù… ÙŠØªÙ… Ø§Ù„Ø¹Ø«ÙˆØ± Ø¹Ù„Ù‰ Ø£Ù‚Ø³Ø§Ù… Ù…Ù„ÙØ§Øª ÙÙŠ Ø±Ø¯ Ø§Ù„Ù…ÙˆØ¯Ù„.")
            except Exception:
                pass

        for rel in _minimum_files_for_type(project_type):
            target = safe_join_project(project_dir, rel)
            if not os.path.exists(target):
                os.makedirs(os.path.dirname(str(target)), exist_ok=True)
                with open(target, "w", encoding="utf-8", newline="") as f:
                    f.write(_default_content_for(rel))
                files[rel] = str(target)

        entrypoint = _detect_entrypoint(project_dir)
        if not entrypoint:
            fallback_rel = "index.html" if "web" in str(project_type).lower() else "main.py"
            target = safe_join_project(project_dir, fallback_rel)
            os.makedirs(os.path.dirname(str(target)), exist_ok=True)
            with open(target, "w", encoding="utf-8", newline="") as f:
                f.write(_default_content_for(fallback_rel))
            files[fallback_rel] = str(target)
            entrypoint = fallback_rel
        if progress_callback:
            try:
                progress_callback(f"Entrypoint detected: {entrypoint}")
            except Exception:
                pass

        return files
    
    def clear_history(self, model_type: Optional[str] = None):
        """Ù…Ø³Ø­ Ø§Ù„Ø³Ø¬Ù„"""
        if model_type:
            self.conversation_history[model_type] = []
        else:
            for key in self.conversation_history:
                self.conversation_history[key] = []

