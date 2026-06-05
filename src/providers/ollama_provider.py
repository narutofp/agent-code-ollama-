from __future__ import annotations

import asyncio
import json
from typing import AsyncIterator, List, Optional

import aiohttp
import requests

from config.settings import OLLAMA_BASE_URL, OLLAMA_CONNECT_TIMEOUT, OLLAMA_READ_TIMEOUT, OLLAMA_TOTAL_TIMEOUT
from src.app_logging import get_logger
from src.providers.base_provider import BaseModelProvider, ProviderError


class OllamaProvider(BaseModelProvider):
    name = "ollama"

    def __init__(
        self,
        base_url: str = OLLAMA_BASE_URL,
        connect_timeout: float = OLLAMA_CONNECT_TIMEOUT,
        read_timeout: float = OLLAMA_READ_TIMEOUT,
        total_timeout: float = OLLAMA_TOTAL_TIMEOUT,
    ):
        self.base_url = (base_url or OLLAMA_BASE_URL).rstrip("/")
        self.connect_timeout = float(connect_timeout or 0)
        self.read_timeout = float(read_timeout or 0)
        self.total_timeout = float(total_timeout or 0)
        self.logger = get_logger("ai_agnt.providers.ollama")

    def _timeout_value(self, seconds: float):
        return None if float(seconds or 0) <= 0 else float(seconds)

    def _timeout(self) -> aiohttp.ClientTimeout:
        return aiohttp.ClientTimeout(
            total=self._timeout_value(self.total_timeout),
            connect=self._timeout_value(self.connect_timeout),
            sock_connect=self._timeout_value(self.connect_timeout),
            sock_read=self._timeout_value(self.read_timeout),
        )

    def is_running(self) -> bool:
        try:
            response = requests.get(f"{self.base_url}/api/tags", timeout=5)
            return response.status_code == 200
        except Exception:
            self.logger.exception("Ollama health check failed")
            return False

    def get_models_sync(self) -> List[str]:
        endpoints = ["/api/models", "/models", "/api/tags"]
        for endpoint in endpoints:
            try:
                response = requests.get(f"{self.base_url}{endpoint}", timeout=5)
                if response.status_code != 200:
                    continue
                data = response.json()
                models = self._extract_models(data)
                if models:
                    return models
            except Exception:
                continue
        return []

    async def get_models(self) -> List[str]:
        endpoints = ["/api/models", "/models", "/api/tags"]
        try:
            async with aiohttp.ClientSession() as session:
                for endpoint in endpoints:
                    async with session.get(f"{self.base_url}{endpoint}", timeout=5) as response:
                        if response.status != 200:
                            continue
                        data = await response.json()
                        models = self._extract_models(data)
                        if models:
                            return models
        except Exception:
            self.logger.exception("Ollama async model discovery failed")
        return []

    def _extract_models(self, data) -> List[str]:
        if isinstance(data, list):
            values = data
        elif isinstance(data, dict):
            values = data.get("models") or data.get("tags") or []
        else:
            values = []

        names = []
        for item in values:
            if isinstance(item, str):
                names.append(item)
            elif isinstance(item, dict) and item.get("name"):
                names.append(item["name"])
        return names

    def _build_prompt(self, messages: List[dict], system_prompt: Optional[str]) -> str:
        prompt = ""
        if system_prompt:
            prompt += f"[SYSTEM]\n{system_prompt}\n\n"
        for message in messages:
            role = message.get("role", "user")
            content = message.get("content", "")
            prompt += f"[{str(role).upper()}]\n{content}\n\n"
        prompt += "[ASSISTANT]\n"
        return prompt

    def _error_detail(self, data) -> str:
        if isinstance(data, dict):
            for key in ("error", "message", "detail"):
                value = data.get(key)
                if value:
                    return str(value)
        if isinstance(data, str) and data.strip():
            return data.strip()
        return ""

    def _http_error(self, status: int, model: str, data=None, *, stream: bool = False) -> ProviderError:
        detail = self._error_detail(data)
        prefix = "Ollama stream failed" if stream else "Ollama request failed"
        if status == 403:
            message = (
                f"{prefix} with HTTP 403 for model '{model}'. "
                "Ollama refused access to this model/request. Check that the model is available locally "
                "or that Ollama Cloud/authentication is configured correctly."
            )
        else:
            message = f"{prefix} with HTTP {status} for model '{model}'"
        if detail:
            message += f" Details: {detail[:500]}"
        return ProviderError(message)

    async def _read_error_payload(self, response):
        try:
            return await response.json()
        except Exception:
            try:
                return await response.text()
            except Exception:
                return None

    async def _iter_generate_chunks(self, response, model: str, cancel_checker=None) -> AsyncIterator[str]:
        async for line in response.content:
            if cancel_checker and cancel_checker():
                raise asyncio.CancelledError()
            if not line:
                continue
            try:
                data = json.loads(line.decode("utf-8"))
            except Exception:
                data = None
            if isinstance(data, dict):
                if data.get("error"):
                    raise ProviderError(f"Ollama returned an error for model '{model}': {data.get('error')}")
                yield data.get("response") or data.get("output") or ""
            elif isinstance(data, str):
                yield data

    async def generate_response(
        self,
        model: str,
        messages: List[dict],
        system_prompt: Optional[str] = None,
        cancel_checker=None,
    ) -> str:
        if cancel_checker and cancel_checker():
            raise asyncio.CancelledError()

        payload = {
            "model": model,
            "prompt": self._build_prompt(messages, system_prompt),
            "stream": True,
        }
        try:
            async with aiohttp.ClientSession(timeout=self._timeout()) as session:
                async with session.post(f"{self.base_url}/api/generate", json=payload) as response:
                    if cancel_checker and cancel_checker():
                        raise asyncio.CancelledError()
                    self.logger.info("provider=ollama model=%s status=%s", model, response.status)
                    if response.status == 404:
                        raise ProviderError(f"Ollama model not found: {model}")
                    if response.status != 200:
                        data = await self._read_error_payload(response)
                        raise self._http_error(response.status, model, data)
                    parts: List[str] = []
                    async for chunk in self._iter_generate_chunks(response, model, cancel_checker=cancel_checker):
                        if chunk:
                            parts.append(chunk)
                    return "".join(parts).strip()
        except asyncio.CancelledError:
            raise
        except ProviderError:
            raise
        except asyncio.TimeoutError as exc:
            self.logger.exception("Ollama request timed out")
            raise ProviderError(
                f"Ollama request timed out for model '{model}' at the network layer. "
                "AGNT has no application-level Ollama generation timeout configured."
            ) from exc
        except Exception as exc:
            self.logger.exception("Ollama request failed")
            raise ProviderError(f"Ollama connection failed: {type(exc).__name__} {exc!r}") from exc

    async def generate_response_stream(
        self,
        model: str,
        messages: List[dict],
        system_prompt: Optional[str] = None,
        cancel_checker=None,
    ) -> AsyncIterator[str]:
        if cancel_checker and cancel_checker():
            raise asyncio.CancelledError()

        payload = {
            "model": model,
            "prompt": self._build_prompt(messages, system_prompt),
            "stream": True,
        }
        try:
            async with aiohttp.ClientSession(timeout=self._timeout()) as session:
                async with session.post(f"{self.base_url}/api/generate", json=payload) as response:
                    self.logger.info("provider=ollama model=%s stream_status=%s", model, response.status)
                    if response.status == 404:
                        raise ProviderError(f"Ollama model not found: {model}")
                    if response.status != 200:
                        data = await self._read_error_payload(response)
                        raise self._http_error(response.status, model, data, stream=True)
                    async for chunk in self._iter_generate_chunks(response, model, cancel_checker=cancel_checker):
                        yield chunk
        except asyncio.CancelledError:
            raise
        except ProviderError:
            raise
        except asyncio.TimeoutError as exc:
            self.logger.exception("Ollama stream timed out")
            raise ProviderError(
                f"Ollama stream timed out for model '{model}' at the network layer. "
                "AGNT has no application-level Ollama generation timeout configured."
            ) from exc
        except Exception as exc:
            self.logger.exception("Ollama stream failed")
            raise ProviderError(f"Ollama stream failed: {type(exc).__name__} {exc!r}") from exc
