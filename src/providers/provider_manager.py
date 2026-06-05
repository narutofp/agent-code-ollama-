from __future__ import annotations

import asyncio
from typing import AsyncIterator, Dict, List, Optional

from config.settings import (
    MODEL_PROVIDER,
    MODEL_PROVIDERS_CONFIG,
)
from src.app_logging import get_logger
from src.providers.base_provider import BaseModelProvider, ProviderError
from src.providers.ollama_provider import OllamaProvider


class ProviderManager(BaseModelProvider):
    """Routes model calls to Ollama only."""

    name = "provider_manager"

    def __init__(
        self,
        primary_provider: str = MODEL_PROVIDER,
        fallback_provider: str = "",
        enable_fallback: bool = False,
        providers: Optional[Dict[str, BaseModelProvider]] = None,
    ):
        self.logger = get_logger("ai_agnt.providers.manager")
        self.providers = providers or self._build_default_providers()
        self.primary_provider_name = "ollama"
        self.fallback_provider_name = None
        self.enable_fallback = False
        self.last_provider_used: Optional[str] = None
        self.last_model_used: Optional[str] = None

    @property
    def provider_name(self) -> str:
        return self.primary_provider_name

    @property
    def base_url(self) -> str:
        provider = self.providers.get(self.primary_provider_name)
        return getattr(provider, "base_url", "") if provider else ""

    def _build_default_providers(self) -> Dict[str, BaseModelProvider]:
        ollama_cfg = MODEL_PROVIDERS_CONFIG.get("ollama", {})
        return {
            "ollama": OllamaProvider(base_url=ollama_cfg.get("base_url")),
        }

    def _normalize_provider(self, provider_name: Optional[str]) -> Optional[str]:
        if not provider_name:
            return None
        value = str(provider_name).strip().lower()
        return "ollama" if value == "ollama" else None

    def select_provider(self, provider_name: str, fallback_provider: Optional[str] = None) -> None:
        normalized = self._normalize_provider(provider_name)
        if not normalized:
            raise ValueError(f"Unsupported provider: {provider_name}. AGNT is configured for Ollama only.")
        self.primary_provider_name = "ollama"
        self.fallback_provider_name = None
        self.enable_fallback = False
        self.logger.info(
            "MODEL_PROVIDER_SELECTED provider=%s fallback=disabled",
            self.primary_provider_name,
        )

    def is_running(self) -> bool:
        provider = self.providers.get(self.primary_provider_name)
        return provider.is_running() if provider else False

    def health(self) -> Dict[str, bool]:
        status = {}
        for name, provider in self.providers.items():
            status[name] = provider.is_running()
        return status

    def get_models_sync(self) -> List[str]:
        models = []
        for name in self._provider_order():
            provider = self.providers.get(name)
            if not provider:
                continue
            try:
                provider_models = provider.get_models_sync()
                if provider_models:
                    models.extend(provider_models)
                    if name == self.primary_provider_name:
                        break
            except Exception:
                self.logger.exception("Model discovery failed provider=%s", name)
        return [model for index, model in enumerate(models) if model and model not in models[:index]]

    async def get_models(self) -> List[str]:
        models = []
        for name in self._provider_order():
            provider = self.providers.get(name)
            if not provider:
                continue
            try:
                provider_models = await provider.get_models()
                if provider_models:
                    models.extend(provider_models)
                    if name == self.primary_provider_name:
                        break
            except Exception:
                self.logger.exception("Async model discovery failed provider=%s", name)
        return [model for index, model in enumerate(models) if model and model not in models[:index]]

    def _provider_order(self) -> List[str]:
        return ["ollama"]

    def _model_for_provider(self, requested_model: str, provider_name: str) -> str:
        return requested_model

    async def close_session(self) -> None:
        for provider in self.providers.values():
            await provider.close_session()

    async def generate_response(
        self,
        model: str,
        messages: List[dict],
        system_prompt: Optional[str] = None,
        cancel_checker=None,
    ) -> str:
        errors = []
        for provider_name in self._provider_order():
            provider = self.providers.get(provider_name)
            if not provider:
                continue
            provider_model = self._model_for_provider(model, provider_name)
            try:
                self.logger.info("MODEL_REQUEST provider=%s model=%s stream=false", provider_name, provider_model)
                response = await provider.generate_response(
                    model=provider_model,
                    messages=messages,
                    system_prompt=system_prompt,
                    cancel_checker=cancel_checker,
                )
                self.last_provider_used = provider_name
                self.last_model_used = provider_model
                self.logger.info("MODEL_RESPONSE provider=%s model=%s", provider_name, provider_model)
                return response
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                errors.append(f"{provider_name}: {exc}")
                self.logger.exception("MODEL_PROVIDER_FAILED provider=%s model=%s", provider_name, provider_model)
                break

        message = "Ollama model provider failed: " + " | ".join(errors)
        raise ProviderError(message)

    async def generate_response_stream(
        self,
        model: str,
        messages: List[dict],
        system_prompt: Optional[str] = None,
        cancel_checker=None,
    ) -> AsyncIterator[str]:
        errors = []
        for provider_name in self._provider_order():
            provider = self.providers.get(provider_name)
            if not provider:
                continue
            provider_model = self._model_for_provider(model, provider_name)
            try:
                self.logger.info("MODEL_REQUEST provider=%s model=%s stream=true", provider_name, provider_model)
                async for chunk in provider.generate_response_stream(
                    model=provider_model,
                    messages=messages,
                    system_prompt=system_prompt,
                    cancel_checker=cancel_checker,
                ):
                    self.last_provider_used = provider_name
                    self.last_model_used = provider_model
                    yield chunk
                self.logger.info("MODEL_RESPONSE provider=%s model=%s stream=true", provider_name, provider_model)
                return
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                errors.append(f"{provider_name}: {exc}")
                self.logger.exception("MODEL_PROVIDER_FAILED provider=%s model=%s stream=true", provider_name, provider_model)
                break

        raise ProviderError("Ollama model provider failed: " + " | ".join(errors))
