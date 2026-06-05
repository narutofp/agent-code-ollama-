from __future__ import annotations

from abc import ABC, abstractmethod
from typing import AsyncIterator, List, Optional


class ProviderError(RuntimeError):
    """Raised when a model provider cannot complete a request."""


class BaseModelProvider(ABC):
    """Common interface implemented by model providers."""

    name = "base"
    base_url = ""

    @abstractmethod
    def is_running(self) -> bool:
        """Return True when the provider endpoint is reachable."""

    def get_models_sync(self) -> List[str]:
        return []

    async def get_models(self) -> List[str]:
        return self.get_models_sync()

    async def close_session(self) -> None:
        return None

    @abstractmethod
    async def generate_response(
        self,
        model: str,
        messages: List[dict],
        system_prompt: Optional[str] = None,
        cancel_checker=None,
    ) -> str:
        """Generate a full non-streaming response."""

    @abstractmethod
    async def generate_response_stream(
        self,
        model: str,
        messages: List[dict],
        system_prompt: Optional[str] = None,
        cancel_checker=None,
    ) -> AsyncIterator[str]:
        """Generate a streaming response."""
        if False:
            yield ""
