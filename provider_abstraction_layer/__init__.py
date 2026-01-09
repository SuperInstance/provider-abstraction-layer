"""
Provider Abstraction Layer
A unified interface for multiple AI API providers
"""

__version__ = "0.1.0"

from .models import (
    ProviderType,
    ChatMessage,
    GenerationRequest,
    GenerationResponse,
    ProviderConfig
)

from .base import BaseProvider

__all__ = [
    "ProviderType",
    "ChatMessage",
    "GenerationRequest",
    "GenerationResponse",
    "ProviderConfig",
    "BaseProvider"
]
