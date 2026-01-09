"""
Data models for Provider Abstraction Layer
"""

from datetime import datetime, timezone
from typing import Optional, Dict, Any, List
from enum import Enum
from pydantic import BaseModel, Field, validator


class ProviderType(str, Enum):
    """Supported provider types"""
    GLM = "glm"
    DEEPSEEK = "deepseek"
    CLAUDE = "claude"
    OPENAI = "openai"
    DEEPINFRA = "deepinfra"


class ChatMessage(BaseModel):
    """Chat message"""
    role: str  # system, user, assistant
    content: str
    name: Optional[str] = None


class GenerationRequest(BaseModel):
    """Text generation request"""
    messages: List[ChatMessage]
    max_tokens: Optional[int] = None
    temperature: float = 0.7
    top_p: float = 1.0
    stream: bool = False
    metadata: Dict[str, Any] = Field(default_factory=dict)

    @validator('messages')
    def validate_messages(cls, v):
        if not v:
            raise ValueError('Messages cannot be empty')
        return v

    @validator('temperature')
    def validate_temperature(cls, v):
        if not 0 <= v <= 2:
            raise ValueError('Temperature must be between 0 and 2')
        return v


class GenerationResponse(BaseModel):
    """Text generation response"""
    request_id: str
    content: str
    provider_used: ProviderType
    model_used: str
    input_tokens: int
    output_tokens: int
    cost_usd: float
    processing_time_ms: int
    metadata: Dict[str, Any] = Field(default_factory=dict)


class ProviderConfig(BaseModel):
    """Provider configuration"""
    provider: ProviderType
    model_name: str
    api_key: str
    base_url: str
    cost_per_1m_input_tokens: float
    cost_per_1m_output_tokens: float
    max_tokens: int
    timeout: int = 30
    max_retries: int = 3
    rate_limit_per_minute: int = 60
    is_active: bool = True
