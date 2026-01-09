"""
Tests for Provider Abstraction Layer Models
"""

import pytest
from datetime import datetime, timezone
from provider_abstraction_layer import (
    ProviderType,
    ChatMessage,
    GenerationRequest,
    GenerationResponse,
    ProviderConfig
)


def test_provider_type_enum():
    """Test ProviderType enum values"""
    assert ProviderType.GLM == "glm"
    assert ProviderType.DEEPSEEK == "deepseek"
    assert ProviderType.CLAUDE == "claude"
    assert ProviderType.OPENAI == "openai"
    assert ProviderType.DEEPINFRA == "deepinfra"


def test_chat_message_creation():
    """Test ChatMessage creation"""
    message = ChatMessage(
        role="user",
        content="Hello, world!"
    )

    assert message.role == "user"
    assert message.content == "Hello, world!"
    assert message.name is None


def test_chat_message_with_name():
    """Test ChatMessage with optional name field"""
    message = ChatMessage(
        role="user",
        content="Hello",
        name="John"
    )

    assert message.name == "John"


def test_generation_request_minimal():
    """Test GenerationRequest with minimal fields"""
    request = GenerationRequest(
        messages=[
            ChatMessage(role="user", content="Hello")
        ]
    )

    assert len(request.messages) == 1
    assert request.max_tokens is None
    assert request.temperature == 0.7  # Default
    assert request.top_p == 1.0  # Default
    assert request.stream is False  # Default


def test_generation_request_full():
    """Test GenerationRequest with all fields"""
    request = GenerationRequest(
        messages=[
            ChatMessage(role="system", content="You are helpful"),
            ChatMessage(role="user", content="Hello")
        ],
        max_tokens=100,
        temperature=0.5,
        top_p=0.9,
        stream=True,
        metadata={"request_id": "test-123"}
    )

    assert len(request.messages) == 2
    assert request.max_tokens == 100
    assert request.temperature == 0.5
    assert request.top_p == 0.9
    assert request.stream is True
    assert request.metadata["request_id"] == "test-123"


def test_generation_request_validation_empty_messages():
    """Test GenerationRequest validation with empty messages"""
    with pytest.raises(ValueError, match="Messages cannot be empty"):
        GenerationRequest(messages=[])


def test_generation_request_validation_invalid_temperature():
    """Test GenerationRequest validation with invalid temperature"""
    with pytest.raises(ValueError, match="Temperature must be between 0 and 2"):
        GenerationRequest(
            messages=[ChatMessage(role="user", content="Hello")],
            temperature=3.0
        )

    with pytest.raises(ValueError, match="Temperature must be between 0 and 2"):
        GenerationRequest(
            messages=[ChatMessage(role="user", content="Hello")],
            temperature=-0.5
        )


def test_generation_response_creation():
    """Test GenerationResponse creation"""
    response = GenerationResponse(
        request_id="req-123",
        content="Hello! How can I help?",
        provider_used=ProviderType.OPENAI,
        model_used="gpt-4",
        input_tokens=10,
        output_tokens=20,
        cost_usd=0.001,
        processing_time_ms=500
    )

    assert response.request_id == "req-123"
    assert response.content == "Hello! How can I help?"
    assert response.provider_used == ProviderType.OPENAI
    assert response.model_used == "gpt-4"
    assert response.input_tokens == 10
    assert response.output_tokens == 20
    assert response.cost_usd == 0.001
    assert response.processing_time_ms == 500
    assert response.metadata == {}


def test_generation_response_with_metadata():
    """Test GenerationResponse with metadata"""
    response = GenerationResponse(
        request_id="req-123",
        content="Hello!",
        provider_used=ProviderType.CLAUDE,
        model_used="claude-3-opus",
        input_tokens=10,
        output_tokens=20,
        cost_usd=0.002,
        processing_time_ms=300,
        metadata={"cache_hit": False, "retry_count": 0}
    )

    assert response.metadata["cache_hit"] is False
    assert response.metadata["retry_count"] == 0


def test_provider_config_creation():
    """Test ProviderConfig creation"""
    config = ProviderConfig(
        provider=ProviderType.OPENAI,
        model_name="gpt-4",
        api_key="sk-test-key",
        base_url="https://api.openai.com/v1",
        cost_per_1m_input_tokens=10.0,
        cost_per_1m_output_tokens=30.0,
        max_tokens=8192
    )

    assert config.provider == ProviderType.OPENAI
    assert config.model_name == "gpt-4"
    assert config.api_key == "sk-test-key"
    assert config.base_url == "https://api.openai.com/v1"
    assert config.cost_per_1m_input_tokens == 10.0
    assert config.cost_per_1m_output_tokens == 30.0
    assert config.max_tokens == 8192


def test_provider_config_defaults():
    """Test ProviderConfig default values"""
    config = ProviderConfig(
        provider=ProviderType.CLAUDE,
        model_name="claude-3-sonnet",
        api_key="sk-ant-test",
        base_url="https://api.anthropic.com/v1",
        cost_per_1m_input_tokens=3.0,
        cost_per_1m_output_tokens=15.0,
        max_tokens=200000
    )

    assert config.timeout == 30  # Default
    assert config.max_retries == 3  # Default
    assert config.rate_limit_per_minute == 60  # Default
    assert config.is_active is True  # Default


def test_provider_config_all_fields():
    """Test ProviderConfig with all fields"""
    config = ProviderConfig(
        provider=ProviderType.DEEPSEEK,
        model_name="deepseek-chat",
        api_key="test-key",
        base_url="https://api.deepseek.com/v1",
        cost_per_1m_input_tokens=1.0,
        cost_per_1m_output_tokens=2.0,
        max_tokens=4096,
        timeout=60,
        max_retries=5,
        rate_limit_per_minute=120,
        is_active=False
    )

    assert config.timeout == 60
    assert config.max_retries == 5
    assert config.rate_limit_per_minute == 120
    assert config.is_active is False


def test_chat_message_system_role():
    """Test ChatMessage with system role"""
    message = ChatMessage(
        role="system",
        content="You are a helpful assistant."
    )
    assert message.role == "system"


def test_chat_message_assistant_role():
    """Test ChatMessage with assistant role"""
    message = ChatMessage(
        role="assistant",
        content="The answer is 42."
    )
    assert message.role == "assistant"


def test_generation_request_multiple_messages():
    """Test GenerationRequest with conversation history"""
    request = GenerationRequest(
        messages=[
            ChatMessage(role="system", content="You are helpful"),
            ChatMessage(role="user", content="What is 2+2?"),
            ChatMessage(role="assistant", content="It is 4"),
            ChatMessage(role="user", content="Are you sure?")
        ]
    )

    assert len(request.messages) == 4
    assert request.messages[0].role == "system"
    assert request.messages[3].content == "Are you sure?"


def test_generation_request_edge_temperatures():
    """Test GenerationRequest with edge temperature values"""
    # Minimum valid temperature
    request1 = GenerationRequest(
        messages=[ChatMessage(role="user", content="Hello")],
        temperature=0.0
    )
    assert request1.temperature == 0.0

    # Maximum valid temperature
    request2 = GenerationRequest(
        messages=[ChatMessage(role="user", content="Hello")],
        temperature=2.0
    )
    assert request2.temperature == 2.0


def test_generation_response_with_different_providers():
    """Test GenerationResponse with different providers"""
    providers = [
        ProviderType.GLM,
        ProviderType.DEEPSEEK,
        ProviderType.CLAUDE,
        ProviderType.OPENAI,
        ProviderType.DEEPINFRA
    ]

    for provider in providers:
        response = GenerationResponse(
            request_id=f"req-{provider.value}",
            content="Test response",
            provider_used=provider,
            model_used="test-model",
            input_tokens=10,
            output_tokens=10,
            cost_usd=0.001,
            processing_time_ms=100
        )
        assert response.provider_used == provider


def test_provider_config_for_all_providers():
    """Test ProviderConfig for all provider types"""
    provider_configs = [
        (ProviderType.GLM, "glm-4", "https://open.bigmodel.cn/api/paas/v4"),
        (ProviderType.DEEPSEEK, "deepseek-chat", "https://api.deepseek.com/v1"),
        (ProviderType.CLAUDE, "claude-3-opus", "https://api.anthropic.com/v1"),
        (ProviderType.OPENAI, "gpt-4-turbo", "https://api.openai.com/v1"),
        (ProviderType.DEEPINFRA, "mistralai/Mixtral-8x7B-Instruct-v0.1", "https://api.deepinfra.com/v1/openai")
    ]

    for provider, model, base_url in provider_configs:
        config = ProviderConfig(
            provider=provider,
            model_name=model,
            api_key=f"test-key-{provider.value}",
            base_url=base_url,
            cost_per_1m_input_tokens=1.0,
            cost_per_1m_output_tokens=2.0,
            max_tokens=4096
        )
        assert config.provider == provider
        assert config.model_name == model
