"""
Tests for Provider Abstraction Layer
"""

import pytest
from provider_abstraction_layer import (
    ProviderType,
    ChatMessage,
    GenerationRequest,
    GenerationResponse,
    ProviderConfig,
    BaseProvider
)


class MockProvider(BaseProvider):
    """Mock provider for testing"""

    async def generate(self, request):
        from provider_abstraction_layer import GenerationResponse
        return GenerationResponse(
            request_id="test-123",
            content="Test response",
            provider_used=self.provider_type,
            model_used=self.model_name,
            input_tokens=10,
            output_tokens=5,
            cost_usd=0.0001,
            processing_time_ms=100
        )

    async def generate_stream(self, request):
        yield "Test"
        yield " "
        yield "stream"

    def calculate_cost(self, input_tokens, output_tokens):
        return (input_tokens * self.config.cost_per_1m_input_tokens / 1_000_000 +
                output_tokens * self.config.cost_per_1m_output_tokens / 1_000_000)

    def _extract_content(self, response_data):
        return response_data.get("content", "")


def test_provider_config():
    """Test provider configuration"""
    config = ProviderConfig(
        provider=ProviderType.OPENAI,
        model_name="gpt-4",
        api_key="test-key",
        base_url="https://api.openai.com/v1",
        cost_per_1m_input_tokens=10.0,
        cost_per_1m_output_tokens=20.0,
        max_tokens=8192
    )

    assert config.provider == ProviderType.OPENAI
    assert config.model_name == "gpt-4"
    assert config.is_active is True


def test_generation_request():
    """Test generation request"""
    request = GenerationRequest(
        messages=[
            ChatMessage(role="user", content="Hello")
        ],
        temperature=0.7,
        max_tokens=100
    )

    assert len(request.messages) == 1
    assert request.temperature == 0.7
    assert request.stream is False


def test_request_validation():
    """Test request validation"""
    config = ProviderConfig(
        provider=ProviderType.OPENAI,
        model_name="gpt-4",
        api_key="test-key",
        base_url="https://api.openai.com/v1",
        cost_per_1m_input_tokens=10.0,
        cost_per_1m_output_tokens=20.0,
        max_tokens=8192
    )

    provider = MockProvider(config)

    # Valid request
    request = GenerationRequest(
        messages=[ChatMessage(role="user", content="Hello")],
        temperature=0.7
    )
    provider.validate_request(request)  # Should not raise

    # Invalid temperature
    with pytest.raises(ValueError):
        invalid_request = GenerationRequest(
            messages=[ChatMessage(role="user", content="Hello")],
            temperature=3.0  # Invalid
        )
        provider.validate_request(invalid_request)


def test_cost_calculation():
    """Test cost calculation"""
    config = ProviderConfig(
        provider=ProviderType.OPENAI,
        model_name="gpt-4",
        api_key="test-key",
        base_url="https://api.openai.com/v1",
        cost_per_1m_input_tokens=10.0,
        cost_per_1m_output_tokens=20.0,
        max_tokens=8192
    )

    provider = MockProvider(config)

    # 1000 input tokens, 500 output tokens
    cost = provider.calculate_cost(1000, 500)
    expected = (1000 * 10.0 / 1_000_000) + (500 * 20.0 / 1_000_000)
    assert cost == expected


@pytest.mark.asyncio
async def test_mock_provider():
    """Test mock provider"""
    config = ProviderConfig(
        provider=ProviderType.OPENAI,
        model_name="gpt-4",
        api_key="test-key",
        base_url="https://api.openai.com/v1",
        cost_per_1m_input_tokens=10.0,
        cost_per_1m_output_tokens=20.0,
        max_tokens=8192
    )

    provider = MockProvider(config)

    request = GenerationRequest(
        messages=[ChatMessage(role="user", content="Hello")],
        temperature=0.7
    )

    response = await provider.generate(request)
    assert response.content == "Test response"
    assert response.provider_used == ProviderType.OPENAI
