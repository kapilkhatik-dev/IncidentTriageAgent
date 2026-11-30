"""OpenRouter configuration and LangChain provider contract."""

import pytest
from pydantic import ValidationError

from src.agent.classify import ClassificationResult
from src.agent.prompts import TriagePlan
from src.config.settings import Settings
from src.providers.llm import get_llm_provider


def test_openrouter_requires_its_own_key():
    with pytest.raises(ValidationError, match="OPENROUTER_API_KEY is required"):
        Settings(
            embedding_provider="chroma_onnx",
            llm_provider="openrouter",
            openrouter_api_key="",
        )


def test_openrouter_supports_both_structured_agent_steps():
    settings = Settings(
        embedding_provider="chroma_onnx",
        llm_provider="openrouter",
        openrouter_api_key="test-only-key",
        openrouter_model="google/gemini-2.5-flash",
    )
    model = get_llm_provider(settings)

    assert type(model).__name__ == "ChatOpenAI"
    assert model.model_name == settings.active_llm_model
    assert str(model.openai_api_base) == "https://openrouter.ai/api/v1"
    assert "test-only-key" not in repr(settings)
    assert model.with_structured_output(ClassificationResult)
    assert model.with_structured_output(TriagePlan)
