import pytest

from cdrs_ai_agent.agent.__main__ import build_provider
from cdrs_ai_agent.agent.anthropic_provider import AnthropicProvider
from cdrs_ai_agent.agent.gemini_provider import GeminiProvider


def test_build_anthropic(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")

    assert isinstance(build_provider("anthropic"), AnthropicProvider)


def test_build_gemini(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

    assert isinstance(build_provider("gemini"), GeminiProvider)


def test_unknown_provider_exits() -> None:
    with pytest.raises(SystemExit):
        build_provider("openai")
