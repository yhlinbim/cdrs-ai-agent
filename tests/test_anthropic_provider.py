from types import SimpleNamespace as NS
from typing import Any

from cdrs_ai_agent.agent.anthropic_provider import DEFAULT_MODEL, AnthropicProvider
from cdrs_ai_agent.agent.llm import (
    AssistantMessage,
    CallResult,
    ToolCall,
    ToolResultMessage,
    ToolSpec,
    UserMessage,
)


class FakeMessages:
    def __init__(self, response: Any) -> None:
        self._response = response
        self.kwargs: dict[str, Any] = {}

    def create(self, **kwargs: Any) -> Any:
        self.kwargs = kwargs
        return self._response


class FakeClient:
    def __init__(self, response: Any) -> None:
        self.messages = FakeMessages(response)


def _response(stop_reason: str, content: list[Any]) -> Any:
    return NS(stop_reason=stop_reason, content=content, usage=NS(input_tokens=10, output_tokens=5))


def _provider(response: Any) -> tuple[AnthropicProvider, FakeClient]:
    client = FakeClient(response)
    return AnthropicProvider(client), client


def test_tool_use_response_becomes_neutral_types() -> None:
    content = [
        NS(type="text", text="我來查"),
        NS(type="tool_use", id="toolu_1", name="get_pending_reports", input={"older_than_days": 5}),
    ]
    provider, _ = _provider(_response("tool_use", content))

    result = provider.complete(system="s", messages=[UserMessage("問")], tools=[], max_tokens=1024)

    assert result.stop_reason == "tool_use"
    assert result.text == "我來查"
    assert result.tool_calls == (
        ToolCall("toolu_1", "get_pending_reports", {"older_than_days": 5}),
    )
    assert (result.input_tokens, result.output_tokens) == (10, 5)


def test_end_turn_response_has_no_tool_calls() -> None:
    provider, _ = _provider(_response("end_turn", [NS(type="text", text="答案")]))

    result = provider.complete(system="s", messages=[UserMessage("問")], tools=[], max_tokens=1024)

    assert result.stop_reason == "end_turn"
    assert result.text == "答案"
    assert result.tool_calls == ()


def test_unknown_stop_reason_becomes_other() -> None:
    provider, _ = _provider(_response("some_new_value", [NS(type="text", text="x")]))

    result = provider.complete(system="s", messages=[UserMessage("問")], tools=[], max_tokens=1024)

    assert result.stop_reason == "other"


def test_outgoing_request_uses_anthropic_wire_format() -> None:
    provider, client = _provider(_response("end_turn", [NS(type="text", text="好")]))
    messages = [
        UserMessage("問題"),
        AssistantMessage("", (ToolCall("toolu_1", "f", {"a": 1}),)),
        ToolResultMessage((CallResult("toolu_1", "ok"),)),
    ]

    provider.complete(
        system="S",
        messages=messages,
        tools=[ToolSpec("f", "說明", {"type": "object"})],
        max_tokens=1024,
    )

    sent = client.messages.kwargs
    assert sent["model"] == DEFAULT_MODEL
    assert sent["system"] == "S"
    assert sent["max_tokens"] == 1024
    assert sent["tools"] == [
        {"name": "f", "description": "說明", "input_schema": {"type": "object"}}
    ]
    assert sent["messages"] == [
        {"role": "user", "content": "問題"},
        {
            "role": "assistant",
            "content": [{"type": "tool_use", "id": "toolu_1", "name": "f", "input": {"a": 1}}],
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": "toolu_1",
                    "content": "ok",
                    "is_error": False,
                }
            ],
        },
    ]
