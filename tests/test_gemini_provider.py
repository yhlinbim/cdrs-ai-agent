from typing import Any

from google.genai import types

from cdrs_ai_agent.agent.gemini_provider import GeminiProvider
from cdrs_ai_agent.agent.llm import (
    AssistantMessage,
    CallResult,
    ToolCall,
    ToolResultMessage,
    ToolSpec,
    UserMessage,
)

GET_PENDING = ToolSpec(
    name="get_pending_reports",
    description="查詢超過指定天數仍待簽的日報",
    parameters={
        "type": "object",
        "properties": {"older_than_days": {"type": "integer"}},
        "required": ["older_than_days"],
    },
)


class FakeModels:
    def __init__(self, response: types.GenerateContentResponse) -> None:
        self._response = response
        self.calls: list[dict[str, Any]] = []

    def generate_content(self, **kwargs: Any) -> types.GenerateContentResponse:
        self.calls.append(kwargs)
        return self._response


class FakeClient:
    def __init__(self, response: types.GenerateContentResponse) -> None:
        self.models = FakeModels(response)


def _response(
    parts: list[types.Part],
    finish: types.FinishReason = types.FinishReason.STOP,
) -> types.GenerateContentResponse:
    return types.GenerateContentResponse(
        candidates=[
            types.Candidate(
                content=types.Content(role="model", parts=parts),
                finish_reason=finish,
            )
        ],
        usage_metadata=types.GenerateContentResponseUsageMetadata(
            prompt_token_count=80,
            candidates_token_count=20,
        ),
    )


def _complete(provider: GeminiProvider, messages: list[Any]) -> Any:
    return provider.complete(
        system="sys",
        messages=messages,
        tools=[GET_PENDING],
        max_tokens=1024,
    )


def test_function_call_mapped_to_tool_call_with_signature() -> None:
    part = types.Part(
        function_call=types.FunctionCall(
            id="call_1",
            name="get_pending_reports",
            args={"older_than_days": 5},
        ),
        thought_signature=b"sig",
    )
    provider = GeminiProvider(FakeClient(_response([part])), model="m")

    result = _complete(provider, [UserMessage(text="q")])

    assert result.stop_reason == "tool_use"
    assert result.tool_calls == (
        ToolCall(
            id="call_1",
            name="get_pending_reports",
            arguments={"older_than_days": 5},
            thought_signature=b"sig",
        ),
    )
    assert result.input_tokens == 80
    assert result.output_tokens == 20


def test_text_response_is_end_turn() -> None:
    provider = GeminiProvider(FakeClient(_response([types.Part(text="你好")])), model="m")

    result = _complete(provider, [UserMessage(text="q")])

    assert result.stop_reason == "end_turn"
    assert result.text == "你好"
    assert result.tool_calls == ()


def test_max_tokens_is_mapped() -> None:
    provider = GeminiProvider(
        FakeClient(_response([types.Part(text="截")], types.FinishReason.MAX_TOKENS)),
        model="m",
    )

    result = _complete(provider, [UserMessage(text="q")])

    assert result.stop_reason == "max_tokens"


def test_no_candidates_is_other() -> None:
    empty = types.GenerateContentResponse(candidates=None, usage_metadata=None)
    provider = GeminiProvider(FakeClient(empty), model="m")

    result = _complete(provider, [UserMessage(text="q")])

    assert result.stop_reason == "other"
    assert result.text == ""


def test_request_disables_auto_calling_and_sets_schema() -> None:
    client = FakeClient(_response([types.Part(text="ok")]))
    provider = GeminiProvider(client, model="gemini-test")

    _complete(provider, [UserMessage(text="q")])

    call = client.models.calls[0]
    config = call["config"]
    assert call["model"] == "gemini-test"
    assert config.system_instruction == "sys"
    assert config.max_output_tokens == 1024
    assert config.automatic_function_calling.disable is True
    declaration = config.tools[0].function_declarations[0]
    assert declaration.name == "get_pending_reports"
    assert declaration.parameters_json_schema == GET_PENDING.parameters


def test_history_keeps_signature_and_function_name() -> None:
    client = FakeClient(_response([types.Part(text="ok")]))
    provider = GeminiProvider(client, model="m")
    messages = [
        UserMessage(text="q"),
        AssistantMessage(
            text="",
            tool_calls=(
                ToolCall(
                    id="call_1",
                    name="get_pending_reports",
                    arguments={"older_than_days": 5},
                    thought_signature=b"sig",
                ),
            ),
        ),
        ToolResultMessage(results=(CallResult(call_id="call_1", content="[]"),)),
    ]

    _complete(provider, messages)

    contents = client.models.calls[0]["contents"]
    function_call_part = contents[1].parts[0]
    assert function_call_part.function_call.id == "call_1"
    assert function_call_part.thought_signature == b"sig"
    function_response = contents[2].parts[0].function_response
    assert function_response.id == "call_1"
    assert function_response.name == "get_pending_reports"
    assert function_response.response == {"output": "[]"}


def test_error_result_uses_error_key() -> None:
    client = FakeClient(_response([types.Part(text="ok")]))
    provider = GeminiProvider(client, model="m")
    messages = [
        UserMessage(text="q"),
        AssistantMessage(
            text="",
            tool_calls=(ToolCall(id="call_1", name="get_pending_reports", arguments={}),),
        ),
        ToolResultMessage(results=(CallResult(call_id="call_1", content="逾時", is_error=True),)),
    ]

    _complete(provider, messages)

    function_response = client.models.calls[0]["contents"][2].parts[0].function_response
    assert function_response.response == {"error": "逾時"}


def test_unknown_result_id_raises() -> None:
    import pytest

    provider = GeminiProvider(FakeClient(_response([types.Part(text="ok")])), model="m")
    messages = [ToolResultMessage(results=(CallResult(call_id="nope", content="x"),))]

    with pytest.raises(ValueError):
        _complete(provider, messages)
