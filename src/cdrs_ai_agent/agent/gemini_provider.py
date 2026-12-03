"""Gemini adapter：實作 LLMProvider，把中立訊息轉成 google-genai 的格式。"""

from collections.abc import Sequence
from typing import Literal

from google import genai
from google.genai import types

from cdrs_ai_agent.agent.llm import (
    AssistantMessage,
    CallResult,
    LLMResponse,
    Message,
    ToolCall,
    ToolResultMessage,
    ToolSpec,
    UserMessage,
)


class GeminiProvider:
    """實作 LLMProvider。模型名稱由組裝點傳入（來自 .env 的 GEMINI_MODEL）。"""

    def __init__(self, client: genai.Client, model: str) -> None:
        self._client = client
        self._model = model

    def complete(
        self,
        *,
        system: str,
        messages: Sequence[Message],
        tools: Sequence[ToolSpec],
        max_tokens: int,
    ) -> LLMResponse:
        config = types.GenerateContentConfig(
            system_instruction=system,
            tools=[types.Tool(function_declarations=[_to_declaration(t) for t in tools])],
            # 關掉 SDK 自動執行工具：執行權留在 ToolExecutor
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
            max_output_tokens=max_tokens,
        )
        response = self._client.models.generate_content(
            model=self._model,
            contents=_to_contents(messages),
            config=config,
        )
        return _to_llm_response(response)


def _to_declaration(tool: ToolSpec) -> types.FunctionDeclaration:
    # parameters_json_schema 接受標準 JSON Schema（小寫 type），不用轉成大寫的 OpenAPI 格式
    return types.FunctionDeclaration(
        name=tool.name,
        description=tool.description,
        parameters_json_schema=tool.parameters,
    )


def _to_contents(messages: Sequence[Message]) -> list[types.Content]:
    # function response 需要函式名稱，但 CallResult 只有 call_id，
    # 所以先記下每個 call_id 對應的名稱
    names: dict[str, str] = {}
    contents: list[types.Content] = []
    for message in messages:
        match message:
            case UserMessage(text=text):
                contents.append(types.Content(role="user", parts=[types.Part(text=text)]))
            case AssistantMessage(text=text, tool_calls=calls):
                names.update({call.id: call.name for call in calls})
                parts: list[types.Part] = []
                if text:
                    parts.append(types.Part(text=text))
                parts.extend(_to_function_call_part(call) for call in calls)
                contents.append(types.Content(role="model", parts=parts))
            case ToolResultMessage(results=results):
                contents.append(
                    types.Content(
                        role="user",
                        parts=[_to_function_response_part(r, names) for r in results],
                    )
                )
            case _:
                raise TypeError(f"unknown message type: {type(message).__name__}")
    return contents


def _to_function_call_part(call: ToolCall) -> types.Part:
    # 簽章必須原樣放回：Gemini 3 沒有簽章會回 400
    return types.Part(
        function_call=types.FunctionCall(id=call.id, name=call.name, args=call.arguments),
        thought_signature=call.thought_signature,
    )


def _to_function_response_part(result: CallResult, names: dict[str, str]) -> types.Part:
    name = names.get(result.call_id)
    if name is None:
        raise ValueError(f"no function call matches result id {result.call_id!r}")
    # 成功用 output、失敗用 error（依官方 API 的 response 慣例，實際行為於 12-4c 實測確認）
    payload = {"error": result.content} if result.is_error else {"output": result.content}
    return types.Part(
        function_response=types.FunctionResponse(id=result.call_id, name=name, response=payload)
    )


def _to_llm_response(response: types.GenerateContentResponse) -> LLMResponse:
    usage = response.usage_metadata
    input_tokens = (usage.prompt_token_count or 0) if usage else 0
    output_tokens = (usage.candidates_token_count or 0) if usage else 0

    if not response.candidates:
        # 例如提示被安全機制擋下，沒有任何 candidate
        return LLMResponse(
            text="",
            tool_calls=(),
            stop_reason="other",
            input_tokens=input_tokens,
            output_tokens=output_tokens,
        )

    candidate = response.candidates[0]
    parts = list(candidate.content.parts or []) if candidate.content else []
    text = "".join(p.text for p in parts if p.text and not p.thought)

    # 有 function call 就是 tool_use，不看 finish_reason（實測它仍是 STOP）
    calls = [p for p in parts if p.function_call]
    tool_calls = tuple(
        ToolCall(
            id=part.function_call.id or f"{part.function_call.name}-{i}",
            name=part.function_call.name or "",
            arguments=dict(part.function_call.args or {}),
            thought_signature=part.thought_signature,
        )
        for i, part in enumerate(calls)
    )

    stop_reason: Literal["tool_use", "end_turn", "max_tokens", "other"]
    if tool_calls:
        stop_reason = "tool_use"
    elif candidate.finish_reason == types.FinishReason.STOP:
        stop_reason = "end_turn"
    elif candidate.finish_reason == types.FinishReason.MAX_TOKENS:
        stop_reason = "max_tokens"
    else:
        stop_reason = "other"

    return LLMResponse(
        text=text,
        tool_calls=tool_calls,
        stop_reason=stop_reason,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
    )
