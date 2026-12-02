"""Anthropic 的 LLMProvider 實作（adapter）。

這裡是唯一認識 anthropic SDK 格式的地方：把 llm.py 的中立型別轉成 Anthropic 的格式，
再把回應轉回 LLMResponse。
"""

from collections.abc import Sequence
from typing import Any

from anthropic import Anthropic

from cdrs_ai_agent.agent.llm import (
    AssistantMessage,
    LLMResponse,
    Message,
    ToolCall,
    ToolResultMessage,
    ToolSpec,
    UserMessage,
)

DEFAULT_MODEL = "claude-haiku-4-5-20251001"
_KNOWN_STOP_REASONS = frozenset({"tool_use", "end_turn", "max_tokens"})


class AnthropicProvider:
    """實作 LLMProvider。Protocol 是結構型，不需要寫繼承。"""

    def __init__(self, client: Anthropic, model: str = DEFAULT_MODEL) -> None:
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
        response = self._client.messages.create(
            model=self._model,
            max_tokens=max_tokens,
            system=system,
            tools=[_to_tool_param(t) for t in tools],
            messages=[_to_wire(m) for m in messages],
        )
        text = "".join(b.text for b in response.content if b.type == "text")
        tool_calls = tuple(
            ToolCall(id=b.id, name=b.name, arguments=b.input)
            for b in response.content
            if b.type == "tool_use"
        )
        stop_reason = (
            response.stop_reason if response.stop_reason in _KNOWN_STOP_REASONS else "other"
        )
        return LLMResponse(
            text=text,
            tool_calls=tool_calls,
            stop_reason=stop_reason,
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
        )


def _to_tool_param(tool: ToolSpec) -> dict[str, Any]:
    return {"name": tool.name, "description": tool.description, "input_schema": tool.parameters}


def _to_wire(message: Message) -> dict[str, Any]:
    match message:
        case UserMessage(text=text):
            return {"role": "user", "content": text}
        case AssistantMessage(text=text, tool_calls=calls):
            blocks: list[dict[str, Any]] = []
            if text:
                blocks.append({"type": "text", "text": text})
            blocks.extend(
                {"type": "tool_use", "id": c.id, "name": c.name, "input": c.arguments}
                for c in calls
            )
            return {"role": "assistant", "content": blocks}
        case ToolResultMessage(results=results):
            # 官方規則：所有 tool_result 放在同一則 user 訊息
            return {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": r.call_id,
                        "content": r.content,
                        "is_error": r.is_error,
                    }
                    for r in results
                ],
            }
    raise TypeError(f"unknown message type: {type(message).__name__}")
