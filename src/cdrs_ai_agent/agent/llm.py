"""LLM 介面（provider 中立）。loop 只認識這裡的型別，不認識 anthropic 或 google-genai。"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal, Protocol


@dataclass(frozen=True, slots=True)
class ToolSpec:
    """工具定義。parameters 是 JSON Schema，Anthropic 與 Gemini 都接受這種形式。"""

    name: str
    description: str
    parameters: dict[str, Any]


@dataclass(frozen=True, slots=True)
class ToolCall:
    """模型要求呼叫的一個工具。id 用來把結果配對回去。"""

    id: str
    name: str
    arguments: dict[str, Any]
    # Gemini 3 系列的 thought signature；只有 Gemini adapter 會填，Anthropic 忽略
    thought_signature: bytes | None = None


@dataclass(frozen=True, slots=True)
class CallResult:
    """工具執行結果。命名為 CallResult，避免和 tools.py 的 ToolResult 混淆。"""

    call_id: str
    content: str
    is_error: bool = False


@dataclass(frozen=True, slots=True)
class UserMessage:
    text: str


@dataclass(frozen=True, slots=True)
class AssistantMessage:
    text: str
    tool_calls: tuple[ToolCall, ...] = ()


@dataclass(frozen=True, slots=True)
class ToolResultMessage:
    """一次回傳所有結果，對應 Anthropic「所有 tool_result 放同一則 user 訊息」的規則。"""

    results: tuple[CallResult, ...]


Message = UserMessage | AssistantMessage | ToolResultMessage


@dataclass(frozen=True, slots=True)
class LLMResponse:
    text: str
    tool_calls: tuple[ToolCall, ...]
    stop_reason: Literal["tool_use", "end_turn", "max_tokens", "other"]
    input_tokens: int
    output_tokens: int


class LLMProvider(Protocol):
    """介面：loop 依賴這個，adapter 實作這個。結構型，不需要繼承。"""

    def complete(
        self,
        *,
        system: str,
        messages: Sequence[Message],
        tools: Sequence[ToolSpec],
        max_tokens: int,
    ) -> LLMResponse: ...
