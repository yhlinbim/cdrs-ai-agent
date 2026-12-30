"""Agent loop：讓模型反覆使用工具，直到能回答使用者的問題。

這裡只認識 llm.py 的中立型別，不認識任何 SDK。
"""

import logging
from dataclasses import dataclass
from datetime import date

from cdrs_ai_agent.agent.llm import (
    AssistantMessage,
    CallResult,
    LLMProvider,
    Message,
    ToolResultMessage,
    ToolSpec,
    UserMessage,
)
from cdrs_ai_agent.agent.tools import TOOL_DEFINITIONS, ToolExecutor

logger = logging.getLogger(__name__)

MAX_TURNS = 5
MAX_TOKENS = 1024

TOOL_SPECS: tuple[ToolSpec, ...] = tuple(
    ToolSpec(name=t["name"], description=t["description"], parameters=t["input_schema"])
    for t in TOOL_DEFINITIONS
)

SYSTEM_TEMPLATE = (
    "你是營造業的工地助理，協助主管掌握施工日報的簽核狀況。"
    "今天是 {today}。"
    "需要日報資料時一定要用工具查詢，不要自己猜；工具查不到或發生錯誤就照實說。"
    "只有使用者明確說「超過 N 天」時才能使用 older_than_days；"
    "「這一個月」「最近」等時段詞不是天數，要先澄清，不要換算成天數。"
    "如果問題含糊，或工具只能回答一部分，要先說明限制或請使用者澄清，"
    "不要把部分結果說成完整答案。"
    "用繁體中文回答，不要使用 Markdown 格式，回答簡短。"
)


@dataclass(frozen=True, slots=True)
class AgentAnswer:
    """一次提問的結果，連同用了多少資源。"""

    text: str
    turns: int
    tool_calls: int
    input_tokens: int
    output_tokens: int


class ReportAgent:
    """施工日報助理：把使用者的問題交給 LLM，需要資料時執行工具。"""

    def __init__(
        self,
        provider: LLMProvider,
        executor: ToolExecutor,
        today: date,
        max_turns: int = MAX_TURNS,
    ) -> None:
        self._provider = provider
        self._executor = executor
        self._max_turns = max_turns
        self._system = SYSTEM_TEMPLATE.format(today=today.isoformat())

    def ask(self, question: str) -> AgentAnswer:
        messages: list[Message] = [UserMessage(question)]
        input_tokens = output_tokens = tool_calls = 0

        for turn in range(1, self._max_turns + 1):
            response = self._provider.complete(
                system=self._system,
                messages=messages,
                tools=TOOL_SPECS,
                max_tokens=MAX_TOKENS,
            )
            input_tokens += response.input_tokens
            output_tokens += response.output_tokens
            logger.info("Turn %d: stop_reason=%s", turn, response.stop_reason)

            if response.stop_reason != "tool_use":
                text = response.text
                if response.stop_reason == "max_tokens":
                    text += "（回答過長，已被截斷）"
                return AgentAnswer(text, turn, tool_calls, input_tokens, output_tokens)

            messages.append(AssistantMessage(response.text, response.tool_calls))
            results: list[CallResult] = []
            for call in response.tool_calls:
                result = self._executor.execute(call.name, call.arguments)
                tool_calls += 1
                logger.info("Tool %s %s -> is_error=%s", call.name, call.arguments, result.is_error)
                results.append(CallResult(call.id, result.content, result.is_error))
            messages.append(ToolResultMessage(tuple(results)))

        logger.warning("Agent stopped after %d turns without a final answer", self._max_turns)
        return AgentAnswer(
            "抱歉，查詢步驟太多，沒有在限制內完成。請把問題問得更具體一點。",
            self._max_turns,
            tool_calls,
            input_tokens,
            output_tokens,
        )
