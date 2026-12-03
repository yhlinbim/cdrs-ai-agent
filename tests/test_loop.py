"""agent/loop.py 的單元測試：用假的 LLM 和假的資料來源，不花 token、不連 Azure。"""

from datetime import date
from typing import Any

from cdrs_ai_agent.agent.llm import (
    AssistantMessage,
    LLMResponse,
    ToolCall,
    ToolResultMessage,
    UserMessage,
)
from cdrs_ai_agent.agent.loop import ReportAgent
from cdrs_ai_agent.agent.tools import ToolExecutor
from cdrs_ai_agent.client.errors import CdrsAuthError
from tests.helpers import FakeSource, make_report

TODAY = date(2026, 11, 26)


def reply(
    stop_reason: str, text: str = "", tool_calls: list[ToolCall] | None = None
) -> LLMResponse:
    return LLMResponse(
        text=text,
        tool_calls=tuple(tool_calls or []),
        stop_reason=stop_reason,  # type: ignore[arg-type]
        input_tokens=100,
        output_tokens=10,
    )


class FakeProvider:
    """照劇本依序回應的假 LLM，並記下每次收到的參數。"""

    def __init__(self, replies: list[LLMResponse]) -> None:
        self._replies = list(replies)
        self.calls: list[dict[str, Any]] = []

    def complete(
        self,
        *,
        system: str,
        messages: list[Any],
        tools: Any,
        max_tokens: int,
    ) -> LLMResponse:
        # messages 之後還會被 append，所以存一份「當下」的副本
        self.calls.append(
            {"system": system, "messages": list(messages), "tools": tools, "max_tokens": max_tokens}
        )
        return self._replies.pop(0)


def make_agent(
    replies: list[LLMResponse],
    source: FakeSource | None = None,
    max_turns: int = 5,
) -> tuple[ReportAgent, FakeProvider, FakeSource]:
    provider = FakeProvider(replies)
    source = source or FakeSource()
    agent = ReportAgent(provider, ToolExecutor(source, TODAY), TODAY, max_turns=max_turns)
    return agent, provider, source


def test_answers_directly_without_calling_tools() -> None:
    agent, _, source = make_agent([reply("end_turn", text="施工日報是…")])

    answer = agent.ask("什麼是施工日報？")

    assert answer.text == "施工日報是…"
    assert (answer.turns, answer.tool_calls) == (1, 0)
    assert source.calls == []


def test_runs_tool_then_answers_with_its_result() -> None:
    source = FakeSource([make_report(reportDate="2026-11-17", workDescription="2F 柱模組立")])
    agent, provider, _ = make_agent(
        [
            reply(
                "tool_use",
                tool_calls=[ToolCall("toolu_1", "get_pending_reports", {"older_than_days": 5})],
            ),
            reply("end_turn", text="PROJ-001 有 1 筆待簽超過 5 天"),
        ],
        source,
    )

    answer = agent.ask("哪些日報待簽超過 5 天？")

    assert answer.text == "PROJ-001 有 1 筆待簽超過 5 天"
    assert (answer.turns, answer.tool_calls, answer.input_tokens) == (2, 1, 200)
    assert source.calls == ["pending"]

    second_call = provider.calls[1]["messages"]
    assert [type(m) for m in second_call] == [UserMessage, AssistantMessage, ToolResultMessage]
    result = second_call[2].results[0]
    assert result.call_id == "toolu_1"
    assert result.is_error is False
    assert "2F 柱模組立" in result.content


def test_multiple_tool_uses_in_one_response_are_returned_together() -> None:
    agent, provider, source = make_agent(
        [
            reply(
                "tool_use",
                text="我來查兩個工地",
                tool_calls=[
                    ToolCall("toolu_a", "get_project_reports", {"project_id": "PROJ-001"}),
                    ToolCall("toolu_b", "get_project_reports", {"project_id": "PROJ-002"}),
                ],
            ),
            reply("end_turn", text="比較完成"),
        ]
    )

    answer = agent.ask("比較 PROJ-001 和 PROJ-002")

    last_message = provider.calls[1]["messages"][-1]
    assert isinstance(last_message, ToolResultMessage)
    assert tuple(r.call_id for r in last_message.results) == ("toolu_a", "toolu_b")
    assert source.calls == ["project:PROJ-001", "project:PROJ-002"]
    assert answer.tool_calls == 2


def test_tool_error_is_marked_and_agent_keeps_going() -> None:
    agent, provider, _ = make_agent(
        [
            reply(
                "tool_use",
                tool_calls=[ToolCall("toolu_1", "get_pending_reports", {})],
            ),
            reply("end_turn", text="目前的帳號沒有權限查詢"),
        ],
        FakeSource(error=CdrsAuthError("403")),
    )

    answer = agent.ask("有哪些待簽？")

    last_message = provider.calls[1]["messages"][-1]
    assert isinstance(last_message, ToolResultMessage)
    assert last_message.results[0].is_error is True
    assert answer.text == "目前的帳號沒有權限查詢"


def test_stops_after_max_turns() -> None:
    endless = [
        reply("tool_use", tool_calls=[ToolCall(f"toolu_{i}", "get_pending_reports", {})])
        for i in range(3)
    ]
    agent, provider, _ = make_agent(endless, max_turns=3)

    answer = agent.ask("一直查")

    assert len(provider.calls) == 3
    assert answer.turns == 3
    assert "太多" in answer.text


def test_max_tokens_answer_is_marked_as_truncated() -> None:
    agent, _, _ = make_agent([reply("max_tokens", text="PROJ-001 有")])

    answer = agent.ask("列出所有日報")

    assert answer.text.endswith("（回答過長，已被截斷）")


def test_sends_today_in_system_prompt_and_both_tools() -> None:
    agent, provider, _ = make_agent([reply("end_turn", text="ok")])

    agent.ask("嗨")

    first_call = provider.calls[0]
    assert "2026-11-26" in first_call["system"]
    assert [t.name for t in first_call["tools"]] == [
        "get_pending_reports",
        "get_project_reports",
    ]
