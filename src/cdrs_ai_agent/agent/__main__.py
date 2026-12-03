"""執行方式：uv run python -m cdrs_ai_agent.agent "哪些日報待簽超過 5 天？" """

import logging
import os
import sys
from datetime import date

from anthropic import Anthropic
from dotenv import load_dotenv
from google import genai

from cdrs_ai_agent.agent.anthropic_provider import AnthropicProvider
from cdrs_ai_agent.agent.gemini_provider import GeminiProvider
from cdrs_ai_agent.agent.llm import LLMProvider
from cdrs_ai_agent.agent.loop import ReportAgent
from cdrs_ai_agent.agent.tools import ToolExecutor
from cdrs_ai_agent.client.api import CdrsClient
from cdrs_ai_agent.client.config import CdrsSettings


def build_provider(name: str) -> LLMProvider:
    """組裝點：依 LLM_PROVIDER 決定用哪個實作。要新增 provider 只改這裡。"""
    if name == "anthropic":
        return AnthropicProvider(Anthropic())
    if name == "gemini":
        return GeminiProvider(genai.Client(), model=os.environ["GEMINI_MODEL"])
    raise SystemExit(f"未知的 LLM_PROVIDER：{name}（可用：anthropic、gemini）")


def main() -> int:
    if len(sys.argv) < 2:
        print('用法：uv run python -m cdrs_ai_agent.agent "你的問題"', file=sys.stderr)
        return 2
    question = " ".join(sys.argv[1:])

    load_dotenv()
    logging.basicConfig(
        level=logging.WARNING,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    logging.getLogger("cdrs_ai_agent").setLevel(logging.INFO)

    provider_name = os.environ.get("LLM_PROVIDER", "anthropic")
    today = date.today()
    provider = build_provider(provider_name)
    with CdrsClient(CdrsSettings.from_env()) as cdrs:
        agent = ReportAgent(provider, ToolExecutor(cdrs, today), today)
        answer = agent.ask(question)

    print(answer.text)
    print(
        f"\n（{provider_name}：呼叫 {answer.turns} 次、執行工具 {answer.tool_calls} 次；"
        f"input {answer.input_tokens}／output {answer.output_tokens} tokens）"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
