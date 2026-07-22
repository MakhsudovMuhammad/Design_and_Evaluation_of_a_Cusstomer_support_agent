"""
Tool-calling agent: same structure as baseline but passes ALL domain tools to the LLM.
"""
from typing import Optional, List
from pydantic import BaseModel

from tau2 import HalfDuplexAgent
from tau2.agent.base_agent import ValidAgentInputMessage
from tau2.data_model.message import (
    AssistantMessage, MultiToolMessage,
    SystemMessage, APICompatibleMessage,
)
from tau2.environment.tool import Tool
from tau2.utils.llm_utils import generate

MAX_KB_SEARCHES = 6

TOOL_INSTRUCTION = """You are a customer service agent.
Use the available tools to look up information and take actions on behalf of the customer.
Always follow the policy. In each turn either send a message OR make one tool call — not both.
You may use KB_search at most 6 times per conversation. After 6 searches, stop searching and use what you have found, or offer to escalate."""

SYSTEM_PROMPT = """<instructions>
{instruction}
</instructions>
<policy>
{policy}
</policy>"""


class ToolAgentState(BaseModel):
    system_messages: list[SystemMessage]
    messages: list[APICompatibleMessage]
    kb_search_count: int = 0


class ToolAgent(HalfDuplexAgent[ToolAgentState]):
    def __init__(self, tools: List[Tool], domain_policy: str,
                 llm: str, llm_args: Optional[dict] = None):
        super().__init__(tools=tools, domain_policy=domain_policy)
        self.llm = llm
        self.llm_args = dict(llm_args) if llm_args else {}

    @property
    def system_prompt(self) -> str:
        return SYSTEM_PROMPT.format(
            instruction=TOOL_INSTRUCTION,
            policy=self.domain_policy,
        )

    def get_init_state(self, message_history=None) -> ToolAgentState:
        return ToolAgentState(
            system_messages=[SystemMessage(role="system", content=self.system_prompt)],
            messages=list(message_history) if message_history else [],
        )

    def generate_next_message(
        self, message: ValidAgentInputMessage, state: ToolAgentState
    ) -> tuple[AssistantMessage, ToolAgentState]:
        if isinstance(message, MultiToolMessage):
            state.messages.extend(message.tool_messages)
        else:
            state.messages.append(message)

        # Drop KB_search once the cap is reached to prevent retrieval loops
        available_tools = [
            t for t in self.tools
            if t.name != "KB_search" or state.kb_search_count < MAX_KB_SEARCHES
        ]

        response = generate(
            model=self.llm,
            tools=available_tools,  # Full tool suite — core distinction from baseline
            messages=state.system_messages + state.messages,
            call_name="tool_agent_response",
            **self.llm_args,
        )

        # Track KB_search usage
        tool_calls = getattr(response, "tool_calls", None) or []
        for tc in tool_calls:
            if getattr(tc, "name", None) == "KB_search":
                state.kb_search_count += 1

        state.messages.append(response)
        return response, state
