"""
Prompt-only baseline: tools are NOT passed to the LLM.
The agent sees the policy but has no API access. This is the control condition
the other three variants (tool-calling, memory, handoff) are measured against.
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

BASELINE_INSTRUCTION = """You are a customer service agent.
Answer ONLY from the policy provided below. Do NOT use any tools or APIs.
When you have resolved the customer's issue, end the conversation politely."""

SYSTEM_PROMPT = """<instructions>
{instruction}
</instructions>
<policy>
{policy}
</policy>"""


class BaselineState(BaseModel):
    system_messages: list[SystemMessage]
    messages: list[APICompatibleMessage]


class BaselineAgent(HalfDuplexAgent[BaselineState]):
    def __init__(self, tools: List[Tool], domain_policy: str,
                 llm: str, llm_args: Optional[dict] = None):
        super().__init__(tools=tools, domain_policy=domain_policy)
        self.llm = llm
        self.llm_args = dict(llm_args) if llm_args else {}

    @property
    def system_prompt(self) -> str:
        return SYSTEM_PROMPT.format(
            instruction=BASELINE_INSTRUCTION,
            policy=self.domain_policy,
        )

    def get_init_state(self, message_history=None) -> BaselineState:
        return BaselineState(
            system_messages=[SystemMessage(role="system", content=self.system_prompt)],
            messages=list(message_history) if message_history else [],
        )

    def generate_next_message(
        self, message: ValidAgentInputMessage, state: BaselineState
    ) -> tuple[AssistantMessage, BaselineState]:
        if isinstance(message, MultiToolMessage):
            state.messages.extend(message.tool_messages)
        else:
            state.messages.append(message)

        response = generate(
            model=self.llm,
            tools=[],  # No tools — this IS the baseline
            messages=state.system_messages + state.messages,
            call_name="baseline_response",
            **self.llm_args,
        )
        state.messages.append(response)
        return response, state
