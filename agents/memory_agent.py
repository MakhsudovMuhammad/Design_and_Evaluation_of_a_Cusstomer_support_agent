"""
Memory-augmented agent: injects RAG-retrieved policy chunks into the system
prompt on each user turn.
"""
import tempfile
from typing import Optional, List
from pydantic import BaseModel

from tau2 import HalfDuplexAgent
from tau2.agent.base_agent import ValidAgentInputMessage
from tau2.data_model.message import (
    AssistantMessage, MultiToolMessage, SystemMessage,
    APICompatibleMessage, UserMessage,
)
from tau2.environment.tool import Tool
from tau2.utils.llm_utils import generate
from agents.memory.retriever import PolicyRetriever

MAX_KB_SEARCHES = 6

MEMORY_INSTRUCTION = """You are a customer service agent.
Relevant policy sections are highlighted above for quick reference.
Use the available tools and always follow the policy.
In each turn either send a message OR make one tool call — not both.
You may use KB_search at most 6 times per conversation. After 6 searches, stop searching and use what you have found, or offer to escalate."""

SYSTEM_PROMPT = """<instructions>
{instruction}
</instructions>
<relevant_policy_context>
{context}
</relevant_policy_context>
<full_policy>
{policy}
</full_policy>"""


class MemoryAgentState(BaseModel):
    system_messages: list[SystemMessage]
    messages: list[APICompatibleMessage]
    kb_search_count: int = 0


class MemoryAgent(HalfDuplexAgent[MemoryAgentState]):
    def __init__(self, tools: List[Tool], domain_policy: str,
                 llm: str, llm_args: Optional[dict] = None):
        super().__init__(tools=tools, domain_policy=domain_policy)
        self.llm = llm
        self.llm_args = dict(llm_args) if llm_args else {}
        self.retriever = PolicyRetriever(persist_directory=tempfile.mkdtemp())
        self.retriever.index_wiki(domain_policy)

    def _make_system_message(self, query: str) -> SystemMessage:
        context = self.retriever.retrieve(query, n_results=3)
        return SystemMessage(
            role="system",
            content=SYSTEM_PROMPT.format(
                instruction=MEMORY_INSTRUCTION,
                context=context or "(No specific section matched — see full policy)",
                policy=self.domain_policy,
            ),
        )

    def get_init_state(self, message_history=None) -> MemoryAgentState:
        return MemoryAgentState(
            system_messages=[self._make_system_message("")],
            messages=list(message_history) if message_history else [],
        )

    def generate_next_message(
        self, message: ValidAgentInputMessage, state: MemoryAgentState
    ) -> tuple[AssistantMessage, MemoryAgentState]:
        if isinstance(message, MultiToolMessage):
            state.messages.extend(message.tool_messages)
        elif isinstance(message, UserMessage):
            state.messages.append(message)
            state.system_messages = [self._make_system_message(message.content or "")]
        else:
            state.messages.append(message)

        available_tools = [
            t for t in self.tools
            if t.name != "KB_search" or state.kb_search_count < MAX_KB_SEARCHES
        ]

        response = generate(
            model=self.llm,
            tools=available_tools,
            messages=state.system_messages + state.messages,
            call_name="memory_agent_response",
            **self.llm_args,
        )

        tool_calls = getattr(response, "tool_calls", None) or []
        for tc in tool_calls:
            if getattr(tc, "name", None) == "KB_search":
                state.kb_search_count += 1

        state.messages.append(response)
        return response, state
