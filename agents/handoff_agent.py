"""
Full agent: tool-calling + RAG + human handoff when confidence is low.
The most capable of the four variants.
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
from agents.handoff.confidence import ConfidenceScorer
from agents.handoff.escalation import EscalationDecider, mock_human_response

MAX_KB_SEARCHES = 6

HANDOFF_INSTRUCTION = """You are a customer service agent.
Relevant policy sections are highlighted above.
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

ESCALATION_PREFIX = "[ESCALATED TO HUMAN] A human support specialist responded: "


class HandoffAgentState(BaseModel):
    system_messages: list[SystemMessage]
    messages: list[APICompatibleMessage]
    turn: int = 0
    escalated: bool = False
    last_user_content: str = ""
    kb_search_count: int = 0


class HandoffAgent(HalfDuplexAgent[HandoffAgentState]):
    def __init__(
        self,
        tools: List[Tool],
        domain_policy: str,
        llm: str,
        llm_args: Optional[dict] = None,
        confidence_threshold: float = 0.35,
        max_turns_before_escalation: int = 10,
    ):
        super().__init__(tools=tools, domain_policy=domain_policy)
        self.llm = llm
        self.llm_args = dict(llm_args) if llm_args else {}
        self.retriever = PolicyRetriever(persist_directory=tempfile.mkdtemp())
        self.retriever.index_wiki(domain_policy)
        self.scorer = ConfidenceScorer()
        self.decider = EscalationDecider(
            confidence_threshold=confidence_threshold,
            max_turns_before_escalation=max_turns_before_escalation,
        )

    def _make_system_message(self, query: str) -> SystemMessage:
        context = self.retriever.retrieve(query, n_results=3)
        return SystemMessage(
            role="system",
            content=SYSTEM_PROMPT.format(
                instruction=HANDOFF_INSTRUCTION,
                context=context or "(No specific section matched)",
                policy=self.domain_policy,
            ),
        )

    def get_init_state(self, message_history=None) -> HandoffAgentState:
        return HandoffAgentState(
            system_messages=[self._make_system_message("")],
            messages=list(message_history) if message_history else [],
            turn=0,
            escalated=False,
            last_user_content="",
        )

    def generate_next_message(
        self, message: ValidAgentInputMessage, state: HandoffAgentState
    ) -> tuple[AssistantMessage, HandoffAgentState]:
        if isinstance(message, MultiToolMessage):
            state.messages.extend(message.tool_messages)
        elif isinstance(message, UserMessage):
            state.messages.append(message)
            state.last_user_content = message.content or ""
            state.system_messages = [self._make_system_message(state.last_user_content)]
            state.turn += 1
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
            call_name="handoff_agent_response",
            **self.llm_args,
        )

        tool_calls = getattr(response, "tool_calls", None) or []
        for tc in tool_calls:
            if getattr(tc, "name", None) == "KB_search":
                state.kb_search_count += 1

        # Only apply handoff logic to text responses (not tool calls)
        is_text_reply = (
            not state.escalated
            and isinstance(response.content, str)
            and not getattr(response, "tool_calls", None)
        )
        if is_text_reply:
            confidence = self.scorer.score(response.content, state.turn)
            if self.decider.should_escalate(confidence, state.turn):
                summary = (
                    f"Customer query: {state.last_user_content}\n"
                    f"Bot draft: {response.content}\n"
                    f"Turn: {state.turn}"
                )
                human_reply = mock_human_response(summary)
                response = AssistantMessage(
                    role="assistant",
                    content=ESCALATION_PREFIX + human_reply,
                )
                state.escalated = True

        state.messages.append(response)
        return response, state
