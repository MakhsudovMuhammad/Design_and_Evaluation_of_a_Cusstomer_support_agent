"""Escalation decision logic and mock human-operator response."""
import os
import sys
from pathlib import Path

# tau2-bench is a separate checkout, not an installed package.
# Set TAU3_BENCH_PATH if it isn't at ~/tau3-bench.
_TAU2_BENCH_PATH = Path(os.environ.get("TAU3_BENCH_PATH", str(Path.home() / "tau3-bench")))
sys.path.insert(0, str(_TAU2_BENCH_PATH / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tau2.utils.llm_utils import generate
from tau2.data_model.message import UserMessage, SystemMessage

HUMAN_MODEL = "anthropic/claude-haiku-4-5-20251001"


class EscalationDecider:
    def __init__(
        self,
        confidence_threshold: float = 0.35,
        max_turns_before_escalation: int = 10,
    ):
        self.confidence_threshold = confidence_threshold
        self.max_turns_before_escalation = max_turns_before_escalation

    def should_escalate(self, confidence: float, turn: int) -> bool:
        if turn > self.max_turns_before_escalation:
            return True
        return confidence < self.confidence_threshold


def mock_human_response(situation_summary: str) -> str:
    """Simulates a human support supervisor resolving an escalated case."""
    system = SystemMessage(
        role="system",
        content=(
            "You are an experienced human customer support supervisor. "
            "A bot escalated this case. Give a brief, decisive resolution in 1-2 sentences."
        ),
    )
    user = UserMessage(role="user", content=situation_summary)
    response = generate(
        model=HUMAN_MODEL,
        tools=[],
        messages=[system, user],
        call_name="human_supervisor_response",
    )
    return response.content or ""
