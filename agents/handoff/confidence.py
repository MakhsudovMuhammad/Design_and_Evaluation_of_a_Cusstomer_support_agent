"""Heuristic confidence scorer based on uncertainty phrases in agent reply."""
import re
from typing import List

UNCERTAINTY_PHRASES: List[str] = [
    "i'm not sure", "i am not sure", "i'm unsure", "i don't know",
    "i do not know", "it's unclear", "might be", "may be",
    "possibly", "perhaps", "i think", "i believe", "not certain",
    "unclear to me", "i cannot confirm", "i can't confirm",
    "you may want to check", "i'm unable to determine",
]

CONFIDENT_PHRASES: List[str] = [
    "i have", "i've", "i will", "completed", "confirmed", "cancelled",
    "updated", "processed", "your order", "as per policy",
]


class ConfidenceScorer:
    def score(self, agent_reply: str, conversation_turn: int) -> float:
        """Returns score in [0, 1]. Lower = less confident = more likely to escalate.

        conversation_turn is accepted for interface consistency but does not affect the score.
        """
        reply_lower = agent_reply.lower()
        uncertainty_hits = sum(1 for p in UNCERTAINTY_PHRASES if p in reply_lower)
        confident_hits = sum(1 for p in CONFIDENT_PHRASES if p in reply_lower)
        # 'possibly', 'perhaps', 'might' also appear in UNCERTAINTY_PHRASES — intentional double-penalty
        hedge_count = len(re.findall(r"\b(maybe|perhaps|possibly|might|may)\b", reply_lower))

        score = 0.7 - (uncertainty_hits * 0.15) + (confident_hits * 0.05) - (hedge_count * 0.05)
        return max(0.0, min(1.0, score))
