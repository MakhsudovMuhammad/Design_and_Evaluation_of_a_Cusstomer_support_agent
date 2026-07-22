
def test_low_confidence_triggers_escalation():
    from agents.handoff.confidence import ConfidenceScorer
    scorer = ConfidenceScorer()
    score = scorer.score(
        "I'm not sure about this policy, it might be applicable...",
        conversation_turn=1,
    )
    assert score < 0.5, f"Expected low confidence, got {score}"


def test_high_confidence_no_escalation():
    from agents.handoff.confidence import ConfidenceScorer
    scorer = ConfidenceScorer()
    score = scorer.score(
        "I have cancelled your order as requested. Is there anything else?",
        conversation_turn=2,
    )
    assert score >= 0.5, f"Expected high confidence, got {score}"


def test_escalation_decision_low_confidence():
    from agents.handoff.escalation import EscalationDecider
    d = EscalationDecider(confidence_threshold=0.4)
    assert d.should_escalate(confidence=0.2, turn=3) is True


def test_escalation_decision_high_confidence():
    from agents.handoff.escalation import EscalationDecider
    d = EscalationDecider(confidence_threshold=0.4)
    assert d.should_escalate(confidence=0.9, turn=1) is False


def test_escalation_on_max_turns():
    from agents.handoff.escalation import EscalationDecider
    d = EscalationDecider(confidence_threshold=0.4, max_turns_before_escalation=5)
    assert d.should_escalate(confidence=0.8, turn=6) is True


def test_mock_human_response_format():
    from agents.handoff.escalation import mock_human_response
    from unittest.mock import patch, MagicMock
    with patch("agents.handoff.escalation.generate") as mock_gen:
        mock_resp = MagicMock()
        mock_resp.content = "Please process the refund."
        mock_gen.return_value = mock_resp
        response = mock_human_response("Customer wants refund for damaged item")
    assert isinstance(response, str) and len(response) > 0


def test_handoff_agent_escalates_when_threshold_is_max():
    """Setting confidence_threshold=1.0 forces escalation on every text response."""
    from agents.handoff_agent import HandoffAgent
    from unittest.mock import MagicMock, patch
    from tau2.data_model.message import UserMessage

    agent = HandoffAgent(
        tools=[],
        domain_policy="Policy: full refund within 30 days.",
        llm="test-model",
        confidence_threshold=1.0,  # Always escalate
    )
    state = agent.get_init_state()
    user_msg = UserMessage(role="user", content="I have a tricky edge case")

    with patch("agents.handoff_agent.generate") as mock_gen, \
         patch("agents.handoff_agent.mock_human_response") as mock_human:
        mock_gen.return_value = MagicMock(
            content="I'm not sure how to handle this.",
            tool_calls=None,
            role="assistant",
        )
        mock_human.return_value = "Please process a full refund."
        response, new_state = agent.generate_next_message(user_msg, state)

    mock_human.assert_called_once()
    assert new_state.escalated is True
    assert "ESCALATED" in response.content or "human" in response.content.lower()
