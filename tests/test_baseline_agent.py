import pytest
from unittest.mock import MagicMock, patch


def make_mock_tool(name="get_order"):
    tool = MagicMock()
    tool.name = name
    return tool


def make_user_message(content="How do I return my order?"):
    from tau2.data_model.message import UserMessage
    return UserMessage(role="user", content=content)


def test_baseline_agent_passes_empty_tools_to_generate():
    """Baseline must call generate() with tools=[] regardless of what tools it receives."""
    from agents.baseline_agent import BaselineAgent

    agent = BaselineAgent(
        tools=[make_mock_tool(), make_mock_tool()],
        domain_policy="Policy: refund within 30 days.",
        llm="test-model",
    )
    state = agent.get_init_state()

    with patch("agents.baseline_agent.generate") as mock_gen:
        mock_response = MagicMock()
        mock_response.content = "I can help you with your return."
        mock_response.tool_calls = None
        mock_gen.return_value = mock_response
        agent.generate_next_message(make_user_message(), state)

    call_kwargs = mock_gen.call_args[1] if mock_gen.call_args else {}
    tools_passed = call_kwargs.get("tools")
    assert tools_passed == [], \
        f"Baseline should pass tools=[] to generate, got: {tools_passed}"


def test_baseline_agent_state_tracks_messages():
    """After generate_next_message, state.messages should contain the user msg + response."""
    from agents.baseline_agent import BaselineAgent

    agent = BaselineAgent(
        tools=[], domain_policy="Policy: refund within 30 days.", llm="test-model"
    )
    state = agent.get_init_state()
    assert len(state.messages) == 0

    with patch("agents.baseline_agent.generate") as mock_gen:
        mock_response = MagicMock()
        mock_response.content = "Sure I can help."
        mock_gen.return_value = mock_response
        _, state = agent.generate_next_message(make_user_message(), state)

    assert len(state.messages) == 2


def test_baseline_agent_system_prompt_contains_policy():
    from agents.baseline_agent import BaselineAgent

    policy = "UNIQUE_POLICY_MARKER_XYZ: full refund within 30 days."
    agent = BaselineAgent(tools=[], domain_policy=policy, llm="test-model")
    state = agent.get_init_state()

    assert len(state.system_messages) == 1
    assert "UNIQUE_POLICY_MARKER_XYZ" in state.system_messages[0].content
