from unittest.mock import MagicMock, patch


def make_mock_tool(name="get_order"):
    tool = MagicMock()
    tool.name = name
    return tool


def make_user_message(content="Check order 12345"):
    from tau2.data_model.message import UserMessage
    return UserMessage(role="user", content=content)


def test_tool_agent_passes_tools_to_generate():
    """Tool agent must pass self.tools to generate() — core distinction from baseline."""
    from agents.tool_agent import ToolAgent

    tools = [make_mock_tool("get_order"), make_mock_tool("cancel_order")]
    agent = ToolAgent(
        tools=tools,
        domain_policy="Policy: verify identity first.",
        llm="test-model",
    )
    state = agent.get_init_state()

    with patch("agents.tool_agent.generate") as mock_gen:
        mock_resp = MagicMock()
        mock_resp.content = "Let me check that for you."
        mock_resp.tool_calls = None
        mock_gen.return_value = mock_resp
        agent.generate_next_message(make_user_message(), state)

    call_kwargs = mock_gen.call_args[1] if mock_gen.call_args else {}
    tools_passed = call_kwargs.get("tools")
    assert tools_passed is not None and len(tools_passed) == 2, \
        f"Tool agent should pass all 2 tools to generate, got: {tools_passed}"


def test_tool_agent_state_has_system_message():
    from agents.tool_agent import ToolAgent

    agent = ToolAgent(
        tools=[], domain_policy="UNIQUE_POLICY_TEXT_ABC.", llm="test-model"
    )
    state = agent.get_init_state()
    assert len(state.system_messages) == 1
    assert "UNIQUE_POLICY_TEXT_ABC." in state.system_messages[0].content


def test_tool_agent_vs_baseline_tool_counts():
    """Tool agent passes tools; baseline passes []. Same tool list in, different out."""
    from agents.baseline_agent import BaselineAgent
    from agents.tool_agent import ToolAgent

    tools = [make_mock_tool("get_order")]
    policy = "Policy."

    baseline = BaselineAgent(tools=tools, domain_policy=policy, llm="test-model")
    tool_agent = ToolAgent(tools=tools, domain_policy=policy, llm="test-model")

    b_state = baseline.get_init_state()
    t_state = tool_agent.get_init_state()

    with patch("agents.baseline_agent.generate") as mock_b:
        mock_b.return_value = MagicMock(content="ok", tool_calls=None)
        baseline.generate_next_message(make_user_message(), b_state)
        tools_in_baseline = mock_b.call_args[1].get("tools", [])

    with patch("agents.tool_agent.generate") as mock_t:
        mock_t.return_value = MagicMock(content="ok", tool_calls=None)
        tool_agent.generate_next_message(make_user_message(), t_state)
        tools_in_tool_agent = mock_t.call_args[1].get("tools", [])

    assert len(tools_in_baseline) == 0
    assert len(tools_in_tool_agent) == 1


def test_tool_agent_state_tracks_messages():
    """State accumulates user message + assistant response after generate_next_message."""
    from agents.tool_agent import ToolAgent

    agent = ToolAgent(tools=[], domain_policy="Policy.", llm="test-model")
    state = agent.get_init_state()
    assert len(state.messages) == 0

    with patch("agents.tool_agent.generate") as mock_gen:
        mock_resp = MagicMock(content="Here is your answer.", tool_calls=None)
        mock_gen.return_value = mock_resp
        agent.generate_next_message(make_user_message(), state)

    assert len(state.messages) == 2  # user message + assistant response
