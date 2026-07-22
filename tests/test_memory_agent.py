import tempfile


def test_store_add_and_query():
    from agents.memory.store import VectorStore
    with tempfile.TemporaryDirectory() as tmpdir:
        store = VectorStore(persist_directory=tmpdir, collection_name="test")
        store.add_documents([
            {"id": "1", "text": "Refund policy: items must be returned within 30 days."},
            {"id": "2", "text": "Shipping policy: standard delivery takes 5-7 days."},
        ])
        results = store.query("How do I return an item?", n_results=1)
        assert len(results) == 1
        assert "return" in results[0].lower() or "refund" in results[0].lower()


def test_retriever_returns_relevant_context():
    from agents.memory.retriever import PolicyRetriever
    with tempfile.TemporaryDirectory() as tmpdir:
        r = PolicyRetriever(persist_directory=tmpdir)
        r.index_wiki(
            "## Returns\nItems can be returned within 30 days.\n"
            "## Shipping\nStandard shipping takes 5-7 days.\n"
            "## Cancellations\nOrders can be cancelled within 1 hour."
        )
        context = r.retrieve("I want to return a product", n_results=2)
        assert "30 days" in context or "return" in context.lower()


def test_retriever_empty_query():
    from agents.memory.retriever import PolicyRetriever
    with tempfile.TemporaryDirectory() as tmpdir:
        r = PolicyRetriever(persist_directory=tmpdir)
        r.index_wiki("Some policy text here.")
        context = r.retrieve("", n_results=1)
        assert context == ""


def test_retriever_not_indexed_returns_empty():
    from agents.memory.retriever import PolicyRetriever
    with tempfile.TemporaryDirectory() as tmpdir:
        r = PolicyRetriever(persist_directory=tmpdir)
        assert r.retrieve("any query") == ""


def test_memory_agent_injects_context_into_system_prompt():
    """System prompt must include retrieved policy chunks for the user's query."""
    from agents.memory_agent import MemoryAgent
    from unittest.mock import MagicMock, patch
    from tau2.data_model.message import UserMessage

    wiki = "## Returns\nRefund within 30 days.\n## Cancellations\nCancel within 1 hour."
    agent = MemoryAgent(tools=[], domain_policy=wiki, llm="test-model")

    state = agent.get_init_state()
    user_msg = UserMessage(role="user", content="I want to return my order")

    with patch("agents.memory_agent.generate") as mock_gen:
        mock_gen.return_value = MagicMock(content="You can return it.", tool_calls=None)
        _, new_state = agent.generate_next_message(user_msg, state)

    system_content = new_state.system_messages[0].content
    assert "return" in system_content.lower() or "refund" in system_content.lower(), \
        "Memory agent should inject relevant policy into system prompt"
