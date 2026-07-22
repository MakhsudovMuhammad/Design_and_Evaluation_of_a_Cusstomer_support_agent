# Domain Comparison: retail vs banking_knowledge

## Retail Domain

The retail domain simulates a customer service agent for an online store. The
agent operates against a live transactional database (users, products, orders)
and must perform concrete state-changing actions.

**Tool types available (16 tools):**
- Identity resolution: `find_user_id_by_email`, `find_user_id_by_name_zip`
- Read tools: `get_user_details`, `get_order_details`, `get_product_details`,
  `get_item_details`, `list_all_product_types`
- Write/action tools: `cancel_pending_order`, `exchange_delivered_order_items`,
  `return_delivered_order_items`, `modify_pending_order_items`,
  `modify_pending_order_address`, `modify_pending_order_payment`,
  `modify_user_address`
- Utility: `calculate`, `transfer_to_human_agents`

**Task types:** Order cancellation, item exchange/return, order modification
(address, payment, items), profile address update, product/order information
lookup. All tasks involve a structured database with 50 product types.

**Policy focus:** Authentication-first workflow (user must be verified via email
or name+zip before any action). Explicit user confirmation required before any
write operation. Single-user-per-conversation rule. Strict no-hallucination
policy.

**Task count:** 114 tasks in `tasks.json`. Additional voice variant available
(`tasks_voice.json`).

**Data files:** `db.json` (live database), `policy.md`, `tasks.json`,
`tasks_voice.json`, `split_tasks.json`.

---

## Banking Knowledge Domain

The banking_knowledge domain simulates a customer service agent for "Rho-Bank".
Unlike retail, the agent's primary capability is **retrieval from a large
knowledge base** (698 JSON documents) rather than direct database writes.
Many actions are "discoverable" — the agent must first find and unlock tools
via the knowledge base before using them.

**Tool types available (40+ tools):**
- Customer lookup: `get_user_information_by_id`, `get_user_information_by_name`,
  `get_user_information_by_email`
- Account operations: `get_credit_card_accounts_by_user`,
  `get_credit_card_transactions_by_user`, `get_referrals_by_user`,
  `pay_credit_card_from_checking_9182`, `close_credit_card_account_7834`
- Dispute handling: `file_credit_card_transaction_dispute_4829`,
  `file_debit_card_transaction_dispute_6281`, `get_debit_dispute_status_7483`,
  `get_user_dispute_history_7291`
- Credit operations: `submit_credit_limit_increase_request_7392`,
  `approve_credit_limit_increase_5847`, `apply_statement_credit_8472`
- Discoverable tools system: `list_discoverable_agent_tools`,
  `unlock_discoverable_agent_tool`, `call_discoverable_agent_tool`
- Verification: `log_verification`, `change_user_email`
- Utility: `get_current_time`, `transfer_to_human_agents`

**Knowledge base:** 698 JSON documents covering topics including bank accounts
(general), credit cards, debit cards, disputes, and policies.

**Retrieval variants:** Multiple retrieval configs supported — `bm25`,
`bm25_grep`, `bm25_reranker`, `golden_retrieval`, `openai_embeddings`,
`qwen_embeddings`, `no_knowledge`, `full_kb`, `terminal_use`, and more.

**Task count:** 97 tasks in `tasks.json`.

**Policy focus:** Knowledge-grounded answers only (no hallucination), polite
transfer-to-human workflow with escalation threshold, tool discovery before
action execution, time-aware operations via `get_current_time`.

---

## Key Differences

| Dimension | retail | banking_knowledge |
|---|---|---|
| Primary challenge | Tool-action execution against a DB | Retrieval from knowledge base + action |
| Tool count | 16 | 40+ (many discoverable) |
| Database | Structured relational DB (users/orders/products) | Document store (698 JSON docs) |
| Task type | CRUD operations on orders/profiles | KB lookup + conditional banking actions |
| Authentication | Mandatory identity verification upfront | Lookup by ID / name / email |
| Retrieval | None | Central; 10+ retrieval strategies available |
| Evaluation axis | Correct state change + policy compliance | Correct KB-grounded answer + action |
| Voice variant | Yes | Yes |
| Task count | 114 | 97 |

The **retail** domain is well-suited for evaluating tool-calling accuracy and
policy-following in a transactional setting. The **banking_knowledge** domain
adds a RAG-like retrieval layer, making it suitable for evaluating how agents
integrate retrieved policy documents with action execution — a distinct and
harder capability.

---

## Available Domains (complete list)

All domains registered in tau2-bench (tau2 v1.0.0):

| Domain name | Description |
|---|---|
| `mock` | Minimal domain for unit/integration testing |
| `airline` | Airline customer service (flight changes, refunds) |
| `retail` | Online retail customer service (orders, returns, exchanges) |
| `telecom` | Telecommunications customer service |
| `telecom-workflow` | Telecom with structured workflow guidance |
| `banking_knowledge` | Banking customer service with knowledge-base retrieval |

This project evaluates agents on `retail` and `banking_knowledge`.

**Note on package naming:** The upstream repository is `sierra-research/tau2-bench`
on GitHub, the Python package is `tau2`, and the installed CLI command is `tau2`.
Python 3.14 is incompatible with it (`<3.14` constraint) — use a Python 3.12
virtual environment. The correct run command is:
`tau2 run --domain retail --agent llm_agent --agent-llm <model> ...`
