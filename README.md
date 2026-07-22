# LLM Customer Support Agents

Four LLM agent architectures — **baseline**, **tool-calling**, **memory (RAG)**,
and **human-handoff** — implemented and evaluated head-to-head on two
customer-support benchmarks from [tau2-bench](https://github.com/sierra-research/tau2-bench):
a transactional **retail** domain and a knowledge-retrieval-heavy **banking**
domain.

Each variant isolates one capability so its effect can be measured in
isolation: does giving the agent tools help? Does retrieval-augmented policy
lookup help? Does letting the agent escalate to a human when it's unsure help?

## Agents

| Agent | File | Capability under test |
|---|---|---|
| Baseline | [`agents/baseline_agent.py`](agents/baseline_agent.py) | Prompt-only, no tools — the control condition |
| Tool | [`agents/tool_agent.py`](agents/tool_agent.py) | Full tool access (DB reads/writes, KB search) |
| Memory | [`agents/memory_agent.py`](agents/memory_agent.py) | Tools + RAG-retrieved policy context injected per turn ([`agents/memory/`](agents/memory/)) |
| Handoff | [`agents/handoff_agent.py`](agents/handoff_agent.py) | Tools + RAG + confidence-gated escalation to a human ([`agents/handoff/`](agents/handoff/)) |

All four share the same `HalfDuplexAgent` interface from tau2-bench and the
same underlying LLM, so differences in outcome are attributable to
architecture, not model choice.

## Results

Evaluated over 20 tasks x 3 trials per agent per domain (fewer trials on
banking_knowledge for the tool/memory/handoff agents). Full figure set in
[`experiments/figures/`](experiments/figures/); metrics table in
[`experiments/figures/metrics_table.csv`](experiments/figures/metrics_table.csv).

![pass^k comparison](experiments/figures/pass_k_comparison.png)

Tool calling is the single largest driver of task success in the retail
domain (mean reward 0.10 -> 0.83), where the policy fits entirely in context
and the binding constraint is API access. In banking, where the policy is a
698-document knowledge base, no agent variant exceeds 0.30 mean reward — the
binding constraint there is multi-step policy reasoning, not tool access.

![compliance comparison](experiments/figures/compliance_comparison.png)

![cost vs performance](experiments/figures/cost_vs_performance.png)

The handoff agent escalates far more often in banking than in retail,
consistent with the higher task difficulty in that domain:

![escalation rate](experiments/figures/escalation_rate.png)

Additional figures: [per-task reward heatmap](experiments/figures/task_heatmap.png),
[latency](experiments/figures/duration_distribution.png),
[conversation length](experiments/figures/turns_distribution.png), and
[LLM cost](experiments/figures/cost_distribution.png) distributions per agent.

## Project structure

```
agents/           Agent implementations (baseline, tool, memory, handoff)
  memory/         RAG retriever + ChromaDB-backed vector store
  handoff/        Confidence scoring + escalation logic
evaluation/       Experiment runner, metrics (pass^k, compliance rate), figure generation
tests/            Unit tests for agents and metrics
experiments/      Generated figures and metrics table
docs/             Domain reference (retail vs. banking_knowledge)
```

## Setup

This project runs agents against [tau2-bench](https://github.com/sierra-research/tau2-bench),
which must be cloned and set up separately (Python 3.12 — tau2 does not
support 3.14+):

```bash
git clone https://github.com/sierra-research/tau2-bench ~/tau3-bench
cd ~/tau3-bench && python3.12 -m venv .venv && .venv/bin/pip install -e .

git clone <this-repo>
cd llm-customer-support-agents
~/tau3-bench/.venv/bin/pip install -r requirements.txt

cp .env.example .env   # fill in ANTHROPIC_API_KEY and TAU3_BENCH_PATH
```

## Usage

Run an experiment (results saved to `experiments/results/<agent>_<env>/`):

```bash
~/tau3-bench/.venv/bin/python -m evaluation.run_experiment \
  --agent handoff --env banking_knowledge --num-trials 3 --num-tasks 50
```

Compute metrics and regenerate all figures:

```bash
~/tau3-bench/.venv/bin/python -m evaluation.generate_figures
```

Run the test suite:

```bash
~/tau3-bench/.venv/bin/python -m pytest tests/
```

## Metrics

- **pass^k** — fraction of tasks solved in all of the first *k* trials
  (`evaluation/metrics.py`), following the tau-bench definition.
- **Compliance rate** — fraction of simulations with reward >= 1.0 (fully
  policy-compliant task completion).
- **Escalation rate** — fraction of handoff-agent simulations that invoked
  `transfer_to_human_agents`.

## License

MIT — see [LICENSE](LICENSE).
