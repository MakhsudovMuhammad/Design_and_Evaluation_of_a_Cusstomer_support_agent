"""
Register the four agent variants with the tau2 registry and run experiments
via run_domain(). Results are saved to experiments/results/<agent>_<env>/results.json

Usage:
  python -m evaluation.run_experiment --agent baseline --env retail --num-trials 3 --num-tasks 50

Requires a tau2-bench checkout (https://github.com/sierra-research/tau2-bench).
Set TAU2_BENCH_PATH in .env to point at it if it isn't at ~/tau3-bench.
"""
import argparse
import os
import sys
import warnings
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

TAU2_BENCH_PATH = Path(os.environ.get("TAU3_BENCH_PATH", str(Path.home() / "tau3-bench")))
sys.path.insert(0, str(TAU2_BENCH_PATH / "src"))

from dotenv import load_dotenv
load_dotenv(PROJECT_ROOT / ".env")

from tau2 import run_domain, TextRunConfig, registry

AGENT_MODEL = "bedrock/us.anthropic.claude-sonnet-4-6"
USER_MODEL = "bedrock/us.anthropic.claude-haiku-4-5-20251001-v1:0"


def register_agents():
    """Register all four agent factories with the tau2 registry."""
    from agents.baseline_agent import BaselineAgent
    from agents.tool_agent import ToolAgent
    from agents.memory_agent import MemoryAgent
    from agents.handoff_agent import HandoffAgent

    def baseline_factory(tools, domain_policy, llm=None, llm_args=None, **kwargs):
        # tools=[] intentionally: baseline is prompt-only (no-tools control condition)
        return BaselineAgent(tools=[], domain_policy=domain_policy,
                             llm=AGENT_MODEL, llm_args=llm_args)

    def tool_factory(tools, domain_policy, llm=None, llm_args=None, **kwargs):
        return ToolAgent(tools=tools, domain_policy=domain_policy,
                         llm=AGENT_MODEL, llm_args=llm_args)

    def memory_factory(tools, domain_policy, llm=None, llm_args=None, **kwargs):
        return MemoryAgent(tools=tools, domain_policy=domain_policy,
                           llm=AGENT_MODEL, llm_args=llm_args)

    def handoff_factory(tools, domain_policy, llm=None, llm_args=None, **kwargs):
        return HandoffAgent(tools=tools, domain_policy=domain_policy,
                            llm=AGENT_MODEL, llm_args=llm_args)

    for factory, name in [
        (baseline_factory, "baseline_agent"),
        (tool_factory, "tool_agent"),
        (memory_factory, "memory_agent"),
        (handoff_factory, "handoff_agent"),
    ]:
        if name not in registry.get_agents():
            registry.register_agent_factory(factory, name)


AGENT_MAP = {
    "baseline": "baseline_agent",
    "tool": "tool_agent",
    "memory": "memory_agent",
    "handoff": "handoff_agent",
}


def run_experiment(agent_name: str, env_name: str, num_trials: int, num_tasks: int) -> str:
    register_agents()
    tau2_agent = AGENT_MAP[agent_name]
    save_name = f"{agent_name}_{env_name}"
    save_path = str(PROJECT_ROOT / "experiments" / "results" / save_name)

    config = TextRunConfig(
        domain=env_name,
        agent=tau2_agent,
        llm_agent=AGENT_MODEL,
        llm_user=USER_MODEL,
        num_trials=num_trials,
        num_tasks=num_tasks,
        save_to=save_path,
        max_concurrency=1,
        retry_delay=30.0,
        log_level="WARNING",
        auto_resume=True,
    )

    results = run_domain(config)
    sims = results.simulations
    rewards = [s.reward_info.reward for s in sims if s.reward_info]
    print(f"\nAgent={agent_name}  Domain={env_name}  Trials={num_trials}  Tasks={num_tasks}")
    print(f"Simulations completed: {len(sims)}")
    if rewards:
        print(f"Mean reward: {sum(rewards)/len(rewards):.3f}")
    print(f"Results saved to: {save_path}/results.json")
    return save_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--agent", required=True,
                        choices=["baseline", "tool", "memory", "handoff"])
    parser.add_argument("--env", required=True,
                        choices=["retail", "banking_knowledge"])
    parser.add_argument("--num-trials", type=int, default=3)
    parser.add_argument("--num-tasks", type=int, default=50)
    args = parser.parse_args()
    run_experiment(args.agent, args.env, args.num_trials, args.num_tasks)
