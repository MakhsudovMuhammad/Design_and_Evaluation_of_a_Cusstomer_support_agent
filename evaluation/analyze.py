"""
Load all experiment results, compute full metric tables, and save figures.
Run: python -m evaluation.analyze

Requires a tau2-bench checkout (https://github.com/sierra-research/tau2-bench).
Set TAU3_BENCH_PATH in .env to point at it if it isn't at ~/tau3-bench.
"""
import os
import sys
from pathlib import Path
from collections import defaultdict

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT))
_TAU2_BENCH_PATH = Path(os.environ.get("TAU3_BENCH_PATH", str(Path.home() / "tau3-bench")))
sys.path.insert(0, str(_TAU2_BENCH_PATH / "src"))

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from tau2.data_model.simulation import Results
from evaluation.metrics import pass_k, compliance_rate

AGENTS = ["baseline", "tool", "memory", "handoff"]
ENVS = ["retail", "banking_knowledge"]
RESULTS_DIR = _ROOT / "experiments" / "results"
FIGURES_DIR = _ROOT / "experiments" / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def load_simulations(agent: str, env: str):
    path = RESULTS_DIR / f"{agent}_{env}" / "results.json"
    if not path.exists():
        return []
    return Results.load(str(path)).simulations


def build_metrics_table() -> pd.DataFrame:
    rows = []
    for env in ENVS:
        for agent in AGENTS:
            sims = load_simulations(agent, env)
            if not sims:
                continue
            task_trials = defaultdict(list)
            rewards = []
            for sim in sims:
                r = sim.reward_info.reward if sim.reward_info else 0.0
                task_trials[sim.task_id].append(r)
                rewards.append(r)
            tr = list(task_trials.values())
            rows.append({
                "Agent": agent,
                "Domain": env,
                "pass^1": pass_k(tr, k=1),
                "pass^2": pass_k(tr, k=2),
                "pass^3": pass_k(tr, k=3),
                "compliance_rate": compliance_rate(rewards),
                "n_tasks": len(task_trials),
            })
    return pd.DataFrame(rows)


def plot_pass_k_comparison(df: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, env in zip(axes, ENVS):
        data = df[df["Domain"] == env].melt(
            id_vars="Agent",
            value_vars=["pass^1", "pass^2", "pass^3"],
            var_name="k", value_name="Score",
        )
        sns.barplot(data=data, x="Agent", y="Score", hue="k", ax=ax)
        ax.set_title(f"pass^k — {env}")
        ax.set_ylim(0, 1)
    plt.tight_layout()
    out = FIGURES_DIR / "pass_k_comparison.pdf"
    plt.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def plot_compliance(df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.barplot(data=df, x="Agent", y="compliance_rate", hue="Domain", ax=ax)
    ax.set_title("Policy Compliance Rate by Agent and Domain")
    ax.set_ylim(0, 1)
    plt.tight_layout()
    out = FIGURES_DIR / "compliance_comparison.pdf"
    plt.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def run_significance_tests(df: pd.DataFrame):
    print("\n=== Statistical Significance (Welch's t-test, retail raw rewards) ===")
    baseline_sims = load_simulations("baseline", "retail")
    b_rewards = [s.reward_info.reward for s in baseline_sims if s.reward_info]
    for agent in ["tool", "memory", "handoff"]:
        sims = load_simulations(agent, "retail")
        a_rewards = [s.reward_info.reward for s in sims if s.reward_info]
        if not b_rewards or not a_rewards:
            continue
        t, p = stats.ttest_ind(a_rewards, b_rewards, equal_var=False)
        print(f"  baseline vs {agent}: t={t:.3f}, p={p:.4f} {'*' if p < 0.05 else 'ns'}")


if __name__ == "__main__":
    df = build_metrics_table()
    print("\n=== Full Metrics Table ===")
    print(df.to_string(index=False))
    df.to_csv(FIGURES_DIR / "metrics_table.csv", index=False)
    if df.empty:
        print("No results found. Run experiments first.")
    else:
        plot_pass_k_comparison(df)
        plot_compliance(df)
        run_significance_tests(df)
    print(f"\nAll figures saved to {FIGURES_DIR}/")
