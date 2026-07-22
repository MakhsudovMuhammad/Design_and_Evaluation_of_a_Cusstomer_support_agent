"""
Generate all evaluation figures from raw experiment results.
Run: python -m evaluation.generate_figures

Produces 8 figures in experiments/figures/:
  - pass_k_comparison.pdf        aggregate: pass^k by agent, faceted by domain
  - compliance_comparison.pdf    aggregate: policy compliance rate by agent x domain
  - task_heatmap.pdf             per-task, per-agent mean reward, faceted by domain
  - duration_distribution.pdf    per-simulation wall-clock duration by agent, faceted by domain
  - turns_distribution.pdf       per-simulation conversation length (turns) by agent, faceted by domain
  - cost_distribution.pdf        per-simulation LLM cost (USD) by agent, faceted by domain
  - escalation_rate.pdf          handoff-agent escalation rate by domain
  - cost_vs_performance.pdf      cost/performance tradeoff, all agents x domains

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
import matplotlib.ticker as mticker
import seaborn as sns
from tau2.data_model.simulation import Results
from evaluation.metrics import pass_k, compliance_rate

AGENTS = ["baseline", "tool", "memory", "handoff"]
AGENT_LABELS = {"baseline": "Baseline", "tool": "Tool", "memory": "Memory", "handoff": "Handoff"}
ENVS = ["retail", "banking_knowledge"]
ENV_LABELS = {"retail": "Retail", "banking_knowledge": "Banking"}
RESULTS_DIR = _ROOT / "experiments" / "results"
FIGURES_DIR = _ROOT / "experiments" / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

# Categorical palette, fixed slot order (validated: worst adjacent CVD dE 24.2).
AGENT_COLOR = {
    "baseline": "#2a78d6",  # slot 1 blue
    "tool":     "#1baf7a",  # slot 2 aqua
    "memory":   "#eda100",  # slot 3 yellow
    "handoff":  "#008300",  # slot 4 green
}
INK_PRIMARY = "#0b0b0b"
INK_SECONDARY = "#52514e"
INK_MUTED = "#898781"
GRIDLINE = "#e1e0d9"
BASELINE_AXIS = "#c3c2b7"

plt.rcParams.update({
    "font.family": "sans-serif",
    "text.color": INK_PRIMARY,
    "axes.edgecolor": BASELINE_AXIS,
    "axes.labelcolor": INK_SECONDARY,
    "xtick.color": INK_MUTED,
    "ytick.color": INK_MUTED,
    "axes.titlecolor": INK_PRIMARY,
    "figure.facecolor": "#fcfcfb",
    "axes.facecolor": "#fcfcfb",
    "savefig.facecolor": "#fcfcfb",
})


def style_axes(ax, y_grid=True):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_color(BASELINE_AXIS)
    ax.tick_params(left=False, bottom=False)
    if y_grid:
        ax.yaxis.grid(True, color=GRIDLINE, linewidth=0.8, zorder=0)
        ax.set_axisbelow(True)


def label_bars(ax, fmt="{:.2f}"):
    for p in ax.patches:
        h = p.get_height()
        if h != h:  # NaN
            continue
        ax.annotate(
            fmt.format(h),
            (p.get_x() + p.get_width() / 2, h),
            ha="center", va="bottom", fontsize=8, color=INK_SECONDARY,
            xytext=(0, 2), textcoords="offset points",
        )


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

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


def build_simulation_records() -> pd.DataFrame:
    """One row per simulation: agent, domain, reward, duration, turns, cost, escalated."""
    rows = []
    for env in ENVS:
        for agent in AGENTS:
            sims = load_simulations(agent, env)
            for sim in sims:
                escalated = False
                for m in sim.messages:
                    for tc in (getattr(m, "tool_calls", None) or []):
                        if tc.name == "transfer_to_human_agents":
                            escalated = True
                rows.append({
                    "Agent": agent,
                    "Domain": env,
                    "task_id": sim.task_id,
                    "reward": sim.reward_info.reward if sim.reward_info else 0.0,
                    "duration": sim.duration,
                    "turns": len(sim.messages),
                    "cost": sim.agent_cost or 0.0,
                    "escalated": escalated,
                })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def plot_pass_k_comparison(df: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
    for ax, env in zip(axes, ENVS):
        data = df[df["Domain"] == env].melt(
            id_vars="Agent", value_vars=["pass^1", "pass^2", "pass^3"],
            var_name="k", value_name="Score",
        )
        data["Agent"] = pd.Categorical(data["Agent"], categories=AGENTS, ordered=True)
        sns.barplot(
            data=data, x="k", y="Score", hue="Agent", hue_order=AGENTS,
            palette=AGENT_COLOR, ax=ax, edgecolor="none", width=0.7,
        )
        label_bars(ax)
        style_axes(ax)
        ax.set_title(ENV_LABELS[env], fontsize=11, loc="left")
        ax.set_ylim(0, 1.08)
        ax.set_xlabel("")
        ax.set_ylabel("Score" if env == ENVS[0] else "")
        ax.legend_.remove() if ax.legend_ else None
    handles, labels = axes[0].get_legend_handles_labels()
    labels = [AGENT_LABELS[l] for l in labels]
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.06),
               ncol=4, frameon=False, fontsize=9)
    fig.suptitle("")
    plt.tight_layout()
    out = FIGURES_DIR / "pass_k_comparison.pdf"
    plt.savefig(out, bbox_inches="tight")
    plt.savefig(out.with_suffix(".png"), bbox_inches="tight", dpi=200)
    plt.close(fig)
    print(f"Saved {out}")


def plot_compliance(df: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2), sharey=True)
    for ax, env in zip(axes, ENVS):
        data = df[df["Domain"] == env].copy()
        data["Agent"] = pd.Categorical(data["Agent"], categories=AGENTS, ordered=True)
        data = data.sort_values("Agent")
        sns.barplot(
            data=data, x="Agent", y="compliance_rate", hue="Agent",
            order=AGENTS, hue_order=AGENTS, palette=AGENT_COLOR, ax=ax,
            edgecolor="none", width=0.6, legend=False,
        )
        label_bars(ax)
        style_axes(ax)
        ax.set_title(ENV_LABELS[env], fontsize=11, loc="left")
        ax.set_xticklabels([AGENT_LABELS[a] for a in AGENTS])
        ax.set_ylim(0, 1.08)
        ax.set_xlabel("")
        ax.set_ylabel("Compliance rate" if env == ENVS[0] else "")
    plt.tight_layout()
    out = FIGURES_DIR / "compliance_comparison.pdf"
    plt.savefig(out, bbox_inches="tight")
    plt.savefig(out.with_suffix(".png"), bbox_inches="tight", dpi=200)
    plt.close(fig)
    print(f"Saved {out}")


def _boxplot_by_agent(sim_df: pd.DataFrame, value_col: str, ylabel: str, fname: str,
                       fmt_y=None, log_y=False):
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.5))
    for ax, env in zip(axes, ENVS):
        data = sim_df[sim_df["Domain"] == env].copy()
        data["Agent"] = pd.Categorical(data["Agent"], categories=AGENTS, ordered=True)
        sns.boxplot(
            data=data, x="Agent", y=value_col, order=AGENTS, hue="Agent",
            hue_order=AGENTS, palette=AGENT_COLOR, ax=ax, width=0.55,
            fliersize=2, linewidth=1.1, legend=False,
        )
        style_axes(ax)
        ax.set_title(ENV_LABELS[env], fontsize=11, loc="left")
        ax.set_xticklabels([AGENT_LABELS[a] for a in AGENTS])
        ax.set_xlabel("")
        ax.set_ylabel(ylabel if env == ENVS[0] else "")
        if log_y:
            ax.set_yscale("log")
        if fmt_y:
            ax.yaxis.set_major_formatter(mticker.FuncFormatter(fmt_y))
    plt.tight_layout()
    out = FIGURES_DIR / fname
    plt.savefig(out, bbox_inches="tight")
    plt.savefig(out.with_suffix(".png"), bbox_inches="tight", dpi=200)
    plt.close(fig)
    print(f"Saved {out}")


def plot_task_heatmap(sim_df: pd.DataFrame):
    # Sequential blue ramp, light -> dark (single hue, magnitude encoding).
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("seq_blue", ["#cde2fb", "#104281"])

    fig, axes = plt.subplots(1, 2, figsize=(11, 6.5))
    for ax, env in zip(axes, ENVS):
        data = sim_df[sim_df["Domain"] == env]
        pivot = data.groupby(["task_id", "Agent"])["reward"].mean().unstack("Agent")
        pivot = pivot.reindex(columns=AGENTS)
        pivot = pivot.loc[sorted(pivot.index, key=lambda t: (len(t), t))]
        im = ax.imshow(pivot.values, cmap=cmap, vmin=0, vmax=1, aspect="auto")
        for i in range(pivot.shape[0]):
            for j in range(pivot.shape[1]):
                v = pivot.values[i, j]
                if v != v:
                    continue
                txt_color = "white" if v > 0.55 else INK_PRIMARY
                ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=6.5, color=txt_color)
        ax.set_xticks(range(len(AGENTS)))
        ax.set_xticklabels([AGENT_LABELS[a] for a in AGENTS])
        ax.set_yticks(range(pivot.shape[0]))
        ax.set_yticklabels(pivot.index, fontsize=7)
        ax.set_title(ENV_LABELS[env], fontsize=11, loc="left")
        ax.set_ylabel("Task ID" if env == ENVS[0] else "")
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.tick_params(left=False, bottom=False)
    cbar = fig.colorbar(im, ax=axes, orientation="horizontal", fraction=0.035, pad=0.06,
                         aspect=40, shrink=0.5)
    cbar.set_label("Mean reward across trials", fontsize=9, color=INK_SECONDARY)
    cbar.outline.set_visible(False)
    out = FIGURES_DIR / "task_heatmap.pdf"
    plt.savefig(out, bbox_inches="tight")
    plt.savefig(out.with_suffix(".png"), bbox_inches="tight", dpi=200)
    plt.close(fig)
    print(f"Saved {out}")


def plot_duration_distribution(sim_df: pd.DataFrame):
    _boxplot_by_agent(sim_df, "duration", "Duration (s)", "duration_distribution.pdf")


def plot_turns_distribution(sim_df: pd.DataFrame):
    _boxplot_by_agent(sim_df, "turns", "Conversation length (turns)", "turns_distribution.pdf")


def plot_cost_distribution(sim_df: pd.DataFrame):
    _boxplot_by_agent(
        sim_df, "cost", "LLM cost (USD)", "cost_distribution.pdf",
        fmt_y=lambda v, _: f"${v:g}",
    )


def plot_escalation_rate(sim_df: pd.DataFrame):
    data = sim_df[sim_df["Agent"] == "handoff"].groupby("Domain")["escalated"].mean().reindex(ENVS)
    fig, ax = plt.subplots(figsize=(5, 4.2))
    bars = ax.bar(
        [ENV_LABELS[e] for e in ENVS], data.values,
        color=AGENT_COLOR["handoff"], width=0.5, edgecolor="none", zorder=3,
    )
    for b in bars:
        h = b.get_height()
        ax.annotate(f"{h:.0%}", (b.get_x() + b.get_width() / 2, h),
                    ha="center", va="bottom", fontsize=9, color=INK_SECONDARY,
                    xytext=(0, 3), textcoords="offset points")
    style_axes(ax)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Escalation rate")
    ax.set_title("Handoff agent: share of simulations escalated to a human", fontsize=10.5, loc="left")
    plt.tight_layout()
    out = FIGURES_DIR / "escalation_rate.pdf"
    plt.savefig(out, bbox_inches="tight")
    plt.savefig(out.with_suffix(".png"), bbox_inches="tight", dpi=200)
    plt.close(fig)
    print(f"Saved {out}")


def plot_cost_vs_performance(sim_df: pd.DataFrame, metrics_df: pd.DataFrame):
    agg_cost = sim_df.groupby(["Agent", "Domain"])["cost"].mean().reset_index()
    merged = metrics_df.merge(agg_cost, on=["Agent", "Domain"])

    fig, ax = plt.subplots(figsize=(7, 5.2))
    markers = {"retail": "o", "banking_knowledge": "s"}
    for _, row in merged.iterrows():
        ax.scatter(
            row["cost"], row["pass^1"],
            color=AGENT_COLOR[row["Agent"]], marker=markers[row["Domain"]],
            s=90, edgecolor="white", linewidth=0.8, zorder=3,
        )
        ax.annotate(
            AGENT_LABELS[row["Agent"]], (row["cost"], row["pass^1"]),
            fontsize=7.5, color=INK_SECONDARY, xytext=(5, 4), textcoords="offset points",
        )
    style_axes(ax)
    ax.set_xscale("log")
    ax.set_xlabel("Mean LLM cost per simulation (USD, log scale)")
    ax.set_ylabel("pass$^1$")
    ax.set_ylim(-0.05, 1.05)

    from matplotlib.lines import Line2D
    domain_handles = [
        Line2D([0], [0], marker=markers[e], color="none", markerfacecolor=INK_MUTED,
               markeredgecolor="white", markersize=8, label=ENV_LABELS[e])
        for e in ENVS
    ]
    agent_handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=AGENT_COLOR[a],
               markeredgecolor="white", markersize=8, label=AGENT_LABELS[a])
        for a in AGENTS
    ]
    leg1 = ax.legend(handles=agent_handles, title="Agent", loc="lower right",
                      frameon=False, fontsize=8, title_fontsize=8)
    ax.add_artist(leg1)
    ax.legend(handles=domain_handles, title="Domain", loc="upper left",
              frameon=False, fontsize=8, title_fontsize=8)
    ax.set_title("Cost vs. task performance", fontsize=11, loc="left")
    plt.tight_layout()
    out = FIGURES_DIR / "cost_vs_performance.pdf"
    plt.savefig(out, bbox_inches="tight")
    plt.savefig(out.with_suffix(".png"), bbox_inches="tight", dpi=200)
    plt.close(fig)
    print(f"Saved {out}")


if __name__ == "__main__":
    metrics_df = build_metrics_table()
    sim_df = build_simulation_records()

    if metrics_df.empty or sim_df.empty:
        print("No results found. Run experiments first.")
        sys.exit(0)

    metrics_df.to_csv(FIGURES_DIR / "metrics_table.csv", index=False)

    plot_pass_k_comparison(metrics_df)
    plot_compliance(metrics_df)
    plot_task_heatmap(sim_df)
    plot_duration_distribution(sim_df)
    plot_turns_distribution(sim_df)
    plot_cost_distribution(sim_df)
    plot_escalation_rate(sim_df)
    plot_cost_vs_performance(sim_df, metrics_df)

    print(f"\nAll figures saved to {FIGURES_DIR}/")
