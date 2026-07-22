from typing import List
import numpy as np


def pass_k(trial_rewards: List[List[float]], k: int) -> float:
    """
    pass^k metric from the tau-bench paper.
    trial_rewards[i][j] = reward for task i on trial j.

    pass^1 = mean of per-task means (consistent with paper for unbalanced trial counts).
    pass^k (k>1) = fraction of tasks where ALL first k trials have reward >= 1.0.
    """
    if not trial_rewards:
        return 0.0

    if k == 1:
        per_task = [float(np.mean(task)) for task in trial_rewards if task]
        return float(np.mean(per_task)) if per_task else 0.0

    n_tasks = len(trial_rewards)
    tasks_with_k = [t for t in trial_rewards if len(t) >= k]
    if not tasks_with_k:
        import warnings
        warnings.warn(f"pass_k: no task has >= {k} trials; returning 0.0", stacklevel=2)
        return 0.0
    consistent = sum(1 for task in tasks_with_k if all(r >= 1.0 for r in task[:k]))
    return consistent / n_tasks


def mean_reward(trial_rewards: List[List[float]]) -> float:
    all_rewards = [r for task in trial_rewards for r in task]
    return float(np.mean(all_rewards)) if all_rewards else 0.0


def compliance_rate(rewards: List[float]) -> float:
    """Fraction of simulations with reward == 1.0 (fully successful per policy)."""
    if not rewards:
        return 0.0
    return sum(1 for r in rewards if r >= 1.0) / len(rewards)
