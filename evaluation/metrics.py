import math
from typing import List
import numpy as np


def pass_k(trial_rewards: List[List[float]], k: int) -> float:
    """
    pass^k metric (Chen et al., 2021): the probability that at least one of k
    independent trials of a task succeeds, averaged over tasks.

    trial_rewards[i][j] = reward for task i on trial j.

    For a task with n trials of which c succeed (reward >= 1.0), the unbiased
    per-task estimate is  1 - C(n - c, k) / C(n, k).  pass^1 reduces to the
    mean reward. Tasks with fewer than k trials are undefined and skipped; if
    no task has >= k trials the metric is NaN (e.g. pass^3 with only 2 trials).
    """
    per_task = []
    for task in trial_rewards:
        n = len(task)
        if n < k:
            continue
        c = sum(1 for r in task if r >= 1.0)
        per_task.append(1.0 - math.comb(n - c, k) / math.comb(n, k))
    if not per_task:
        return float("nan")
    return float(np.mean(per_task))


def mean_reward(trial_rewards: List[List[float]]) -> float:
    all_rewards = [r for task in trial_rewards for r in task]
    return float(np.mean(all_rewards)) if all_rewards else 0.0


def compliance_rate(rewards: List[float]) -> float:
    """Fraction of simulations with reward == 1.0 (fully successful per policy)."""
    if not rewards:
        return 0.0
    return sum(1 for r in rewards if r >= 1.0) / len(rewards)
