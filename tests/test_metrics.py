import math

import pytest
from evaluation.metrics import pass_k, mean_reward, compliance_rate


def test_pass_k_all_success():
    trial_rewards = [[1.0, 1.0, 1.0]]
    assert pass_k(trial_rewards, k=3) == pytest.approx(1.0)


def test_pass_k_never_success():
    trial_rewards = [[0.0, 0.0, 0.0]]
    assert pass_k(trial_rewards, k=1) == pytest.approx(0.0)


def test_pass_k_partial():
    trial_rewards = [[1.0, 1.0], [0.0, 0.0]]
    assert pass_k(trial_rewards, k=1) == pytest.approx(0.5)
    assert pass_k(trial_rewards, k=2) == pytest.approx(0.5)


def test_pass_k_inconsistent():
    # pass^1 = mean reward; pass^2 = P(at least one of the 2 trials succeeds).
    # With one success in two trials, at least one of two always succeeds.
    trial_rewards = [[1.0, 0.0]]
    assert pass_k(trial_rewards, k=1) == pytest.approx(0.5)
    assert pass_k(trial_rewards, k=2) == pytest.approx(1.0)


def test_mean_reward():
    trial_rewards = [[1.0, 0.5], [0.5, 0.5]]
    assert mean_reward(trial_rewards) == pytest.approx(0.625)


def test_compliance_rate_all_compliant():
    rewards = [1.0, 1.0, 1.0]
    assert compliance_rate(rewards) == pytest.approx(1.0)


def test_compliance_rate_half_violations():
    rewards = [0.0, 1.0]
    assert compliance_rate(rewards) == pytest.approx(0.5)


def test_pass_k_empty_input():
    assert math.isnan(pass_k([], k=1))
    assert math.isnan(pass_k([], k=3))


def test_mean_reward_empty():
    assert mean_reward([]) == pytest.approx(0.0)


def test_compliance_rate_empty():
    assert compliance_rate([]) == pytest.approx(0.0)


def test_pass_k_k_exceeds_trials():
    # k=5 but only 2 trials per task — pass^5 is undefined, so the metric is NaN.
    assert math.isnan(pass_k([[1.0, 1.0], [1.0, 1.0]], k=5))
