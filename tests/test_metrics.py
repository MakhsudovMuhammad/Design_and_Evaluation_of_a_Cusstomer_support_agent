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
    # pass^1 = mean reward; pass^2 = fraction of tasks consistent across 2 trials
    trial_rewards = [[1.0, 0.0]]
    assert pass_k(trial_rewards, k=1) == pytest.approx(0.5)
    assert pass_k(trial_rewards, k=2) == pytest.approx(0.0)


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
    assert pass_k([], k=1) == pytest.approx(0.0)
    assert pass_k([], k=3) == pytest.approx(0.0)


def test_mean_reward_empty():
    assert mean_reward([]) == pytest.approx(0.0)


def test_compliance_rate_empty():
    assert compliance_rate([]) == pytest.approx(0.0)


def test_pass_k_k_exceeds_trials():
    import warnings
    # k=5 but only 2 trials — should warn and return 0.0
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        result = pass_k([[1.0, 1.0], [1.0, 1.0]], k=5)
    assert result == pytest.approx(0.0)
    assert len(w) == 1
    assert "no task has >= 5 trials" in str(w[0].message)
