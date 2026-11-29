"""Contract tests for differential privacy budget accounting."""

from __future__ import annotations

import math

import pytest

from dpbudget import batch_spend, check_budget, compose, laplace_scale, spend


# --- spend -----------------------------------------------------------------


def test_spend_keeps_float_value_unrounded() -> None:
    assert spend(0.3, 0.1) == 0.3 - 0.1
    assert spend(1.0, 0.1) == 1.0 - 0.1
    assert spend(2.0, 0.375) == 1.625


def test_spend_rejects_cost_above_budget() -> None:
    with pytest.raises(ValueError):
        spend(1.0, 1.5)


def test_spend_allows_exact_budget() -> None:
    assert spend(1.0, 1.0) == 0.0


@pytest.mark.parametrize("cost", [0.0, -0.5])
def test_spend_rejects_non_positive_cost(cost: float) -> None:
    with pytest.raises(ValueError):
        spend(1.0, cost)


def test_spend_rejects_negative_budget() -> None:
    with pytest.raises(ValueError):
        spend(-1.0, 0.5)


@pytest.mark.parametrize("value", [True, False])
def test_spend_rejects_booleans(value: bool) -> None:
    with pytest.raises(ValueError):
        spend(value, 0.5)
    with pytest.raises(ValueError):
        spend(1.0, value)


@pytest.mark.parametrize("value", [math.inf, math.nan])
def test_spend_rejects_non_finite(value: float) -> None:
    with pytest.raises(ValueError):
        spend(value, 0.5)
    with pytest.raises(ValueError):
        spend(1.0, value)


def test_spend_error_does_not_leak_values() -> None:
    with pytest.raises(ValueError) as exc:
        spend(1.234567, 9.876543)
    message = str(exc.value)
    assert "1.234567" not in message
    assert "9.876543" not in message


# --- laplace_scale ---------------------------------------------------------


def test_laplace_scale_divides_by_epsilon() -> None:
    assert laplace_scale(2.0, 0.5) == 4.0
    assert laplace_scale(0.5, 2.0) == 0.25


def test_laplace_scale_allows_zero_sensitivity() -> None:
    assert laplace_scale(0.0, 1.0) == 0.0


def test_laplace_scale_rejects_negative_sensitivity() -> None:
    with pytest.raises(ValueError):
        laplace_scale(-1.0, 1.0)


@pytest.mark.parametrize("epsilon", [0.0, -0.5])
def test_laplace_scale_rejects_non_positive_epsilon(epsilon: float) -> None:
    with pytest.raises(ValueError):
        laplace_scale(1.0, epsilon)


# --- compose ---------------------------------------------------------------


def test_compose_empty_is_zero() -> None:
    assert compose([]) == 0.0


def test_compose_serial_queries_sum() -> None:
    assert compose([{"epsilon": 0.25}, {"epsilon": 0.5}]) == 0.75


def test_compose_uses_sensitivity() -> None:
    assert compose([{"epsilon": 0.5, "sensitivity": 2.0}]) == 1.0
    assert compose([{"epsilon": 0.1}, {"epsilon": 0.2, "sensitivity": 3.0}]) == pytest.approx(0.7)


def test_compose_defaults_sensitivity_to_one() -> None:
    assert compose([{"epsilon": 0.3}]) == 0.3


def test_compose_uses_range_sensitivity() -> None:
    queries = [{"epsilon": 0.5, "range": {"sensitivity": 2.0}}]
    assert compose(queries) == 1.0


def test_compose_parallel_group_takes_max() -> None:
    queries = [
        {"epsilon": 0.5, "group": "a"},
        {"epsilon": 0.25, "group": "a"},
    ]
    assert compose(queries) == 0.5


def test_compose_groups_only_affect_members() -> None:
    queries = [
        {"epsilon": 0.5, "group": "a"},
        {"epsilon": 0.25, "group": "b"},
        {"epsilon": 0.1},
    ]
    assert compose(queries) == 0.85


def test_compose_order_independent() -> None:
    queries = [
        {"epsilon": 0.1, "group": "a"},
        {"epsilon": 0.3, "group": "a"},
        {"epsilon": 0.2, "group": "b"},
        {"epsilon": 0.05},
        {"epsilon": 0.15},
    ]
    expected = compose(queries)
    assert compose(list(reversed(queries))) == expected
    assert compose(sorted(queries, key=lambda q: q["epsilon"])) == expected


def test_compose_smaller_new_member_does_not_change_group() -> None:
    base = [{"epsilon": 0.5, "group": "a"}, {"epsilon": 0.2}]
    extra = base + [{"epsilon": 0.1, "group": "a"}]
    assert compose(extra) == compose(base)


def test_compose_is_deterministic() -> None:
    queries = [{"epsilon": 0.1}, {"epsilon": 0.2}, {"epsilon": 0.3}]
    assert compose(queries) == compose(queries)


def test_compose_rejects_non_positive_epsilon() -> None:
    with pytest.raises(ValueError):
        compose([{"epsilon": 0.0}])
    with pytest.raises(ValueError):
        compose([{"epsilon": -1.0}])


def test_compose_rejects_negative_sensitivity() -> None:
    with pytest.raises(ValueError):
        compose([{"epsilon": 0.5, "sensitivity": -1.0}])


# --- check_budget ----------------------------------------------------------


def test_check_budget_requires_reserve_after_cost() -> None:
    policy = {"queries": [{"epsilon": 0.5}], "reserve": 0.25}
    assert check_budget(1.0, policy) is True
    assert check_budget(0.75, policy) is True
    # 0.74 - 0.5 = 0.24 < 0.25
    assert check_budget(0.74, policy) is False


def test_check_budget_without_reserve_compares_remaining() -> None:
    policy = {"queries": [{"epsilon": 0.5}]}
    assert check_budget(0.5, policy) is True
    assert check_budget(0.49, policy) is False


def test_check_budget_uses_composed_total() -> None:
    policy = {"queries": [{"epsilon": 0.4, "group": "a"}, {"epsilon": 0.4, "group": "a"}]}
    assert check_budget(0.4, policy) is True


# --- batch_spend -----------------------------------------------------------


def test_batch_spend_uses_independent_budgets() -> None:
    items = [
        {"budget": 2.0, "cost": 0.5},
        {"budget": 1.0, "cost": 0.5},
    ]
    assert batch_spend(items) == [1.5, 0.5]


def test_batch_spend_does_not_carry_balance_forward() -> None:
    items = [
        {"budget": 1.0, "cost": 1.0},
        {"budget": 1.0, "cost": 1.0},
    ]
    assert batch_spend(items) == [0.0, 0.0]


def test_batch_spend_rejects_overspend_independently() -> None:
    with pytest.raises(ValueError):
        batch_spend([
            {"budget": 1.0, "cost": 1.0},
            {"budget": 1.0, "cost": 1.5},
        ])


def test_batch_spend_empty() -> None:
    assert batch_spend([]) == []
