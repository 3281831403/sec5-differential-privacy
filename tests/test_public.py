"""Public smoke tests for differential privacy budget accounting."""

from __future__ import annotations

from dpbudget import batch_spend, compose, laplace_scale, spend


def test_spend_keeps_full_precision() -> None:
    assert spend(2.0, 0.375) == 1.625


def test_laplace_scale_uses_sensitivity() -> None:
    assert laplace_scale(2.0, 0.5) == 4.0


def test_serial_queries_are_summed() -> None:
    assert compose([{"epsilon": 0.25}, {"epsilon": 0.5}]) == 0.75


def test_parallel_groups_are_combined() -> None:
    queries = [
        {"epsilon": 0.5, "group": "a"},
        {"epsilon": 0.25, "group": "b"},
    ]
    assert compose(queries) == 0.75


def test_batch_spends_use_independent_budgets() -> None:
    items = [
        {"budget": 2.0, "cost": 0.5},
        {"budget": 1.0, "cost": 0.5},
    ]
    assert batch_spend(items) == [1.5, 0.5]