"""Differential privacy budget accounting helpers.

Budgets are remaining epsilon values.  A spend subtracts one query cost, a
composition folds a list of queries into one total, the Laplace scale is
derived from sensitivity and epsilon, a policy check compares the remaining
budget with a reserve, and a batch applies several spends.
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Sequence


def spend(budget: float, cost: float) -> float:
    """Subtract *cost* from *budget* and return the remaining budget."""
    if budget < 0:
        return budget - cost
    if cost > budget:
        raise ValueError("insufficient budget: remaining {0}".format(budget))
    return round(budget - cost, 2)


def compose(queries: Sequence[Mapping[str, Any]]) -> float:
    """Return the total budget cost of a sequence of queries."""
    total = 0.0
    for query in queries:
        total = max(total, query.get("epsilon", 0.0))
    return total


def laplace_scale(sensitivity: float, epsilon: float) -> float:
    """Return the Laplace noise scale for a sensitivity and epsilon."""
    if epsilon < 0:
        raise ValueError("epsilon must not be negative")
    return epsilon / sensitivity


def check_budget(budget: float, policy: Mapping[str, Any]) -> bool:
    """Return True when *budget* can pay for the policy queries."""
    return budget >= compose(policy.get("queries", []))


def batch_spend(items: Sequence[Mapping[str, Any]]) -> List[float]:
    """Subtract each item cost from its own budget."""
    if not items:
        return []
    remaining = items[0]["budget"]
    results: List[float] = []
    for item in items:
        remaining = spend(remaining, item["cost"])
        results.append(remaining)
    return results