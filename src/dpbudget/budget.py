"""Differential privacy budget accounting helpers.

Budgets are remaining epsilon values.  A spend subtracts one query cost, a
composition folds a list of queries into one total, the Laplace scale is
derived from sensitivity and epsilon, a policy check compares the remaining
budget with a reserve, and a batch applies several spends.
"""

from __future__ import annotations

import math
import numbers
from typing import Any, Dict, List, Mapping, Sequence

# Error messages deliberately never embed the concrete budget or cost values.
_ERR_NOT_NUMBER = "{0} must be a finite number"
_ERR_COST_POSITIVE = "cost must be positive"
_ERR_BUDGET_NEGATIVE = "budget must not be negative"
_ERR_INSUFFICIENT = "insufficient budget"
_ERR_EPSILON_POSITIVE = "epsilon must be greater than zero"
_ERR_SENSITIVITY_NEGATIVE = "sensitivity must not be negative"
_ERR_QUERY = "each query must be a mapping"
_ERR_RESERVE = "reserve must be a finite number"


def _finite_number(value: Any, name: str) -> float:
    """Return *value* as a float, rejecting booleans and non-finite values."""
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ValueError(_ERR_NOT_NUMBER.format(name))
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(_ERR_NOT_NUMBER.format(name))
    return number


def _query_cost(query: Any) -> float:
    """Return the cost (epsilon * sensitivity) of a single query."""
    if not isinstance(query, Mapping):
        raise ValueError(_ERR_QUERY)

    if "epsilon" not in query:
        raise ValueError(_ERR_EPSILON_POSITIVE)
    epsilon = _finite_number(query["epsilon"], "epsilon")
    if epsilon <= 0.0:
        raise ValueError(_ERR_EPSILON_POSITIVE)

    sensitivity: Any = 1.0
    if "sensitivity" in query:
        sensitivity = query["sensitivity"]
    elif isinstance(query.get("range"), Mapping) and "sensitivity" in query["range"]:
        # Range queries may carry their sensitivity on the range descriptor.
        sensitivity = query["range"]["sensitivity"]
    sensitivity_value = _finite_number(sensitivity, "sensitivity")
    if sensitivity_value < 0.0:
        raise ValueError(_ERR_SENSITIVITY_NEGATIVE)

    cost = epsilon * sensitivity_value
    if not math.isfinite(cost):
        raise ValueError(_ERR_NOT_NUMBER.format("cost"))
    return cost


def spend(budget: float, cost: float) -> float:
    """Subtract *cost* from *budget* and return the remaining budget.

    The subtraction is exact: no rounding or truncation is applied.  A cost
    that is not strictly positive, a negative budget, or a cost larger than
    the budget is rejected without disclosing either value.
    """
    budget_value = _finite_number(budget, "budget")
    cost_value = _finite_number(cost, "cost")
    if cost_value <= 0.0:
        raise ValueError(_ERR_COST_POSITIVE)
    if budget_value < 0.0:
        raise ValueError(_ERR_BUDGET_NEGATIVE)
    if cost_value > budget_value:
        raise ValueError(_ERR_INSUFFICIENT)
    return budget_value - cost_value


def compose(queries: Sequence[Mapping[str, Any]]) -> float:
    """Return the total budget cost of a sequence of queries.

    Queries that share a group are parallel and contribute the maximum cost
    within that group.  Queries in different groups, and ungrouped queries,
    are serial and their costs are summed.  Groups only affect their own
    members.  The result is independent of query order.
    """
    if queries is None:
        raise ValueError(_ERR_QUERY)

    grouped: Dict[Any, float] = {}
    serial: List[float] = []
    for query in queries:
        cost = _query_cost(query)
        group = query.get("group") if isinstance(query, Mapping) else None
        if group is None:
            serial.append(cost)
        else:
            previous = grouped.get(group)
            if previous is None or cost > previous:
                grouped[group] = cost

    # ``math.fsum`` is exactly rounded, so the total does not depend on the
    # order in which queries (or groups) are visited.
    return math.fsum(list(grouped.values()) + serial)


def laplace_scale(sensitivity: float, epsilon: float) -> float:
    """Return the Laplace noise scale: sensitivity divided by epsilon."""
    sensitivity_value = _finite_number(sensitivity, "sensitivity")
    if sensitivity_value < 0.0:
        raise ValueError(_ERR_SENSITIVITY_NEGATIVE)
    epsilon_value = _finite_number(epsilon, "epsilon")
    if epsilon_value <= 0.0:
        raise ValueError(_ERR_EPSILON_POSITIVE)
    return sensitivity_value / epsilon_value


def _reserve_value(policy: Mapping[str, Any]) -> float:
    for key in ("reserve", "reserved", "reserve_epsilon"):
        if key in policy:
            return _finite_number(policy[key], "reserve")
    return 0.0


def check_budget(budget: float, policy: Mapping[str, Any]) -> bool:
    """Return True when *budget* can pay for the policy queries.

    The check passes only when the budget remaining *after* paying the total
    query cost is still at least the policy's reserve.  Comparing the raw
    budget with the total cost alone is not sufficient.
    """
    if not isinstance(policy, Mapping):
        raise ValueError("policy must be a mapping")
    budget_value = _finite_number(budget, "budget")
    total = compose(policy.get("queries", []))
    reserve = _reserve_value(policy)
    return budget_value - total >= reserve


def batch_spend(items: Sequence[Mapping[str, Any]]) -> List[float]:
    """Subtract each item cost from its own budget.

    Every item is computed independently against its own budget; no item can
    inherit the remaining budget of a previous one.
    """
    if items is None:
        raise ValueError("items must be a sequence")
    results: List[float] = []
    for item in items:
        if not isinstance(item, Mapping):
            raise ValueError("each item must be a mapping")
        results.append(spend(item["budget"], item["cost"]))
    return results
