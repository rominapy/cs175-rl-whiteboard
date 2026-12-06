"""Step rewards for whiteboard drawing actions."""

DEFAULT_REWARD_WEIGHTS = {
    "invalid_action": -0.2,
    "valid_placement": 0.5,
    "correct_edge": 1.0,
    "incorrect_edge": -0.5,
    "layout": 1.0,
    "completion": 5.0,
    "timeout": -1.0,
}

_COMPONENT_KEYS = (
    "invalid",
    "placement",
    "correct_edge",
    "incorrect_edge",
    "layout",
    "completion",
    "timeout",
)


def resolve_reward_weights(weights=None):
    """Return a complete weight map, starting from the documented defaults."""
    resolved = dict(DEFAULT_REWARD_WEIGHTS)
    if not weights:
        return resolved
    unknown = set(weights) - set(DEFAULT_REWARD_WEIGHTS)
    if unknown:
        names = ", ".join(sorted(unknown))
        raise ValueError(f"Unknown reward weights: {names}")
    resolved.update(weights)
    return {key: float(resolved[key]) for key in DEFAULT_REWARD_WEIGHTS}


def reward_components(outcome, evaluation, truncated, weights):
    """Map one transition to named reward terms.

    ``evaluation`` is present only on a terminal step. Completion follows
    ``successful_completion``, not the ``terminated`` flag: a finished diagram
    can still contain the wrong edges. Timeout applies only when the step
    limit cuts off an unsuccessful diagram.
    """
    components = {key: 0.0 for key in _COMPONENT_KEYS}
    if outcome == "invalid":
        components["invalid"] = float(weights["invalid_action"])
    elif outcome == "placement":
        components["placement"] = float(weights["valid_placement"])
    elif outcome == "correct_edge":
        components["correct_edge"] = float(weights["correct_edge"])
    elif outcome == "incorrect_edge":
        components["incorrect_edge"] = float(weights["incorrect_edge"])
    else:
        raise ValueError(f"Unknown reward outcome: {outcome}")

    if evaluation is not None:
        components["layout"] = (
            float(weights["layout"]) * float(evaluation["layout_quality_pct"]) / 100.0
        )
        if evaluation["successful_completion"]:
            components["completion"] = float(weights["completion"])
        elif truncated:
            components["timeout"] = float(weights["timeout"])
    return components


def total_reward(components):
    return float(sum(components.values()))
