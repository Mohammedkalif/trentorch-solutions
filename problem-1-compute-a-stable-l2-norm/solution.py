import math

def solve(x):
    if x is None:
        raise ValueError("Input cannot be None")

    try:
        values = list(x)
    except (TypeError, ValueError):
        raise ValueError("Input must be iterable")

    if not values:
        raise ValueError("Input cannot be empty")

    if any(not isinstance(i, (int, float)) or isinstance(i, bool)
           or not math.isfinite(i) for i in values):
        raise ValueError("Input must contain finite numbers")

    return math.hypot(*values)
