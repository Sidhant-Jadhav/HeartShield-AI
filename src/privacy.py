"""Privacy settings and Gaussian noise calibration for federated training."""

import math


BUDGETS = (None, 0.05, 0.25, 1, 4)
PRIVACY_LABELS = {None: "No added privacy", 0.05: "Strongest", 0.25: "Strong", 1: "Moderate", 4: "Light"}
DELTA = 1e-6
CLIP = 3.0


def calibrate_gaussian(epsilon, steps):
    """Calibrate one client's full-batch updates under replacement adjacency."""
    if epsilon <= 0 or steps <= 0:
        raise ValueError("A private fit needs positive epsilon and a positive step count.")
    sqrt_log_delta = math.sqrt(math.log(1 / DELTA))
    # Rationalized inverse of epsilon = rho + 2 sqrt(rho log(1/delta)).
    rho = (epsilon / (math.sqrt(sqrt_log_delta * sqrt_log_delta + epsilon) + sqrt_log_delta)) ** 2
    return {
        "epsilon": epsilon,
        "delta": DELTA,
        "rho": rho,
        "steps": steps,
        "clip": CLIP,
        "multiplier": math.sqrt(steps / (2 * rho)),
    }
