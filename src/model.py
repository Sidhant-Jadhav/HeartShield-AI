"""Logistic client updates and weighted federated averaging."""
import random

import numpy as np

from privacy import CLIP as CLIP, DELTA as DELTA, calibrate_gaussian
from shap_values import explain as explain


ROUNDS = 36
LOCAL_STEPS = 3
LEARNING_RATE = 1.5
L2 = .003
THRESHOLD = .5
CHECKPOINTS = (0, 1, 3, 6, 12, 18, 24, 30, ROUNDS)


def privacy(epsilon, steps=ROUNDS * LOCAL_STEPS):
    """Calibrate Gaussian noise for the default number of local updates."""
    return calibrate_gaussian(epsilon, steps)


def sigmoid(logits):
    """Convert log-odds to scores while avoiding overflow in the exponential."""
    return 1 / (1 + np.exp(-np.clip(logits, -500, 500)))


class Client:
    """A simulator client owns its records and returns only parameters."""

    def __init__(self, design, labels, gaussian):
        self.design = design
        self.labels = labels
        self.count = len(labels)
        self.gaussian = gaussian
        self.norms = np.linalg.norm(design, axis=1)

    def train(self, initial, steps, multiplier):
        """Start at the server's weights and train on this client's full batch."""
        weights = initial.copy()
        # Replacing one record can change two clipped contributions to the sum.
        noise_std = multiplier * (2 * CLIP / self.count)
        for _ in range(steps):
            residual = sigmoid(self.design @ weights) - self.labels
            if multiplier:
                # Per-record gradient is residual_i * design_i. Clip its L2 norm.
                gradient_norms = np.maximum(np.abs(residual), 1e-300) * self.norms
                clip_factors = np.minimum(1, CLIP / gradient_norms)
                residual *= clip_factors
            gradient = (residual @ self.design) / self.count
            if multiplier:
                noise = np.fromiter(
                    (self.gaussian(0, noise_std) for _ in weights),
                    dtype=float,
                    count=len(weights),
                )
                gradient += noise
            # The intercept has no L2 penalty.
            gradient[1:] += L2 * weights[1:]
            weights -= LEARNING_RATE * gradient
        return weights


def train(clients, dimension, multiplier, validate, gaussian=None):
    """Run weighted FedAvg and record validation AUC at selected checkpoints."""
    if gaussian is None:
        # Noise uses OS randomness. Partition seeds are handled separately.
        gaussian = random.SystemRandom().gauss
    clients = [Client(x, y, gaussian) for x, y in clients]
    weights = np.zeros(dimension)
    counts = [client.count for client in clients]
    curve = [validate(weights)]
    for round_number in range(1, ROUNDS + 1):
        local_weights = [client.train(weights, LOCAL_STEPS, multiplier) for client in clients]
        weights = np.average(local_weights, axis=0, weights=counts)
        if round_number in CHECKPOINTS:
            curve.append(validate(weights))
    return weights, curve
