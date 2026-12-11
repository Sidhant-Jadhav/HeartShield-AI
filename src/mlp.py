"""One-hidden-layer classifier trained with the study's weighted FedAvg."""

from dataclasses import dataclass

import numpy as np

from federated_trees import gaussian_noise
from model import L2, LOCAL_STEPS, ROUNDS, privacy, sigmoid
from privacy import CLIP


@dataclass(frozen=True)
class MLPConfig:
    width: int
    learning_rate: float


@dataclass
class MLP:
    hidden_weights: np.ndarray
    output_weights: np.ndarray

    def raw(self, design):
        activations = np.tanh(design @ self.hidden_weights)
        return activations @ self.output_weights[:-1] + self.output_weights[-1]

    def predict(self, design):
        return sigmoid(self.raw(design))


class MLPClient:
    def __init__(self, design, labels):
        self.design = design
        self.labels = labels
        self.count = len(labels)
        self.input_norm_squared = np.einsum("ij,ij->i", design, design)

    def gradient(self, hidden_weights, output_weights, clipping):
        activations = np.tanh(self.design @ hidden_weights)
        residual = sigmoid(activations @ output_weights[:-1] + output_weights[-1]) - self.labels
        backprop = (1 - activations ** 2) * output_weights[:-1] * residual[:, None]

        if clipping:
            # The hidden gradient is an outer product for each record.
            # Clip it jointly with the output gradient, including both biases.
            hidden_norm = np.einsum("ij,ij->i", backprop, backprop) * self.input_norm_squared
            output_norm = residual ** 2 * (np.einsum("ij,ij->i", activations, activations) + 1)
            factors = CLIP / np.maximum(CLIP, np.sqrt(hidden_norm + output_norm))
            backprop *= factors[:, None]
            residual *= factors

        hidden_gradient = (self.design.T @ backprop) / self.count
        output_gradient = np.empty_like(output_weights)
        output_gradient[:-1] = (activations.T @ residual) / self.count
        output_gradient[-1] = residual.mean()
        return hidden_gradient, output_gradient

    def update(self, initial, config, noise_multiplier):
        hidden_weights = initial.hidden_weights.copy()
        output_weights = initial.output_weights.copy()
        std = noise_multiplier * (2 * CLIP / self.count)
        for _ in range(LOCAL_STEPS):
            hidden_gradient, output_gradient = self.gradient(hidden_weights, output_weights, clipping=std > 0)
            if std:
                hidden_gradient += gaussian_noise(hidden_gradient.shape, std)
                output_gradient += gaussian_noise(output_gradient.shape, std)
            # The first hidden row and final output entry are biases.
            hidden_gradient[1:] += L2 * hidden_weights[1:]
            output_gradient[:-1] += L2 * output_weights[:-1]
            hidden_weights -= config.learning_rate * hidden_gradient
            output_weights -= config.learning_rate * output_gradient
        return MLP(hidden_weights, output_weights)


def fit_mlp(client_data, config, epsilon):
    """Use the same rounds, local steps, clipping bound and budgets as logistic FedAvg."""
    clients = [MLPClient(design, labels) for design, labels in client_data]
    counts = [client.count for client in clients]
    columns = clients[0].design.shape[1]
    initialization = np.random.default_rng(43)
    bound = np.sqrt(6 / (columns - 1 + config.width))
    hidden = initialization.uniform(-bound, bound, size=(columns, config.width))
    hidden[0] = 0
    output_bound = np.sqrt(6 / (config.width + 1))
    output = initialization.uniform(-output_bound, output_bound, size=config.width + 1)
    output[-1] = 0
    model = MLP(hidden, output)
    multiplier = 0 if epsilon is None else privacy(epsilon)["multiplier"]
    for _ in range(ROUNDS):
        local = [client.update(model, config, multiplier) for client in clients]
        model = MLP(
            np.average([fit.hidden_weights for fit in local], axis=0, weights=counts),
            np.average([fit.output_weights for fit in local], axis=0, weights=counts),
        )
    return model


def permutation_shap(model, profiles, background, groups, paths=32, seed=19):
    """Estimate grouped log-odds SHAP with shared forward and reverse paths."""
    rng = np.random.default_rng(seed)
    result = np.zeros((len(profiles), len(groups)))
    reference = 0.0
    for _ in range(paths):
        baseline = background[rng.integers(len(background))]
        start = baseline @ model.hidden_weights
        start_score = np.tanh(start) @ model.output_weights[:-1] + model.output_weights[-1]
        reference += start_score / paths
        # A group replacement changes each hidden preactivation by this amount.
        deltas = [
            (profiles[:, columns] - baseline[columns]) @ model.hidden_weights[columns]
            for columns in groups
        ]
        forward = rng.permutation(len(groups))
        for order in (forward, forward[::-1]):
            state = np.broadcast_to(start, (len(profiles), len(start))).copy()
            before = start_score
            for group in order:
                state += deltas[group]
                after = np.tanh(state) @ model.output_weights[:-1] + model.output_weights[-1]
                result[:, group] += after - before
                before = after
    return reference, result / (2 * paths)
