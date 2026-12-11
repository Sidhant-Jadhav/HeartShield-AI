"""Federated histogram forests and boosted trees with optional client-side DP."""

from dataclasses import dataclass
from itertools import combinations
from math import comb, sqrt
import os

import numpy as np

from model import sigmoid
from privacy import calibrate_gaussian


BIN_COUNT = 8
TREE_DEPTH = 3
TREE_COUNT = 24
BOOST_RATE = 0.25
MAX_NODES = 2 ** (TREE_DEPTH + 1) - 1


def bin_design(design):
    """Use fixed, public bin edges on the study's centered encodings."""
    return np.clip(((design[:, 1:] + 0.5) * BIN_COUNT).astype(np.int16), 0, BIN_COUNT - 1)


def gaussian_noise(shape, standard_deviation):
    """Draw simulated Gaussian noise using operating-system randomness."""
    count = int(np.prod(shape))
    pair_count = (count + 1) // 2
    random_bits = np.frombuffer(os.urandom(16 * pair_count), dtype=np.uint64).reshape(2, pair_count)
    uniform = 1 - (random_bits >> 11) * 2.0 ** -53
    radius = standard_deviation * np.sqrt(-2 * np.log(uniform[0]))
    angle = 2 * np.pi * uniform[1]
    return np.concatenate((radius * np.cos(angle), radius * np.sin(angle)))[:count].reshape(shape)


@dataclass
class Tree:
    splits: dict
    leaves: dict

    def predict(self, features):
        nodes = np.zeros(len(features), dtype=np.int16)
        advance(nodes, features, self.splits)
        return np.array([self.leaves.get(node, 0.0) for node in range(MAX_NODES)])[nodes]


def advance(nodes, features, splits):
    """Apply published split rules in parent-before-child order."""
    for node, (column, edge) in splits.items():
        rows = np.flatnonzero(nodes == node)
        nodes[rows] = 2 * node + 1 + (features[rows, column] > edge)


class HistogramClient:
    """Hold rows locally and release only clipped, optionally noisy statistics."""

    def __init__(self, features, labels, seed):
        self.features = features
        self.labels = labels
        self.sampling = np.random.default_rng(seed)
        self.scores = np.zeros(len(labels))
        self.nodes = np.zeros(len(labels), dtype=np.int16)

    def start_tree(self, forest):
        self.nodes.fill(0)
        self.sample = self.sampling.random(len(self.labels)) < 0.8 if forest else np.ones(len(self.labels), bool)
        if forest:
            gradient = self.labels - 0.5
            mass = np.ones(len(self.labels))
        else:
            chance = sigmoid(self.scores)
            gradient = self.labels - chance
            mass = chance * (1 - chance)
        divisor = np.maximum(1, np.hypot(gradient, mass))
        self.gradient = gradient / divisor
        self.mass = mass / divisor

    def histogram(self, columns, active, multiplier):
        rows = np.flatnonzero(self.sample & np.isin(self.nodes, active))
        nodes = self.nodes[rows] * BIN_COUNT
        shape = (len(columns), MAX_NODES, BIN_COUNT, 2)
        statistics = np.empty(shape)
        for index, column in enumerate(columns):
            cells = nodes + self.features[rows, column]
            for stat_index, weights in enumerate((self.gradient, self.mass)):
                sums = np.bincount(cells, weights[rows], minlength=MAX_NODES * BIN_COUNT)
                statistics[index, :, :, stat_index] = sums.reshape(MAX_NODES, BIN_COUNT)
        if multiplier:
            # A record writes a norm-at-most-one pair to one cell per column.
            statistics += gaussian_noise(shape, 2 * sqrt(len(columns)) * multiplier)
        return statistics

    def leaf_totals(self, multiplier):
        rows = self.sample
        stats = np.column_stack([
            np.bincount(self.nodes[rows], weights[rows], minlength=MAX_NODES)
            for weights in (self.gradient, self.mass)
        ])
        if multiplier:
            stats += gaussian_noise(stats.shape, 2 * multiplier)
        return stats


def best_level_splits(histograms, columns, active, min_mass):
    """Find positive-gain splits with enough estimated mass on both sides."""
    cumulative = np.cumsum(histograms, axis=2)
    left = cumulative[:, :, :-1]
    right = cumulative[:, :, -1:] - left
    total = cumulative[:, :, -1:]

    def score(stats):
        return stats[..., 0] ** 2 / (np.maximum(0, stats[..., 1]) + 4)

    gain = score(left) + score(right) - score(total)
    gain[(left[..., 1] < min_mass) | (right[..., 1] < min_mass)] = -np.inf
    rules = {}
    for node in active:
        index, edge = np.unravel_index(np.argmax(gain[:, node]), gain[:, node].shape)
        if gain[index, node, edge] > 0:
            rules[node] = (int(columns[index]), int(edge))
    return rules


@dataclass
class Ensemble:
    forest: bool
    trees: list

    @property
    def scale(self):
        return 1 / len(self.trees) if self.forest else BOOST_RATE

    def raw(self, features):
        return self.scale * sum(tree.predict(features) for tree in self.trees)

    def predict(self, features):
        raw = self.raw(features)
        return raw if self.forest else sigmoid(raw)


def fit_trees(client_data, algorithm, epsilon, seed):
    """Train shared histogram trees by aggregating client statistics.

    The privacy unit is one replacement within a fixed client's records. Split
    histograms at a level are one release, even when that level has many nodes.
    Each private fit also makes one leaf-statistics release per tree.
    """
    if algorithm not in {"forest", "boosting"}:
        raise ValueError(f"Unsupported tree algorithm: {algorithm}")
    forest = algorithm == "forest"
    releases = TREE_COUNT * (TREE_DEPTH + 1)
    multiplier = 0 if epsilon is None else calibrate_gaussian(epsilon, releases)["multiplier"]
    sampling = np.random.default_rng(seed)
    clients = [
        HistogramClient(features, labels, seed + index + 1)
        for index, (features, labels) in enumerate(client_data)
    ]
    column_count = client_data[0][0].shape[1]
    candidates = 5 if forest else 8
    split_noise = 2 * multiplier * sqrt(candidates * len(clients))
    leaf_noise = 2 * multiplier * sqrt(len(clients))
    min_mass = 28 + split_noise * sqrt(BIN_COUNT / 2)
    trees = []
    for _ in range(TREE_COUNT):
        for client in clients:
            client.start_tree(forest)
        active = [0]
        terminal = []
        splits = {}
        for _ in range(TREE_DEPTH):
            columns = np.sort(sampling.choice(column_count, candidates, replace=False))
            total = sum(client.histogram(columns, active, multiplier) for client in clients)
            rules = best_level_splits(total, columns, active, min_mass)
            terminal.extend(node for node in active if node not in rules)
            if not rules:
                active = []
                break
            splits.update(rules)
            active = [2 * node + child for node in rules for child in (1, 2)]
            for client in clients:
                advance(client.nodes, client.features, rules)
        terminal.extend(active)
        summed = sum(client.leaf_totals(multiplier) for client in clients)
        gradient, mass = summed.T
        update = gradient / (np.maximum(0, mass) + 12 + 2 * leaf_noise)
        values = np.clip(0.5 + update, 0, 1) if forest else np.clip(update, -2, 2)
        trees.append(Tree(splits, {node: float(values[node]) for node in terminal}))
        if not forest:
            for client in clients:
                client.scores += BOOST_RATE * values[client.nodes]
    return Ensemble(forest, trees)


def leaf_paths(tree, node=0, path=()):
    if node in tree.leaves:
        yield tree.leaves[node], path
        return
    column, edge = tree.splits[node]
    for child, left in ((1, True), (2, False)):
        yield from leaf_paths(tree, 2 * node + child, path + ((column, edge, left),))


def grouped_tree_shap(ensemble, profiles, background, column_groups, group_count):
    """Exact interventional SHAP for groups on each tree ensemble's raw score."""
    attributions = np.zeros((len(profiles), group_count))
    reference = 0.0
    for tree in ensemble.trees:
        for leaf_value, path in leaf_paths(tree):
            value = ensemble.scale * leaf_value
            profile_conditions = {}
            background_conditions = {}
            for column, edge, left in path:
                group = column_groups[column]
                profile_conditions[group] = profile_conditions.get(group, True) & ((profiles[:, column] <= edge) == left)
                background_conditions[group] = background_conditions.get(group, True) & ((background[:, column] <= edge) == left)
            groups = tuple(profile_conditions)
            size = len(groups)
            coalitions = {}
            # A leaf game only depends on groups on its path. Average each
            # remaining path condition jointly over the empirical background.
            for count in range(size + 1):
                for included in combinations(groups, count):
                    profile_matches = np.logical_and.reduce([profile_conditions[g] for g in included], axis=0) if included else 1
                    excluded = [background_conditions[g] for g in groups if g not in included]
                    frequency = np.logical_and.reduce(excluded, axis=0).mean() if excluded else 1
                    coalitions[frozenset(included)] = value * frequency * profile_matches
            reference += coalitions[frozenset()]
            for group in groups:
                for included, without in coalitions.items():
                    if group not in included:
                        weight = 1 / (size * comb(size - 1, len(included)))
                        attributions[:, group] += weight * (coalitions[included | {group}] - without)
    return reference, attributions
