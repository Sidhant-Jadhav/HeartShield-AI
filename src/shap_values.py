"""Exact interventional SHAP for the fitted additive logistic model."""

import numpy as np

from data import GROUP_SLICES


def explain(design, weights, reference):
    """Return the reference logit and signed SHAP values by input group."""
    contributions = (design - reference) * weights
    grouped = np.column_stack([
        contributions[:, columns].sum(axis=1)
        for columns in GROUP_SLICES.values()
    ])
    reference_logit = float(reference @ weights)
    return reference_logit, grouped
