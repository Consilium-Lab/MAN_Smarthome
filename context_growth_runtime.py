#!/usr/bin/env python3
"""Runtime for the expandable Context neural network."""

from pathlib import Path
import numpy as np
from scipy.special import expit


class ContextGraph:

    def __init__(self, filename):

        self.path = Path(filename)

        with np.load(self.path, allow_pickle=False) as data:
            self.g = {
                key: data[key].copy()
                for key in data.files
            }

        g = self.g

        if g["format_version"].item() != "context_growth_g1":
            raise ValueError("Unsupported graph format")

        self.feature_names = g["feature_names"].tolist()

        self.idx = {
            name: i
            for i, name in enumerate(self.feature_names)
        }

        shapes = {
            "mean": (24,),
            "scale": (24,),
            "W1": (24, 16),
            "b1": (16,),
            "W2": (16, 8),
            "b2": (8,),
            "W_out": (9, 2),
            "b_out": (2,),
            "light_gate": (3,)
        }

        for key, shape in shapes.items():

            if g[key].shape != shape:
                raise ValueError(
                    f"Invalid shape: {key}"
                )

            if not np.isfinite(g[key]).all():
                raise ValueError(
                    f"Invalid parameters: {key}"
                )

        if len(self.idx) != 24:
            raise ValueError("Invalid feature schema")

        if np.any(g["scale"] <= 0):
            raise ValueError("Invalid scaler")

        self.light_scale = float(g["light_scale"])

        if not np.isfinite(self.light_scale) or self.light_scale <= 0:
            raise ValueError("Invalid light scale")

        if np.any(g["W_out"][:8, 1] != 0):
            raise ValueError("Invalid structural connections")

        if g["W_out"][8, 0] != 0:
            raise ValueError("Invalid structural connections")

        if int(g["parameter_count"]) != 547:
            raise ValueError("Unexpected parameter count")

        self.parameter_count = 547

        self.classes_ = np.asarray([0, 1])

        # Prevent accidental modification during inference.
        for array in g.values():
            array.setflags(write=False)

    def forward(self, X):

        X = np.asarray(X, dtype=float)

        if X.ndim == 1:
            X = X.reshape(1, -1)

        if X.ndim != 2 or X.shape[1] != 24:
            raise ValueError("Expected 24 input features")

        if not np.isfinite(X).all():
            raise ValueError("Nonfinite input features")

        g = self.g
        idx = self.idx

        # Original input normalization.
        Z = (X - g["mean"]) / g["scale"]

        # Original frozen hidden layers.
        H1 = np.maximum(
            Z @ g["W1"] + g["b1"], 0
        )

        H2 = np.maximum(
            H1 @ g["W2"] + g["b2"], 0
        )

        # Additional internal activation.
        gate = g["light_gate"]

        active = (
            (X[:, idx["source_type"]] == gate[0])
            & (X[:, idx["scenario_id"]] == gate[1])
            & (X[:, idx["sensor_present"]] == gate[2])
        )

        extra = np.zeros(len(X))

        extra[active] = np.arcsinh(
            X[active, idx["sensor_value"]]
            / self.light_scale
        )

        # One expanded internal representation.
        H = np.column_stack([H2, extra])

        # One expanded output layer.
        logits = H @ g["W_out"] + g["b_out"]

        if not np.isfinite(logits).all():
            raise ValueError("Nonfinite network output")

        base_logits = logits[:, 0].copy()

        # Deactivate the new branch outside its domain.
        logits[~active, 1] = -np.inf

        final_logits = np.max(logits, axis=1)

        base_score = expit(base_logits)
        branch_score = expit(logits[:, 1])
        final_score = expit(final_logits)

        return {
            "base_score": base_score,
            "branch_score": branch_score,
            "final_score": final_score,
            "base_prediction":
                (base_logits > 0).astype(int),
            "branch_prediction":
                (logits[:, 1] > 0).astype(int),
            "prediction":
                (final_logits > 0).astype(int),
            "branch_active": active
        }

    def predict(self, X):
        return self.forward(X)["prediction"]

    def anomaly_score(self, X):
        return self.forward(X)["final_score"]
