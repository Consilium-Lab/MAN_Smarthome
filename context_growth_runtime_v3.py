#!/usr/bin/env python3
"""Expandable Context graph, experimental runtime v3."""

import numpy as np
from scipy.special import expit


class ContextGraphV3:

    def __init__(self, graph):

        self.g = {
            key: np.asarray(value).copy()
            for key, value in graph.items()
        }

        g = self.g

        if g["format_version"].item() != "context_growth_v3":
            raise ValueError("Unsupported graph format")

        self.feature_names = g["feature_names"].tolist()
        self.idx = {
            name: i
            for i, name in enumerate(self.feature_names)
        }

        self.k = len(g["branch_ids"])

        if len(self.idx) != 24:
            raise ValueError("Invalid feature schema")

        if len(set(g["branch_ids"].tolist())) != self.k:
            raise ValueError("Duplicate branch IDs")

        shapes = {
            "mean": (24,),
            "scale": (24,),
            "W1": (24, 16),
            "b1": (16,),
            "W2": (16, 8),
            "b2": (8,),
            "W_out": (8 + self.k, 1 + self.k),
            "b_out": (1 + self.k,),
            "branch_features": (self.k,),
            "branch_scales": (self.k,),
            "branch_transforms": (self.k,),
            "branch_gates": (self.k, 3),
            "branch_enabled": (self.k,)
        }

        for name, shape in shapes.items():
            if g[name].shape != shape:
                raise ValueError(f"Invalid shape: {name}")

            if g[name].dtype.kind in "fiub":
                if not np.isfinite(g[name]).all():
                    raise ValueError(f"Nonfinite: {name}")

        if np.any(g["scale"] <= 0):
            raise ValueError("Invalid input scaler")

        if np.any(g["branch_scales"] <= 0):
            raise ValueError("Invalid branch scale")

        if g["branch_features"].dtype.kind not in "iu":
            raise ValueError("Invalid feature indices")

        if not np.all(
            (g["branch_features"] >= 0)
            & (g["branch_features"] < 24)
        ):
            raise ValueError("Invalid feature indices")

        if not np.isin(
            g["branch_transforms"],
            ["identity", "asinh", "anchor_distance"]
        ).all():
            raise ValueError("Unsupported transformation")

        if g["branch_enabled"].dtype.kind != "b":
            raise ValueError("Invalid activation flags")

        gates = g["branch_gates"]

        if not (
            np.all(gates[:, 0] == 1)
            and gates.dtype.kind in "iu"
            and np.isin(
                gates[:, 1],
                [4, 8, 12, 16, 20, 24, 28]
            ).all()
            and np.all(gates[:, 2] == 1)
        ):
            raise ValueError("Invalid Context gate")

        anchors = g["anchor_values"]
        offsets = g["anchor_offsets"]

        if anchors.ndim != 1 or not np.isfinite(anchors).all():
            raise ValueError("Invalid anchors")

        if (
            offsets.shape != (self.k + 1,)
            or offsets.dtype.kind not in "iu"
            or offsets[0] != 0
            or offsets[-1] != len(anchors)
            or np.any(np.diff(offsets) < 0)
        ):
            raise ValueError("Invalid anchor offsets")

        for j in range(self.k):
            a = anchors[offsets[j]:offsets[j+1]]

            if g["branch_transforms"][j] == "anchor_distance":
                if len(a) == 0 or len(np.unique(a)) != len(a):
                    raise ValueError("Invalid branch anchors")
            elif len(a) != 0:
                raise ValueError("Unexpected branch anchors")

        allowed = np.zeros(
            g["W_out"].shape,
            dtype=bool
        )

        allowed[:8, 0] = True

        for j in range(self.k):
            allowed[8 + j, 1 + j] = True

        if np.any(g["W_out"][~allowed] != 0):
            raise ValueError("Invalid structural connections")

        self.parameter_count = 545 + 2 * self.k

        if int(g["parameter_count"]) != self.parameter_count:
            raise ValueError("Invalid parameter count")

        for array in g.values():
            array.setflags(write=False)

    @classmethod
    def load(cls, path):

        with np.load(path, allow_pickle=False) as data:
            return cls({
                key: data[key]
                for key in data.files
            })

    @classmethod
    def migrate_v2(cls, old):

        from context_growth_runtime_v2 import ContextGraphV2

        parent = ContextGraphV2(old)

        g = {
            key: value.copy()
            for key, value in parent.g.items()
        }

        g["format_version"] = np.asarray("context_growth_v3")

        gates = g["branch_gates"].astype(int)

        # Convert scenario ID to scenario bitmask.
        gates[:, 1] = 1 << gates[:, 1]

        g["branch_gates"] = gates

        g["anchor_values"] = np.asarray([], dtype=float)

        g["anchor_offsets"] = np.zeros(
            parent.k + 1, dtype=int
        )

        return cls(g)

    def forward(self, X):

        X = np.asarray(X, dtype=float)

        if X.ndim == 1:
            X = X.reshape(1, -1)

        if X.ndim != 2 or X.shape[1] != 24:
            raise ValueError("Expected 24 input features")

        if not np.isfinite(X).all():
            raise ValueError("Nonfinite input")

        g = self.g
        idx = self.idx

        Z = (X - g["mean"]) / g["scale"]

        H1 = np.maximum(
            Z @ g["W1"] + g["b1"], 0
        )

        H2 = np.maximum(
            H1 @ g["W2"] + g["b2"], 0
        )

        extra = np.zeros((len(X), self.k))
        active = np.zeros(
            (len(X), self.k),
            dtype=bool
        )

        for j in range(self.k):

            if not g["branch_enabled"][j]:
                continue

            gate = g["branch_gates"][j]

            mask = (
                (X[:, idx["source_type"]] == gate[0])
                & np.isin(
                    X[:, idx["scenario_id"]],
                    [
                        sid for sid in (2, 3, 4)
                        if int(gate[1]) & (1 << sid)
                    ]
                )
                & (X[:, idx["sensor_present"]] == gate[2])
            )

            active[:, j] = mask

            feature = g["branch_features"][j]

            values = (
                X[mask, feature]
                / g["branch_scales"][j]
            )

            mode = g["branch_transforms"][j]

            if mode == "asinh":
                values = np.arcsinh(values)

            elif mode == "anchor_distance":

                offsets = g["anchor_offsets"]

                anchors = g["anchor_values"][
                    offsets[j]:offsets[j+1]
                ]

                raw = X[mask, feature]

                distance = np.min(
                    np.abs(
                        raw[:, None] - anchors[None, :]
                    ),
                    axis=1
                )

                values = np.arcsinh(
                    distance / g["branch_scales"][j]
                )

            extra[mask, j] = values

        # Shared expanded activation vector.
        H = np.column_stack([H2, extra])

        # Shared expanded output matrix.
        logits = H @ g["W_out"] + g["b_out"]

        if not np.isfinite(logits).all():
            raise ValueError("Nonfinite output")

        base_logits = logits[:, 0].copy()

        branches = logits[:, 1:]
        branches[~active] = -np.inf

        final_logits = np.max(logits, axis=1)

        return {
            "base_score": expit(base_logits),
            "branch_scores": expit(branches),
            "branch_active": active,
            "final_score": expit(final_logits),
            "prediction":
                (final_logits > 0).astype(int)
        }

    def append_branch(
        self,
        branch_id,
        feature_name,
        weight,
        bias,
        scale,
        transform,
        gate,
        enabled=False,
        anchors=()
    ):

        # Never modify the parent network.
        g = {
            key: value.copy()
            for key, value in self.g.items()
        }

        old_w = g["W_out"]
        old_b = g["b_out"]

        rows, cols = old_w.shape

        new_w = np.zeros((rows + 1, cols + 1))
        new_b = np.zeros(cols + 1)

        new_w[:rows, :cols] = old_w
        new_b[:cols] = old_b

        new_w[rows, cols] = weight
        new_b[cols] = bias

        g["W_out"] = new_w
        g["b_out"] = new_b

        g["branch_ids"] = np.append(
            g["branch_ids"], branch_id
        )

        g["branch_features"] = np.append(
            g["branch_features"],
            self.idx[feature_name]
        )

        g["branch_scales"] = np.append(
            g["branch_scales"], scale
        )

        g["branch_transforms"] = np.append(
            g["branch_transforms"], transform
        )

        g["branch_gates"] = np.vstack([
            g["branch_gates"], gate
        ])

        g["branch_enabled"] = np.append(
            g["branch_enabled"], bool(enabled)
        )

        anchors = np.asarray(anchors, dtype=float)

        if anchors.ndim != 1:
            raise ValueError("Expected 1D anchors")

        g["anchor_values"] = np.concatenate([
            g["anchor_values"], anchors
        ])

        g["anchor_offsets"] = np.append(
            g["anchor_offsets"],
            len(g["anchor_values"])
        )

        g["parameter_count"] = np.asarray(
            self.parameter_count + 2
        )

        return ContextGraphV3(g)

    def save(self, path):

        with open(path, "xb") as f:
            np.savez_compressed(f, **self.g)
