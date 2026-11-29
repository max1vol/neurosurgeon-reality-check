"""An optional learned choice among bounded nut release adjustments."""
import json
from math import cos, sin

import numpy as np

from .arm import frames

RELEASE_ADJUSTMENTS = (
    (0., 0., 0.),
    (.001, -.00055, 0.),
    (.0007, -.00035, -.005),
    (-.001, .00055, 0.),
)
FEATURE_COUNT = 10


def release_features(q, destination, seat_yaw, depth, aperture):
    rotation = frames(q)[5]
    return np.array([
        *destination[:2], sin(seat_yaw), cos(seat_yaw),
        *rotation[:2, 1], *rotation[:2, 2], depth, aperture,
    ])


class ReleaseModel:
    def __init__(self, checkpoint):
        self.mean = np.asarray(checkpoint["mean"], dtype=float)
        self.scale = np.asarray(checkpoint["scale"], dtype=float)
        self.coefficients = np.asarray(checkpoint["coefficients"], dtype=float)
        self.minimum_gain = float(checkpoint["minimum_gain"])
        if (checkpoint.get("version") != 1
                or not np.array_equal(checkpoint.get("adjustments_m"), RELEASE_ADJUSTMENTS)
                or self.mean.shape != (FEATURE_COUNT,) or self.scale.shape != self.mean.shape
                or self.coefficients.shape != (FEATURE_COUNT + 1, len(RELEASE_ADJUSTMENTS) - 1)
                or np.any(self.scale <= 0.) or not 0. <= self.minimum_gain <= 5.
                or not all(np.isfinite(v).all() for v in (self.mean, self.scale, self.coefficients))):
            raise ValueError("invalid nut release model")

    @classmethod
    def load(cls, path):
        return cls(json.loads(path.read_text()))

    def select(self, features):
        normalized = (features - self.mean) / self.scale
        if not np.isfinite(normalized).all() or np.max(np.abs(normalized)) > 4.:
            return 0
        gains = np.r_[1., normalized] @ self.coefficients
        best = int(np.argmax(gains))
        return best + 1 if gains[best] >= self.minimum_gain else 0



class M16DescentModel:
    """Predict when the slower terminal descent improves an observed direct placement."""

    def __init__(self, checkpoint):
        self.mean = np.asarray(checkpoint["mean"], dtype=float)
        self.scale = np.asarray(checkpoint["scale"], dtype=float)
        self.coefficients = np.asarray(checkpoint["coefficients"], dtype=float)
        self.minimum_gain = float(checkpoint["minimum_gain"])
        if (checkpoint.get("version") != 1 or self.mean.shape != (10,)
                or self.scale.shape != self.mean.shape or self.coefficients.shape != (11,)
                or np.any(self.scale <= 0.) or not 0. < self.minimum_gain <= 15.
                or not all(np.isfinite(v).all() for v in (self.mean, self.scale, self.coefficients))):
            raise ValueError("invalid M16 descent checkpoint")

    @classmethod
    def load(cls, path):
        return cls(json.loads(path.read_text()))

    def prefer_slow_descent(self, q, fixture, source):
        yaw = fixture[2]
        x_axis = np.array([np.cos(yaw), np.sin(yaw)])
        y_axis = np.array([-x_axis[1], x_axis[0]])
        offset = source.center[:2] - fixture[:2]
        jaw = frames(q)[5][:2, 1]
        features = np.array([*x_axis, offset @ x_axis, offset @ y_axis, source.rotation[2, 0],
                             source.error, jaw @ x_axis, jaw @ y_axis, q[2], q[4]])
        normalized = (features - self.mean) / self.scale
        if not np.isfinite(normalized).all() or np.max(np.abs(normalized)) > 3.:
            return False
        return bool(np.r_[1., normalized] @ self.coefficients >= self.minimum_gain)
