"""Estimate a held M30 nut's offset from the wrist camera."""
import json

import cv2
import numpy as np

from .arm import frames
from .vision import cyan, decode, wrist_camera

NOMINAL_DEPTH = .131
FEATURE_COUNT = 4


def held_nut_features(frame, joints):
    palm, rotation = frames(joints)[4:]
    projected = wrist_camera(joints).project(palm + NOMINAL_DEPTH * rotation[:, 2])
    x, y = np.rint(projected).astype(int) - 24
    window = frame[y:y + 49, x:x + 49]
    if window.shape[:2] != (49, 49):
        return None
    mask = cv2.morphologyEx(cyan(window).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    count, labels, boxes, centers = cv2.connectedComponentsWithStats(mask, 8)
    holes = []
    for index in range(1, count):
        left, top, width, height, area = boxes[index]
        delta = centers[index] + [x, y] - projected
        distance = np.linalg.norm(delta)
        if (left < 1 or top < 1 or left + width >= 48 or top + height >= 48
                or not 13 <= width <= 40 or not 7 <= height <= 36 or not 125 <= area <= 1000
                or distance > 14):
            continue
        rows = np.nonzero(labels == index)[0]
        holes.append((distance, np.array([*delta, height, np.var(rows, ddof=1)])))
    return min(holes, key=lambda hole: hole[0])[1] if holes else None


class HeldNutModel:
    def __init__(self, model):
        self.mean = np.asarray(model["mean"], dtype=float)
        self.scale = np.asarray(model["scale"], dtype=float)
        self.coefficients = np.asarray(model["coefficients"], dtype=float)
        if (model.get("version") != 1 or self.mean.shape != (FEATURE_COUNT,)
                or self.scale.shape != self.mean.shape or np.any(self.scale <= 0.)
                or self.coefficients.shape != (FEATURE_COUNT + 1, 2)
                or not all(np.isfinite(values).all() for values in (self.mean, self.scale, self.coefficients))):
            raise ValueError("invalid held nut model")

    @classmethod
    def load(cls, path):
        return cls(json.loads(path.read_text()))

    def predict_mm(self, features):
        return np.r_[1., (features - self.mean) / self.scale] @ self.coefficients

    def release_offset(self, obs):
        features = held_nut_features(decode(obs["images"]["wrist"]), np.asarray(obs["proprio"]["joint_pos"]))
        if features is None:
            return None
        offset = self.predict_mm(features)
        if np.linalg.norm(offset) >= 4.:
            return None
        # Apply half the estimate to leave room for the nut to settle on release.
        return offset * .0005
