"""Apply a calibrated M16 bore offset when two RGB views expose its rim."""
import json

import numpy as np
from scipy.ndimage import map_coordinates

from .arm import TABLE
from .fixture_vision import ring
from .goal_vision import M16_BORE_MODEL, observed_scene
from .vision import fixture_transform

AZIMUTH = ring(1., 64)
RIM_BAND = np.stack([np.column_stack((r * AZIMUTH, np.zeros(len(AZIMUTH)))) for r in (.0165, .0179)])
GRID = np.array([(x, y) for x in np.arange(-3.5, 3.51, .35) for y in np.arange(-3.5, 3.51, .35)])
SHIFTS = np.column_stack((.001 * GRID, np.zeros(len(GRID))))
OFFSET_PENALTY = .10 * np.linalg.norm(GRID, axis=1)


def rim_visible(camera, frame, center):
    pixels = camera.project(center + SHIFTS[:, None, None] + RIM_BAND[None])
    low, high = np.min(pixels, axis=(0, 1, 2)), np.max(pixels, axis=(0, 1, 2))
    height, width = frame.shape[:2]
    if np.any(low < 2) or np.any(high > [width - 3, height - 3]):
        return False
    blue, green, red = frame.astype(float).transpose(2, 0, 1)
    color = .45 * green + .45 * blue - .25 * red
    luminance = (blue + green + red) / 3
    coords = pixels[..., ::-1].reshape(-1, 2).T
    chroma = map_coordinates(color, coords, order=1).reshape(pixels.shape[:-1])
    light = map_coordinates(luminance, coords, order=1).reshape(pixels.shape[:-1])
    # The cyan area just outside the projected edge should be brighter than the chamfer.
    support = np.clip(chroma[:, 1] - chroma[:, 0], 0., 40.) * (chroma[:, 1] > 60) * (light[:, 1] - light[:, 0] > -6.)
    scores = np.mean(support, axis=1) - OFFSET_PENALTY
    best = int(np.argmax(scores))
    return scores[best] >= 6. and np.mean(support[best] >= 7.) >= .25


def visible_bore_center(obs):
    fixture, views = observed_scene(obs)
    if fixture is None or len(views) != 3:
        return None
    center = fixture_transform(np.r_[M16_BORE_MODEL.center, TABLE + .115], fixture)
    if all(rim_visible(camera, frame, center) for camera, frame, _ in (views[0], views[2])):
        return center
    return None


class M16RimCalibration:
    def __init__(self, model):
        residual = np.asarray(model["mean_residual_mm"], dtype=float)
        if (model.get("version") != 1 or residual.shape != (2,)
                or not np.isfinite(residual).all() or not .25 < np.linalg.norm(residual) < 2.):
            raise ValueError("invalid M16 rim calibration")
        self.offset = .00075 * residual

    @classmethod
    def load(cls, path):
        return cls(json.loads(path.read_text()))

    def release_offset(self, obs):
        return self.offset if visible_bore_center(obs) is not None else None
