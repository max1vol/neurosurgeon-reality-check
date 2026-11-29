"""Apply a calibrated M16 bore offset when two RGB views expose its rim."""
import json

import cv2
import numpy as np
from scipy.ndimage import map_coordinates

from .arm import TABLE
from .fixture_vision import ring
from .goal_vision import M16_BORE_MODEL, observed_scene
from .vision import cyan, decode, fixture_transform, wrist_camera

AZIMUTH = ring(1., 64)
RIM_BAND = np.stack([np.column_stack((r * AZIMUTH, np.zeros(len(AZIMUTH)))) for r in (.0165, .0179)])
GRID = np.array([(x, y) for x in np.arange(-3.5, 3.51, .35) for y in np.arange(-3.5, 3.51, .35)])
SHIFTS = np.column_stack((.001 * GRID, np.zeros(len(GRID))))
OFFSET_PENALTY = .10 * np.linalg.norm(GRID, axis=1)
HEAD_FACE = TABLE + .115 - (.018 - .024 / np.sqrt(3.)) + .010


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


def parked_goal_head_offset(obs, center):
    """Measure the seated head in the goal wrist image, in millimetres."""
    camera = wrist_camera()
    current, goal = (decode(obs[view]["wrist"]) for view in ("images", "goal"))
    x, y = np.rint(camera.project(np.r_[center[:2], HEAD_FACE])).astype(int)
    lo, hi = np.array([x - 19, y - 19]), np.array([x + 20, y + 20])
    if np.any(lo < 0) or np.any(hi > [current.shape[1], current.shape[0]]):
        return None
    patch = np.s_[lo[1]:hi[1], lo[0]:hi[0]]
    brightening = goal[patch][:, :, 2].astype(np.int16) - current[patch][:, :, 2]
    u, v = np.meshgrid(np.arange(lo[0], hi[0]), np.arange(lo[1], hi[1]))
    pixels = np.column_stack((u.ravel(), v.ravel()))
    world = camera.on_plane(pixels, HEAD_FACE)[:, :2].reshape((*u.shape, 2))
    supported = (~cyan(goal[patch]) & (np.linalg.norm(world - center[:2], axis=-1) < .019))
    readings = []
    for threshold in (32, 52):
        mask = supported & (brightening > threshold)
        count, _, stats, centroids = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
        if count < 2:
            return None
        component = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
        area = stats[component, cv2.CC_STAT_AREA]
        if not 15 < area < 400 or area < .72 * np.count_nonzero(mask):
            return None
        point = camera.on_plane((centroids[component] + lo)[None], HEAD_FACE)[0]
        readings.append(1000. * (point[:2] - center[:2]))
    if np.linalg.norm(readings[0] - readings[1]) > .65:
        return None
    return np.mean(readings, axis=0)


class M16RimCalibration:
    def __init__(self, model):
        residual = np.asarray(model["mean_residual_mm"], dtype=float)
        if (model.get("version") != 1 or residual.shape != (2,)
                or not np.isfinite(residual).all() or not .25 < np.linalg.norm(residual) < 2.):
            raise ValueError("invalid M16 rim calibration")
        self.offset = .00075 * residual
        self.goal_head_bias = None
        if "mean_goal_head_bias_mm" in model:
            bias = np.asarray(model["mean_goal_head_bias_mm"], dtype=float)
            if bias.shape != (2,) or not np.isfinite(bias).all() or np.linalg.norm(bias) >= 2.:
                raise ValueError("invalid goal-head calibration")
            self.goal_head_bias = bias

    @classmethod
    def load(cls, path):
        return cls(json.loads(path.read_text()))

    def release_offset(self, obs):
        center = visible_bore_center(obs)
        if center is None:
            return None
        if self.goal_head_bias is not None:
            observed = parked_goal_head_offset(obs, center)
            if observed is not None and np.linalg.norm(observed - self.goal_head_bias) <= .25:
                return None
        return self.offset
