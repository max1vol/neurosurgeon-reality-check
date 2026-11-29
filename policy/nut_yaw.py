"""Resolve ambiguous M30 grip angles from the measured wrist view."""

from math import atan2, pi

import cv2
import numpy as np

from .arm import frames, z_rotation
from .goal_vision import M30_POCKET_MODEL
from .held_nut import NOMINAL_DEPTH, held_nut_features
from .vision import cyan, decode, wrist_camera

THRESHOLDS = (78, 90, 102)
PATCH_RADIUS = np.array([68, 60])
KERNEL = np.ones((3, 3), dtype=np.uint8)
ROWS, COLS = np.ogrid[-60:61, -68:69]
BORE = (COLS / 13.) ** 2 + (ROWS / 8.) ** 2 < 1.
REGION = (COLS / 62.) ** 2 + (ROWS / 53.) ** 2 <= 1.
SHIFTS = np.array([(x, y, z) for x in (-.003, -.0015, 0., .0015, .003)
                   for y in (-.003, -.0015, 0., .0015, .003) for z in (-.0014, 0., .0014)])
SHIFT_COST = .006 * (np.linalg.norm(SHIFTS, axis=1) / .003)
PHASE_OFFSETS = np.radians([-6., -3., 0., 3., 6.])


def held_nut_yaw(obs, aperture):
    if not .384 < aperture < .3978:
        return None
    frame = decode(obs["images"]["wrist"])
    joints = np.asarray(obs["proprio"]["joint_pos"])
    if held_nut_features(frame, joints) is None:
        return None
    palm, tool = frames(joints)[4:]
    center = palm + NOMINAL_DEPTH * tool[:, 2]
    camera = wrist_camera(joints)
    pixel = np.rint(camera.project(center)).astype(int)
    low = pixel - PATCH_RADIUS
    high = pixel + PATCH_RADIUS + 1
    height, width = frame.shape[:2]
    if np.any(low < 0) or np.any(high > [width, height]):
        return None
    patch = frame[low[1]:high[1], low[0]:high[0]]
    tone = np.mean(patch, axis=2)
    neutral = ~cyan(patch) & (np.ptp(patch, axis=2) < 32)
    observations = []
    for threshold in THRESHOLDS:
        material = (neutral & (tone > threshold)) | BORE
        closed = cv2.morphologyEx(material.astype(np.uint8), cv2.MORPH_CLOSE, KERNEL)
        observations.append(closed.astype(bool) & REGION)
    observations = np.asarray(observations)
    observed_area = np.count_nonzero(observations, axis=(1, 2))

    opening = atan2(tool[1, 1], tool[0, 1])
    # The projected span approaches the circumscribed diameter at a corner grasp.
    width_fraction = (aperture - .35734) / (.3989 - .35734)
    span = np.sqrt(3.) / 2.
    phase = pi / 6 - np.arccos(np.clip(span + width_fraction * (1. - span), 0., 1.))
    scores = np.full((2, len(THRESHOLDS)), -np.inf)
    angles = np.zeros_like(scores)
    geometry = M30_POCKET_MODEL.geometry.vertices
    for row, sign in enumerate((-1., 1.)):
        options = np.clip(sign * phase + PHASE_OFFSETS, -pi / 6, pi / 6)
        for angle in options:
            points = geometry @ z_rotation(opening + angle).T + center
            offsets = points[None] + SHIFTS[:, None]
            pixels = camera.project(offsets.reshape(-1, 3)).reshape(len(SHIFTS), len(points), 2)
            for offsets, penalty in zip(pixels, SHIFT_COST):
                hull = cv2.convexHull((offsets - low).astype(np.float32))
                shape = np.zeros(patch.shape[:2], dtype=np.uint8)
                cv2.fillConvexPoly(shape, np.rint(hull).astype(np.int32), 1)
                expected = shape.astype(bool) & REGION
                shared = np.count_nonzero(observations & expected, axis=(1, 2))
                union = observed_area + np.count_nonzero(expected) - shared
                fit = shared / np.maximum(union, 1) - penalty
                improved = fit > scores[row]
                scores[row, improved] = fit[improved]
                angles[row, improved] = angle

    margins = scores[1] - scores[0]
    if np.count_nonzero(np.abs(margins) >= .012) < 2 or np.any(margins * margins[0] <= 0.):
        return None
    winner = int(margins[0] > 0.)
    if np.min(scores[winner]) < .67:
        return None
    angle = float(np.median(angles[winner]))
    if not 10. <= abs(np.degrees(angle)) <= 27.:
        return None
    return opening + angle
