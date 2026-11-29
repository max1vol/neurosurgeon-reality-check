"""Resolve ambiguous M30 grip angles from the measured wrist view."""

from math import atan2, pi

import cv2
import numpy as np

from .arm import frames, z_rotation
from .goal_vision import M30_POCKET_MODEL
from .held_nut import NOMINAL_DEPTH, held_nut_features
from .vision import cyan, decode, wrist_camera

THRESHOLDS = (78, 90, 102)
BRIGHT_THRESHOLDS = (84, 92, 102)
DIM_THRESHOLDS = (74, 80, 84)
PATCH_RADIUS = np.array([68, 60])
KERNEL = np.ones((3, 3), dtype=np.uint8)
ROWS, COLS = np.ogrid[-60:61, -68:69]
BORE = (COLS / 13.) ** 2 + (ROWS / 8.) ** 2 < 1.
REGION = (COLS / 62.) ** 2 + (ROWS / 53.) ** 2 <= 1.
DARK_OPENING = (COLS / 11.) ** 2 + (ROWS / 6.) ** 2 < 1.
METAL_AROUND_OPENING = ((COLS / 23.) ** 2 + (ROWS / 18.) ** 2 < 1.) & ~DARK_OPENING
SHIFTS = np.array([(x, y, z) for x in (-.003, -.0015, 0., .0015, .003)
                   for y in (-.003, -.0015, 0., .0015, .003) for z in (-.0014, 0., .0014)])
SHIFT_COST = .006 * (np.linalg.norm(SHIFTS, axis=1) / .003)
PHASE_OFFSETS = np.radians([-6., -3., 0., 3., 6.])


def silhouette_fits(patch, camera, center, low, opening, phase, limits):
    tone = np.mean(patch, axis=2)
    chroma = np.ptp(patch, axis=2)
    neutral = ~cyan(patch)
    observations = []
    for light, color in limits:
        material = (neutral & (chroma < color) & (tone > light)) | BORE
        closed = cv2.morphologyEx(material.astype(np.uint8), cv2.MORPH_CLOSE, KERNEL)
        observations.append(closed.astype(bool) & REGION)
    observations = np.asarray(observations)
    observed_area = np.count_nonzero(observations, axis=(1, 2))
    scores = np.full((2, len(limits)), -np.inf)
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

    return scores, angles


def cyan_bore_angle(scores, angles):
    margins = scores[1] - scores[0]
    if np.count_nonzero(np.abs(margins) >= .012) < 2 or np.any(margins * margins[0] <= 0.):
        return None
    winner = int(margins[0] > 0.)
    if np.min(scores[winner]) < .67:
        return None
    angle = float(np.median(angles[winner]))
    if not 10. <= abs(np.degrees(angle)) <= 27.:
        return None
    return angle



def bright_outline_angle(scores, angles, phase, *, minimum_margin=.012, minimum_similarity=.76):
    margins = scores[1] - scores[0]
    side = int(margins[0] > 0.)
    if np.min(margins * (1 if side else -1)) < minimum_margin or np.min(scores[side]) < minimum_similarity:
        return None
    fitted = np.degrees(angles[side])
    center = float(np.median(fitted))
    if (np.ptp(fitted) > 8. or not 10. <= abs(center) <= 27.
            or abs(np.degrees(phase) - abs(center)) > 5.):
        return None
    # The silhouette resolves the side. The measured grip span constrains the angle.
    return phase if side else -phase


def held_nut_yaw(obs, aperture):
    if not .384 < aperture < .3978:
        return None
    frame = decode(obs["images"]["wrist"])
    joints = np.asarray(obs["proprio"]["joint_pos"])
    cyan_bore = held_nut_features(frame, joints) is not None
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
    if not cyan_bore:
        tone = np.mean(patch, axis=2)
        contrast = np.percentile(tone[METAL_AROUND_OPENING], 75.) - np.percentile(tone[DARK_OPENING], 25.)
        if contrast < 35.:
            return None

    opening = atan2(tool[1, 1], tool[0, 1])
    # The projected span approaches the circumscribed diameter at a corner grasp.
    width_fraction = (aperture - .35734) / (.3989 - .35734)
    span = np.sqrt(3.) / 2.
    phase = pi / 6 - np.arccos(np.clip(span + width_fraction * (1. - span), 0., 1.))
    if cyan_bore:
        limits = [(threshold, 32) for threshold in THRESHOLDS]
        scores, angles = silhouette_fits(patch, camera, center, low, opening, phase, limits)
        angle = cyan_bore_angle(scores, angles)
        if angle is not None:
            return opening + angle

    limits = [(threshold, chroma) for threshold in BRIGHT_THRESHOLDS for chroma in (19, 32)]
    scores, angles = silhouette_fits(patch, camera, center, low, opening, phase, limits)
    angle = bright_outline_angle(scores, angles, phase)
    if angle is not None:
        return opening + angle
    if not cyan_bore and contrast >= 45. and .386 < aperture < .3965:
        # The bore can show the dark table rather than the cyan block.
        limits = [(threshold, chroma) for threshold in DIM_THRESHOLDS for chroma in (19, 32)]
        scores, angles = silhouette_fits(patch, camera, center, low, opening, phase, limits)
        if np.min(np.max(scores[:, :2], axis=0)) >= .83:
            angle = bright_outline_angle(scores, angles, phase, minimum_margin=.016, minimum_similarity=.742)
    return opening + angle if angle is not None else None
