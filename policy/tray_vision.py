"""Find a released bolt resting on the tray lip from parked RGB views."""
import cv2
import numpy as np
from scipy import ndimage

from .arm import TABLE, z_rotation
from .fixture_vision import left_camera
from .vision import Part, calibrate, cyan, decode, fixture_transform, flat_parts, mask_at, wrist_camera

TRAY_GRID = np.stack(np.meshgrid(np.arange(-.17, -.026, .004), np.arange(-.15, .151, .004),
                                 np.arange(TABLE + .013, TABLE + .091, .004), indexing="ij"), axis=-1)
ADJACENT = np.ones((3, 3, 3), dtype=bool)
TRAY_HALF = np.array([.0475, .111])


def released_part_mask(frame, background):
    delta = frame.astype(np.int16) - background
    contrast = np.max(np.abs(delta), axis=2)
    changed = (contrast > 27) & (np.mean(delta, axis=2) > 9)
    # Gray hardware can replace cyan pixels without being brighter than the tray.
    changed |= cyan(background) & (contrast > 35)
    kernel = np.ones((3, 3), np.uint8)
    opened = cv2.morphologyEx((changed & ~cyan(frame)).astype(np.uint8), cv2.MORPH_OPEN, kernel)
    closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel)
    return cv2.dilate(closed, kernel, iterations=1).astype(bool)


def locate_perched_bolt(obs, backgrounds, tray_center):
    goals = {name: decode(obs["goal"][name]) for name in ("wrist", "right", "left")}
    calibration = calibrate(goals["wrist"], goals["right"])
    if calibration is None:
        return None, None
    fixture, _, right = calibration
    wrist = wrist_camera(np.asarray(obs["proprio"]["joint_pos"]))
    left = left_camera(right.focal, fixture, goals["left"])
    grid = fixture_transform(TRAY_GRID, fixture)
    world_to_tray = z_rotation(fixture[2])[:2, :2]
    votes = np.zeros(grid.shape[:-1], dtype=np.uint8)
    for name, camera in zip(("wrist", "right", "left"), (wrist, right, left)):
        mask = released_part_mask(decode(obs["images"][name]), decode(backgrounds[name]))
        votes += mask_at(mask, camera.project(grid))

    for minimum in (3, 2):
        labels, count = ndimage.label(votes >= minimum, structure=ADJACENT)
        sizes = np.bincount(labels.ravel(), minlength=count + 1)
        order = np.argsort(sizes[1:])[::-1] + 1
        for idx in order[:3]:
            cloud = grid[labels == idx]
            if len(cloud) < 90:
                break
            center = np.mean(cloud, axis=0)
            _, vectors = np.linalg.eigh(np.cov(cloud, rowvar=False))
            axis, normal = vectors[:, -1], vectors[:, -2]
            span = np.ptp(np.percentile((cloud - center) @ axis, [2, 98]))
            width = np.ptp(np.percentile((cloud - center) @ normal, [2, 98]))
            if not (.060 < span < .160 and width < .075 and abs(axis[2]) < .40):
                continue
            offset = (center[:2] - fixture[:2]) @ world_to_tray - tray_center
            extent = np.abs(offset) + .5 * span * np.abs(axis[:2] @ world_to_tray)
            if center[2] < TABLE + .032 or np.all(extent < TRAY_HALF - .011):
                continue
            part = Part(center, axis, width, span, float(cloud[:, 2].min()), float(cloud[:, 2].max()), 0.)
            return fixture, part
    return fixture, None


def locate_block_washer(obs):
    names = ("wrist", "right")
    goals = [decode(obs["goal"][name]) for name in names]
    calibration = calibrate(*goals)
    if calibration is None:
        return None, None
    fixture, _, right = calibration
    wrist = wrist_camera(np.asarray(obs["proprio"]["joint_pos"]))
    world_to_block = z_rotation(fixture[2])[:2, :2]
    views = []
    for name, camera, goal in zip(names, (wrist, right), goals):
        mask = released_part_mask(decode(obs["images"][name]), goal)
        candidates = []
        for part in flat_parts(mask, camera, .117, -.20):
            local = (part.center[:2] - fixture[:2]) @ world_to_block
            if (-.018 < local[0] < .119 and abs(local[1]) < .11
                    and .039 < part.span < .083 and .032 < part.width < .074):
                candidates.append(part)
        views.append(candidates)
    for part in views[0]:
        if any(np.linalg.norm(part.center - other.center) < .025 for other in views[1]):
            return fixture, part
    return fixture, None
