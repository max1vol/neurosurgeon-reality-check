"""Confirm the direction of a table-edge nut from its visible through-hole."""
from math import pi

import cv2
import numpy as np

from .fixture_vision import SourcePose, part_transform, ring
from .goal_vision import M30_POCKET_MODEL, observed_scene, source_masks
from .tray_nut import nut_silhouette_errors


def polygon(camera, points, center):
    result = np.zeros((46, 46), dtype=np.uint8)
    cv2.fillConvexPoly(result, np.rint(camera.project(points) - center + 23).astype(np.int32), 1)
    return result.astype(bool)


def edge_nut_from_hole(obs, fixture, source):
    _, views = observed_scene(obs)
    if not views:
        return None
    camera, frame, goal = views[1]
    center = source.center
    pixel = np.rint(camera.project(center)).astype(int)
    x, y = pixel
    if not (23 < x < 616 and 23 < y < 336):
        return None
    present = frame[y - 23:y + 23, x - 23:x + 23]
    empty = goal[y - 23:y + 23, x - 23:x + 23]
    tone = present.mean(axis=2)
    through = np.max(np.abs(present.astype(np.int16) - empty), axis=2) < 23
    aperture = ring(.0134, 40)
    face_ring = ring(.0205, 40)
    geometry = M30_POCKET_MODEL.geometry
    fits = []
    # The visible opening is the overlap of its projection at both ends of the bore.
    for angle in np.arange(-pi / 2, pi / 2, pi / 90):
        _, rotation = part_transform("edge_nut", (*center[:2], angle), fixture, geometry.heights["edge_nut"])
        normal = rotation[:, 2]
        front = np.sign((camera.origin - center) @ normal) * .0128 * normal
        inner = aperture @ rotation[:, :2].T + center
        near = polygon(camera, inner + front, pixel)
        far = polygon(camera, inner - front, pixel)
        core = near & far
        face = polygon(camera, face_ring @ rotation[:, :2].T + center + front, pixel) & ~near
        if core.sum() < 24 or face.sum() < 40:
            continue
        haze = float(through[face].mean())
        contrast = float(through[core].mean() - haze)
        if haze > .25:
            contrast -= .5
        outer = polygon(camera, geometry.vertices @ rotation.T + center, pixel)
        coverage = np.count_nonzero(through & core) / max(1, np.count_nonzero(through & outer))
        score = contrast * max(.1, min(1., coverage * 2.))
        gray_gap = float(np.percentile(tone[face], 65) - np.percentile(tone[core], 25))
        fits.append((score, contrast, coverage, gray_gap, angle, rotation))
    if not fits:
        return None
    score, contrast, coverage, gray_gap, angle, rotation = max(fits, key=lambda fit: fit[0])
    alternative = max((fit[0] for fit in fits if abs((fit[4] - angle + pi / 2) % pi - pi / 2) > pi / 9),
                      default=0.)
    heading = abs(source.rotation[:, 2] @ rotation[:, 2])
    if score < .18 or score - alternative < .07 or contrast < .37 or coverage < .21 or gray_gap < 45. or heading > .70:
        return None
    estimate = SourcePose(center, rotation, "edge_nut", source.error)
    errors = nut_silhouette_errors(estimate, M30_POCKET_MODEL, source_masks(views[1:]))
    return estimate if len(errors) == 2 and errors[-1] < 2.4 else None
