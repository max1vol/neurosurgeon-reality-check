"""Measure the centre of a held upright M16 from its bright head in the wrist image."""

import cv2
import numpy as np

from .arm import frames, TABLE
from .vision import decode, wrist_camera

HEAD_HEIGHT = .029
FINGERTIP_DEPTH = .138
SHAFT_PAD_POSITION = -.010


def head_pixels(frame, expected):
    x, y = np.rint(expected).astype(int)
    radius = 42
    low = np.array([x - radius, y - radius])
    high = low + 2 * radius
    height, width = frame.shape[:2]
    if np.any(low < 0) or np.any(high >= [width, height]):
        return None
    patch = frame[low[1]:high[1], low[0]:high[0]]
    luminance = patch.mean(axis=2)
    neutral = np.ptp(patch, axis=2) < 23
    found = []
    for threshold in (152, 174):
        mask = (luminance > threshold) & neutral
        contours = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
        candidates = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if not 200 <= area <= 1850:
                continue
            hull = cv2.convexHull(contour)
            if area < .88 * cv2.contourArea(hull):
                continue
            polygon = cv2.approxPolyDP(hull, .027 * cv2.arcLength(hull, True), True)
            if len(polygon) not in (5, 6, 7):
                continue
            moment = cv2.moments(contour)
            center = np.array([moment["m10"], moment["m01"]]) / moment["m00"] + low
            if np.linalg.norm(center - expected) < 20.:
                candidates.append(center)
        if len(candidates) != 1:
            return None
        found.append(candidates[0])
    if np.linalg.norm(found[0] - found[1]) > 1.25:
        return None
    return np.mean(found, axis=0)


def held_m16_centering(obs, maximum_offset=.005):
    q = np.asarray(obs["proprio"]["joint_pos"])
    palm, tool = frames(q)[4:]
    camera = wrist_camera(q)
    head_up = np.array([0., 0., HEAD_HEIGHT])
    nominal = palm + FINGERTIP_DEPTH * tool[:, 2]
    view = head_pixels(decode(obs["images"]["wrist"]), camera.project(nominal + head_up))
    if view is None:
        return None
    ray = np.r_[(view - [319.5, 179.5]) / [camera.focal, -camera.focal], -1.] @ camera.rotation.T
    origin = camera.origin - head_up
    axis = tool[:, 0]
    denominator = ray @ axis
    if denominator < .25:
        return None
    point = origin + ray * ((SHAFT_PAD_POSITION - (origin - palm) @ axis) / denominator)
    grip = (point - palm) @ tool
    if (abs(grip[1]) > .002 or not .124 < grip[2] < .139
            or point[2] - .030 <= TABLE + .125):
        return None
    approach = tool[:2, 2].copy()
    approach /= np.linalg.norm(approach)
    displacement = (nominal - point)[:2] @ approach
    if not -maximum_offset < displacement < -.00095:
        return None
    return np.r_[max(-.0017, displacement) * approach, 0.]
