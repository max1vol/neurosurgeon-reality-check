"""Fit metric fastener silhouettes to the parked camera views."""
from dataclasses import dataclass
from math import pi

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from .arm import TABLE, z_rotation
from .vision import (Camera, FIXTURE, HULL_DIRECTIONS, axes_to_rotation, calibrate,
                     changed_pixels, decode, fixture_transform, hull_support,
                     neutral_foreground, projected_support, wrist_camera)

UP = np.array([0., 0., 1.])
LEFT_POSITION = np.array([1.0258, .3027, .0043])
LEFT_AXES = np.array([[-.57209, .82018, -.00376], [-.09034, -.05846, .99419]])
DIRECTIONS = HULL_DIRECTIONS[::2]


def ring(radius, sides, offset=0.):
    angles = np.arange(sides) * (2 * pi / sides) + offset
    return radius * np.column_stack((np.cos(angles), np.sin(angles)))


def prism(points, low, high):
    return np.vstack([np.column_stack((points, np.full(len(points), z))) for z in (low, high)])


BOLT = np.vstack((prism(ring(.008, 12), -.029, .020),
                  prism(ring(.024 / np.sqrt(3), 6, pi / 6), .020, .029)))[:, [2, 0, 1]]
NUT = prism(ring(.046 / np.sqrt(3), 6, pi / 6), -.0125, .0125)


@dataclass(frozen=True)
class SourcePose:
    center: np.ndarray
    rotation: np.ndarray
    mode: str
    error: float


@dataclass(frozen=True)
class Silhouette:
    center: np.ndarray
    support: np.ndarray
    radius: float


@dataclass(frozen=True)
class PartGeometry:
    vertices: np.ndarray
    heights: dict[str, float]


def left_camera(focal, fixture, goal):
    axes = axes_to_rotation(LEFT_AXES)

    def camera(params):
        rotation = Rotation.from_rotvec(params[3:]).as_matrix() @ axes
        return Camera(LEFT_POSITION + params[:3], rotation, focal)

    nominal = camera(np.zeros(6))
    center = nominal.project(np.array([*fixture[:2], TABLE + .045]))
    support = hull_support(goal, center, 155.)
    if support is None:
        return nominal
    geometry = fixture_transform(FIXTURE, fixture)

    def residual(params):
        error = projected_support(camera(params), geometry) - support
        return np.r_[error, params * [65, 65, 65, 45, 45, 45]]

    fit = least_squares(residual, np.zeros(6), jac="3-point", loss="soft_l1", f_scale=2.,
                        bounds=(-.085, .085), max_nfev=25)
    return camera(fit.x)


def silhouettes(mask):
    # Join adjacent head and shaft regions when highlights divide the same part.
    mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    shapes = []
    for contour in contours:
        if not 23 <= cv2.contourArea(contour) <= 3600:
            continue
        points = cv2.convexHull(contour)[:, 0]
        lo, hi = points.min(axis=0), points.max(axis=0)
        if np.any(hi - lo < 5) or np.any(hi - lo > 95):
            continue
        shapes.append(Silhouette((lo + hi) / 2, (points @ DIRECTIONS.T).max(axis=0),
                                 np.linalg.norm(hi - lo) / 2))
    return shapes


def part_transform(mode, params, fixture, height=None):
    x, y, angle = params
    if mode == "leaning_bolt":
        outward = z_rotation(fixture[2])[:, 0]
        axis = np.sin(angle) * outward - np.cos(angle) * UP
        tangent = np.cross(UP, outward)
        rotation = np.column_stack((axis, tangent, np.cross(axis, tangent)))
        return np.array([x, y, TABLE + .006 + .03 * np.cos(angle)]), rotation
    yaw = z_rotation(angle)
    if mode == "flat_bolt":
        pitch = Rotation.from_rotvec([0., -.079, 0.]).as_matrix()
        return np.array([x, y, TABLE + (.010 if height is None else height)]), yaw @ pitch
    if mode == "edge_nut":
        roll = Rotation.from_rotvec([-pi / 2, 0., 0.]).as_matrix()
        return np.array([x, y, TABLE + (.023 if height is None else height)]), yaw @ roll @ z_rotation(pi / 6)
    return np.array([x, y, TABLE + (.013 if height is None else height)]), yaw


def fit_part(kind, views, fixture, staged=None, survey_camera=None, geometry=None, exclude=()):
    if geometry is None:
        geometry_heights = (
            {"flat_bolt": .010, "leaning_bolt": .031} if kind == "bolt"
            else {"flat_nut": .013, "edge_nut": .023}
        )
        vertices = BOLT if kind == "bolt" else NUT
    else:
        geometry_heights = geometry.heights
        vertices = geometry.vertices
    modes = tuple(geometry_heights)
    if staged is not None:
        modes = modes[:1]
    best = None
    best_priority = float("inf")
    generic_bolt = kind == "bolt" and geometry is not None and staged is None
    for camera, shapes in views:
        for shape in shapes:
            for mode in modes:
                height = geometry_heights[mode]
                center = camera.on_plane(shape.center[None, :], TABLE + height)[0]
                x, y = center[:2]
                if not (.40 < x < .96 and -.57 < y < .035):
                    continue
                if any(np.linalg.norm(center[:2] - other[:2]) < .047 for other in exclude):
                    continue
                if staged is not None:
                    radius = .125 if kind == "bolt" else .057
                    if np.linalg.norm(center[:2] - staged[0]) > radius:
                        continue
                local = (center[:2] - fixture[:2]) @ z_rotation(fixture[2])[:2, :2]
                near_wall = .116 < local[0] < .184 and abs(local[1]) < .127
                if geometry is not None and -.125 < local[0] < .125 and abs(local[1]) < .115:
                    continue
                if mode == "leaning_bolt" and not near_wall:
                    continue
                if geometry is None and kind == "nut" and x < .69:
                    continue
                if geometry is None and mode == "flat_bolt" and (
                        x > .775 or (.122 < local[0] < .154 and abs(local[1]) < .103)):
                    continue
                if mode == "leaning_bolt":
                    degree_guesses = (30,)
                elif mode == "flat_bolt":
                    if staged is not None and staged[1] is not None:
                        degree_guesses = (staged[1],)
                    elif staged is not None or generic_bolt:
                        # Matching-seat tasks can spawn a bolt across the table.
                        degree_guesses = (0, 90, 180, -90)
                    else:
                        degree_guesses = (0, 180)
                elif mode == "edge_nut":
                    degree_guesses = (-90, 0, 90, 180)
                elif mode == "flat_washer":
                    degree_guesses = (0,)
                else:
                    degree_guesses = (0, 30)
                for degrees in degree_guesses:
                    angle = np.deg2rad(degrees)
                    position, rotation = part_transform(mode, [x, y, angle], fixture, height)
                    template = vertices @ rotation.T + position
                    pairs = [(camera, shape)]
                    for other, alternatives in views:
                        if other is camera:
                            continue
                        pixels = other.project(template)
                        radius = np.linalg.norm(np.ptp(pixels, axis=0)) * .5
                        centroid = (pixels.min(axis=0) + pixels.max(axis=0)) * .5
                        sized = [s for s in alternatives if .62 * radius < s.radius < 1.57 * radius]
                        if sized:
                            match = min(sized, key=lambda s: np.linalg.norm(s.center - centroid))
                            if np.linalg.norm(match.center - centroid) < 15.:
                                pairs.append((other, match))
                    if (camera is survey_camera and len(pairs) == 1
                            and (staged is None or np.linalg.norm(center[:2] - staged[0]) > .065)):
                        continue

                    def residual(params):
                        position, rotation = part_transform(mode, params, fixture, height)
                        points = vertices @ rotation.T + position
                        errors = [(cam.project(points) @ DIRECTIONS.T).max(axis=0) - s.support
                                  for cam, s in pairs]
                        return np.concatenate(errors)

                    span = .88 if mode == "flat_bolt" else 1.05
                    bounds = ([x - .028, y - .027, .41 if mode == "leaning_bolt" else angle - span],
                              [x + .028, y + .027, .72 if mode == "leaning_bolt" else angle + span])
                    fit = least_squares(residual, [x, y, angle], bounds=bounds,
                                        loss="soft_l1", f_scale=2., max_nfev=26)
                    error = np.mean(np.abs(fit.fun))
                    rank = error + (1.35 if len(pairs) == 1 else 0.)
                    if mode == "edge_nut":
                        # The taller template can explain a partially visible
                        # flat nut. Require a clearer fit before rolling it.
                        rank += .55
                    priority = rank
                    if mode == "flat_bolt" and generic_bolt and abs(degrees) == 90:
                        # Prefer the usual headings unless the perpendicular fit is clearly better.
                        priority += .55
                    if rank < 4.9 and priority < best_priority:
                        c, r = part_transform(mode, fit.x, fixture, height)
                        if any(np.linalg.norm(c[:2] - other[:2]) < .039 for other in exclude):
                            continue
                        if mode == "flat_nut":
                            # The measured silhouette is slightly biased
                            # toward the illuminated side of the raised nut.
                            c[0] -= .002
                        best = SourcePose(c, r, mode, rank)
                        best_priority = priority
    return best


def locate_fixture_sources(obs, staged=None, parked_images=None, *, staged_nut=None):
    wrist_goal, right_goal, left_goal = (decode(obs["goal"][name]) for name in ("wrist", "right", "left"))
    calibration = calibrate(wrist_goal, right_goal)
    if calibration is None:
        return None, {}
    fixture, wrist, right = calibration
    left = left_camera(right.focal, fixture, left_goal)
    images = obs["images"] if parked_images is None else parked_images
    views = [(cam, silhouettes(changed_pixels(decode(images[name]), goal, 0)))
             for name, cam, goal in (("right", right, right_goal), ("left", left, left_goal))]
    survey = None
    if parked_images is None:
        views.append((wrist, silhouettes(changed_pixels(decode(images["wrist"]), wrist_goal, 0))))
    else:
        survey = wrist_camera(np.asarray(obs["proprio"]["joint_pos"]))
        views.append((survey, silhouettes(neutral_foreground(decode(obs["images"]["wrist"])))))
    if staged_nut is not None:
        poses = {"nut": fit_part("nut", views, fixture, (staged_nut, None), survey)}
    else:
        kinds = ("bolt", "nut") if staged is None else ("bolt",)
        poses = {kind: fit_part(kind, views, fixture, staged, survey) for kind in kinds}
        if staged is None:
            bolt, nut = poses["bolt"], poses["nut"]
            if bolt is not None and nut is not None and np.linalg.norm(bolt.center[:2] - nut.center[:2]) < .039:
                # Both templates may explain the same partially visible part.
                ambiguous, known = ("nut", bolt) if bolt.error < nut.error else ("bolt", nut)
                poses[ambiguous] = fit_part(ambiguous, views, fixture, survey_camera=survey, exclude=(known.center,))
    return fixture, {kind: pose for kind, pose in poses.items() if pose is not None}
