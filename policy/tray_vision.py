"""Locate fasteners that slip onto the fixture or tray wall."""
import cv2
import numpy as np
from scipy import ndimage
from scipy.optimize import least_squares

from .arm import TABLE, z_rotation
from .fixture_vision import DIRECTIONS, left_camera, silhouettes
from .goal_vision import WASHER_GEOMETRY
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
    views, right_rim = [], []
    for name, camera, goal in zip(names, (wrist, right), goals):
        mask = released_part_mask(decode(obs["images"][name]), goal)
        candidates = []
        for part in flat_parts(mask, camera, .117, -.20):
            local = (part.center[:2] - fixture[:2]) @ world_to_block
            if (-.018 < local[0] < .119 and .039 < part.span < .083 and .032 < part.width < .074):
                if abs(local[1]) < .110:
                    candidates.append(part)
                elif name == "right" and abs(local[1]) < .119:
                    right_rim.append(part)
        views.append(candidates)
    for part in views[0]:
        if any(np.linalg.norm(part.center - other.center) < .025 for other in views[1]):
            return fixture, part
    fixed_view_parts = views[1] + right_rim
    if fixed_view_parts:
        # The wrist can crop a washer on the far edge of the block.
        goal = decode(obs["goal"]["left"])
        left = left_camera(right.focal, fixture, goal)
        shapes = silhouettes(released_part_mask(decode(obs["images"]["left"]), goal))
        for part in fixed_view_parts:
            if not (.048 < part.span < .081 and part.width > .047):
                continue
            points = left.project(WASHER_GEOMETRY.vertices + part.center)
            support = (points @ DIRECTIONS.T).max(axis=0)
            if any(np.mean(np.abs(support - shape.support)) < 2.5 for shape in shapes):
                return fixture, part
    return fixture, None


def washer_edge_rotation(yaw, tilt):
    across = np.array([-np.sin(yaw), np.cos(yaw), 0.])
    normal = np.array([np.cos(tilt) * np.cos(yaw), np.cos(tilt) * np.sin(yaw), np.sin(tilt)])
    return np.column_stack((across, np.cross(normal, across), normal))


def locate_edge_washer(obs):
    names = ("wrist", "right", "left")
    goals = {name: decode(obs["goal"][name]) for name in names}
    calibration = calibrate(goals["wrist"], goals["right"])
    if calibration is None:
        return None, None
    fixture, _, right = calibration
    wrist = wrist_camera(np.asarray(obs["proprio"]["joint_pos"]))
    left = left_camera(right.focal, fixture, goals["left"])
    views, ray_matrices, ray_targets = [], [], []
    block = np.array([*fixture[:2], TABLE + .103])
    for name, camera in zip(names, (wrist, right, left)):
        mask = released_part_mask(decode(obs["images"][name]), goals[name])
        nearby = camera.project(block)
        shapes = [shape for shape in silhouettes(mask)
                  if 8. < shape.radius < 36. and np.linalg.norm(shape.center - nearby) < 155.]
        if len(shapes) != 1:
            return fixture, None
        shape = shapes[0]
        views.append((camera, shape))
        ray = camera.on_plane(shape.center[None, :], TABLE + .103)[0] - camera.origin
        ray /= np.linalg.norm(ray)
        matrix = np.eye(3) - np.outer(ray, ray)
        ray_matrices.append(matrix)
        ray_targets.append(matrix @ camera.origin)

    center = np.linalg.lstsq(np.vstack(ray_matrices), np.concatenate(ray_targets), rcond=None)[0]
    local = (center[:2] - fixture[:2]) @ z_rotation(fixture[2])[:2, :2]
    if not (TABLE + .060 < center[2] < TABLE + .140 and -.060 < local[0] < .160 and abs(local[1]) < .150):
        return fixture, None
    if min(local[0] + .026, .125 - local[0], .115 - abs(local[1])) > .030:
        return fixture, None

    def residual(params):
        points = params[:3] + WASHER_GEOMETRY.vertices @ washer_edge_rotation(*params[3:]).T
        return np.concatenate([(camera.project(points) @ DIRECTIONS.T).max(axis=0) - shape.support
                               for camera, shape in views])

    best_error, washer = 2.25, None
    for yaw in np.linspace(0., np.pi, 5):
        bounds = (np.r_[center - .025, yaw - .7, -.36], np.r_[center + .025, yaw + .7, .36])
        fit = least_squares(residual, np.r_[center, yaw, 0.], bounds=bounds,
                            loss="soft_l1", f_scale=2., max_nfev=24)
        error = np.mean(np.abs(fit.fun))
        if error < best_error:
            best_error = error
            washer = (fit.x[:3], washer_edge_rotation(*fit.x[3:])[:, 2])
    return fixture, washer


def locate_table_washer(obs, *, min_y=-.482):
    names = ("wrist", "right", "left")
    goals = {name: decode(obs["goal"][name]) for name in names}
    calibration = calibrate(goals["wrist"], goals["right"])
    if calibration is None:
        return None
    fixture, _, right = calibration
    wrist = wrist_camera(np.asarray(obs["proprio"]["joint_pos"]))
    left = left_camera(right.focal, fixture, goals["left"])
    world_to_fixture = z_rotation(fixture[2])[:2, :2]
    kernel = np.ones((3, 3), np.uint8)
    views = []
    for name, camera in zip(names, (wrist, right, left)):
        image, goal = decode(obs["images"][name]), goals[name]
        delta = np.abs(image.astype(np.int16) - goal)
        changed = (np.max(delta, axis=2) > 27) & (np.mean(delta, axis=2) > 13)
        mask = cv2.morphologyEx((changed & ~cyan(image) & ~cyan(goal)).astype(np.uint8), cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        candidates = []
        for shape in silhouettes(mask):
            center = camera.on_plane(shape.center[None, :], TABLE + .0025)[0, :2]
            relative = (center - fixture[:2]) @ world_to_fixture
            if (6. < shape.radius < 48. and .448 < center[0] < .92 and min_y < center[1] < .250
                    and (abs(relative[0]) > .152 or abs(relative[1]) > .141)):
                candidates.append((center, shape))
        views.append((camera, candidates))

    best, position = np.inf, None
    for index, (camera, shapes) in enumerate(views):
        for guess, shape in shapes:
            pairs = [(camera, shape)]
            for other, (alternate, candidates) in enumerate(views):
                if index == other:
                    continue
                nearby = [(center, candidate) for center, candidate in candidates
                          if np.linalg.norm(center - guess) < .047]
                if nearby:
                    _, match = min(nearby, key=lambda entry: np.linalg.norm(entry[0] - guess))
                    pairs.append((alternate, match))
            if len(pairs) < 2:
                continue

            def residual(center):
                points = WASHER_GEOMETRY.vertices + [*center, TABLE + .0025]
                return np.array([(cam.project(points) @ DIRECTIONS.T).max(axis=0) - observed.support
                                 for cam, observed in pairs])

            fit = least_squares(lambda center: residual(center).ravel(), guess,
                                bounds=(guess - .042, guess + .042), loss="soft_l1", f_scale=2., max_nfev=24)
            error = np.mean(np.abs(residual(fit.x)), axis=1)
            matched = np.flatnonzero(error < 2.6)
            if len(matched) < 2:
                continue
            if len(matched) < len(pairs):
                # The wrist often sees a clipped arc. Refit using complete silhouettes.
                fit = least_squares(lambda center: residual(center)[matched].ravel(), fit.x,
                                    bounds=(fit.x - .020, fit.x + .020), loss="soft_l1", f_scale=2., max_nfev=20)
                error = np.mean(np.abs(residual(fit.x)), axis=1)
            rank = np.mean(error[matched]) - .30 * len(matched)
            if np.max(error[matched]) < 2.6 and rank < best:
                best, position = rank, fit.x
    return position
