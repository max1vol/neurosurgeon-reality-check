"""Locate parts and fixture seats from calibrated RGB and the finished scene."""
import base64
from dataclasses import dataclass, replace
from math import pi, radians, tan

import cv2
import numpy as np
from scipy import ndimage
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from .arm import HOME, TABLE, frames, z_rotation

NOMINAL_FIXTURE = np.array([.594, .009, -pi / 2])
CAMERA_POS = np.array([1.1212, -.1976, .3731])
CAMERA_AXES = np.array([[.43279, .90074, -.03695], [-.59615, .31670, .73777]])
BLOCK = np.array([[x, y, TABLE + z] for x in (-.026, .125)
                  for y in (-.115, .115) for z in (0, .113)])
TRAY = np.array([[x, y, TABLE + z] for x in (-.124, -.025)
                 for y in (-.114, .114) for z in (.003, .022)])
FIXTURE = np.vstack((BLOCK, TRAY))
HULL_ANGLES = np.linspace(0., 2 * pi, 32, endpoint=False)
HULL_DIRECTIONS = np.column_stack((np.cos(HULL_ANGLES), np.sin(HULL_ANGLES)))
IMAGE_RECT = np.array([[0, 0], [639, 0], [639, 359], [0, 359]], dtype=np.float32)
VOXEL_SPACING = .005
GRID_AXES = tuple(np.arange(low, high, VOXEL_SPACING) for low, high in (
    (.48, .925), (-.435, .085), (TABLE + .004, TABLE + .144)
))
GRID = np.stack(np.meshgrid(*GRID_AXES, indexing="ij"), axis=-1)
CONNECTIVITY = np.ones((3, 3, 3), dtype=bool)


def decode(encoded):
    jpg = np.frombuffer(base64.b64decode(encoded), dtype=np.uint8)
    bgr = cv2.imdecode(jpg, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("invalid JPEG observation")
    return bgr


def axes_to_rotation(axes):
    x = axes[0] / np.linalg.norm(axes[0])
    z = np.cross(x, axes[1])
    z /= np.linalg.norm(z)
    return np.column_stack((x, np.cross(z, x), z))


@dataclass(frozen=True)
class Camera:
    origin: np.ndarray
    rotation: np.ndarray
    focal: float

    def project(self, points):
        local = (points - self.origin) @ self.rotation
        return local[..., :2] * [self.focal, -self.focal] / -local[..., 2, None] + [319.5, 179.5]

    def on_plane(self, pixels, z):
        rays = np.column_stack(((pixels - [319.5, 179.5]) / [self.focal, -self.focal],
                                -np.ones(len(pixels)))) @ self.rotation.T
        return self.origin + rays * ((z - self.origin[2]) / rays[:, 2, None])


def wrist_camera(q=HOME):
    _, _, flange, mount, _, _ = frames(q)
    axes = np.array([[-1., 0., 0.], [0., .92388, .38268]])
    return Camera(flange + mount @ [.0140, .1103, .0649],
                  mount @ axes_to_rotation(axes), 180 / tan(radians(61.1) / 2))


def right_camera(params=None):
    axes = axes_to_rotation(CAMERA_AXES)
    focal = 180 / tan(radians(54.9) / 2)
    if params is None:
        return Camera(CAMERA_POS, axes, focal)
    return Camera(CAMERA_POS + params[:3], Rotation.from_rotvec(params[3:]).as_matrix() @ axes, focal)


def fixture_transform(points, pose):
    return points @ z_rotation(pose[2]).T + [pose[0], pose[1], 0.]


def cyan(frame):
    b, g, r = frame.astype(np.int16).transpose(2, 0, 1)
    return (b - r > 27) & (g - r > 17) & (g > 42)


def hull_support(frame, center, radius):
    y, x = np.indices(frame.shape[:2])
    selection = cyan(frame) & ((x - center[0]) ** 2 + (y - center[1]) ** 2 < radius ** 2)
    mask = cv2.morphologyEx(selection.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    if cv2.contourArea(contour) < 650:
        return None
    hull = cv2.convexHull(contour)[:, 0]
    return (hull @ HULL_DIRECTIONS.T).max(axis=0)


def projected_support(camera, points):
    hull = cv2.convexHull(camera.project(points).astype(np.float32))
    _, clipped = cv2.intersectConvexConvex(hull, IMAGE_RECT)
    if clipped is None:
        clipped = hull
    return (clipped[:, 0] @ HULL_DIRECTIONS.T).max(axis=0)


def calibrate(wrist, right):
    wrist_cam = wrist_camera()
    center = wrist_cam.project(np.array([*NOMINAL_FIXTURE[:2], TABLE + .05]))
    support = hull_support(wrist, center, 141.)
    if support is None:
        return None

    def fit_fixture(pose):
        residual = projected_support(wrist_cam, fixture_transform(FIXTURE, pose)) - support
        return np.r_[residual, (pose - NOMINAL_FIXTURE) * [25, 25, 1.5]]

    fit = least_squares(fit_fixture, NOMINAL_FIXTURE, jac="3-point", loss="soft_l1", f_scale=2.0,
                        bounds=(NOMINAL_FIXTURE - [.09, .09, .52], NOMINAL_FIXTURE + [.09, .09, .52]))
    if np.median(np.abs(fit.fun[:32])) > 7.5:
        return None
    fixture = fit.x
    right_cam = right_camera()
    center = right_cam.project(np.array([*fixture[:2], TABLE + .04]))
    support = hull_support(right, center, 125.)
    if support is not None:
        fixture_world = fixture_transform(FIXTURE, fixture)

        def fit_camera(params):
            residual = projected_support(right_camera(params), fixture_world) - support
            return np.r_[residual, params * [65, 65, 65, 45, 45, 45]]

        fit = least_squares(fit_camera, np.zeros(6), jac="3-point", loss="soft_l1", f_scale=2.0,
                            bounds=(-.085, .085), max_nfev=24)
        right_cam = right_camera(fit.x)
    return fixture, wrist_cam, right_cam


def changed_pixels(frame, goal, padding):
    now = frame.astype(np.int16)
    before = goal.astype(np.int16)
    difference = now - before
    positive = np.mean(difference, axis=2)
    changed = (positive > 18) & (np.max(np.abs(difference), axis=2) > 26)
    changed &= ~cyan(frame) & ~cyan(goal)
    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(changed.astype(np.uint8), cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return cv2.dilate(mask, kernel, iterations=padding).astype(bool)


def neutral_foreground(frame):
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    luminance = lab[:, :, 0]
    background = ndimage.percentile_filter(luminance[::4, ::4], 25, size=17)
    background = cv2.resize(background, (640, 360), interpolation=cv2.INTER_LINEAR)
    bright = luminance.astype(np.int16) - background > 29
    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx((bright & ~cyan(frame)).astype(np.uint8), cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    return cv2.dilate(mask, kernel, iterations=1).astype(bool)


def mask_at(mask, points):
    u, v = np.rint(points).astype(np.int32).reshape(-1, 2).T
    valid = (u >= 0) & (u < mask.shape[1]) & (v >= 0) & (v < mask.shape[0])
    selected = np.zeros(len(u), dtype=bool)
    selected[valid] = mask[v[valid], u[valid]]
    return selected.reshape(points.shape[:-1])


@dataclass(frozen=True)
class Part:
    center: np.ndarray
    axis: np.ndarray
    width: float
    span: float
    bottom: float
    top: float
    asymmetry: float
    flat_tray_release: bool = False


def flat_parts(mask, camera, height, min_y):
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    parts = []
    for label in range(1, count):
        if not 33 <= stats[label, cv2.CC_STAT_AREA] <= 7000:
            continue
        rows, cols = np.where(labels == label)
        points = camera.on_plane(np.column_stack((cols, rows)), TABLE + height)
        if not np.isfinite(points).all():
            continue
        p, w, angle = cv2.minAreaRect(points[:, :2].astype(np.float32))
        if not .47 < p[0] < .92 or not min_y < p[1] < .05 or min(w) < .010 or max(w) > .20:
            continue
        theta = radians(angle) + (pi / 2 if w[1] > w[0] else 0.)
        axis = np.array([np.cos(theta), np.sin(theta), 0.])
        normal = np.array([-axis[1], axis[0], 0.])
        center = np.array([*p, TABLE + height])
        axial, radial = (points - center) @ axis, (points - center) @ normal
        half = .28 * max(w)
        outer_a, outer_b = np.abs(radial[axial < -half]), np.abs(radial[axial > half])
        bias = float(np.mean(outer_b) - np.mean(outer_a)) if len(outer_a) and len(outer_b) else 0.
        parts.append(Part(center, axis, min(w), max(w), TABLE, TABLE + height * 2, bias))
    return sorted(parts, key=lambda p: p.span * p.width, reverse=True)


def match_flat(tripod_parts, wrist_parts):
    parts = []
    for candidate in tripod_parts:
        nearby = [part for part in wrist_parts
                  if np.linalg.norm(part.center[:2] - candidate.center[:2]) < .063]
        if nearby:
            nearest = min(nearby, key=lambda part: np.linalg.norm(part.center - candidate.center))
            parts.append(nearest)
        else:
            parts.append(candidate)
    return parts


def bolt_pose_features(planar, tripod, spatial):
    return np.array([
        planar.span, planar.width, tripod.span, tripod.width,
        np.linalg.norm(planar.center[:2] - tripod.center[:2]),
        abs(planar.axis @ tripod.axis),
        spatial.span, spatial.width, spatial.center[2] - TABLE,
        spatial.top - spatial.bottom, abs(spatial.axis[2]),
    ])


def locate(obs, initial_right=None, pose_model=None, *, expanded_source=False):
    wrist = decode(obs["images"]["wrist"])
    right = decode(initial_right if initial_right is not None else obs["images"]["right"])
    wrist_goal, right_goal = (decode(obs["goal"][name]) for name in ("wrist", "right"))
    calibration = calibrate(wrist_goal, right_goal)
    if calibration is None:
        return None, []
    pose, _, tripod = calibration
    wrist_cam = wrist_camera(np.asarray(obs["proprio"]["joint_pos"]))
    wrist_mask = (neutral_foreground(wrist) if initial_right is not None
                  else changed_pixels(wrist, wrist_goal, 1))
    right_mask = changed_pixels(right, right_goal, 0)
    instruction = obs["instruction"].lower()
    washer = "washer" in instruction and "tray" in instruction
    fixture_task = "bolt" in instruction and "nut" in instruction and "pocket" in instruction
    height = .003 if washer else .016 if fixture_task else .024
    min_y = -.525 if fixture_task else -.447
    tripod_flat = flat_parts(right_mask, tripod, height, min_y)
    wrist_flat = flat_parts(wrist_mask, wrist_cam, height, min_y)
    flat = match_flat(tripod_flat, wrist_flat)
    if washer:
        washers = [p for p in flat if .035 < p.span < .097 and p.width > .021]
        return pose, washers[:1]
    if fixture_task:
        return pose, flat[:2] if initial_right is not None else []

    grid = GRID
    if expanded_source:
        xs, ys, zs = GRID_AXES
        far_y = np.arange(-.53, ys[0] - .001, VOXEL_SPACING)
        grid = np.stack(np.meshgrid(xs, np.r_[far_y, ys], zs, indexing="ij"), axis=-1)
    wrist_visible = mask_at(cv2.dilate(right_mask.astype(np.uint8), None, iterations=3).astype(bool),
                            tripod.project(grid))
    wrist_visible[wrist_visible] = mask_at(wrist_mask, wrist_cam.project(grid[wrist_visible]))
    # Remove the fixture's volume while retaining parts that overhang its footprint.
    local = (grid[..., :2] - pose[:2]) @ z_rotation(pose[2])[:2, :2]
    on_block = ((local[..., 0] > -.026) & (local[..., 0] < .126)
                & (grid[..., 2] <= TABLE + .115))
    on_tray = ((local[..., 0] > -.125) & (local[..., 0] <= -.026)
               & (grid[..., 2] <= TABLE + .021))
    wrist_visible &= ~((on_block | on_tray) & (np.abs(local[..., 1]) < .116))
    labels, count = ndimage.label(wrist_visible, structure=CONNECTIVITY)
    sizes = np.bincount(labels.ravel(), minlength=count + 1)
    parts = []
    for idx in np.flatnonzero(sizes[1:] >= 16) + 1:
        cloud = grid[labels == idx]
        center = np.mean(cloud, axis=0)
        _, basis = np.linalg.eigh(np.cov(cloud, rowvar=False))
        axis = basis[:, -1]
        axial = (cloud - center) @ axis
        radial = (cloud - center) @ basis[:, -2]
        along = np.percentile(axial, [3, 97])
        across = np.percentile(radial, [5, 95])
        span, width = float(np.ptp(along)), float(np.ptp(across))
        if span < .025 or width < .008:
            continue
        margin = .21 * span
        negative = np.mean(np.abs(radial[axial < along[0] + margin]))
        positive = np.mean(np.abs(radial[axial > along[1] - margin]))
        parts.append(Part(center, axis, width, span, float(cloud[:, 2].min()),
                          float(cloud[:, 2].max()), float(positive - negative)))
    parts.sort(key=lambda p: p.span * p.width, reverse=True)
    if "bolt" in instruction and "tray" in instruction:
        if pose_model is not None and flat and tripod_flat and parts:
            upright = pose_model(bolt_pose_features(flat[0], tripod_flat[0], parts[0]))
            if not upright and flat[0].span > .059:
                return pose, flat[:1]
            if not upright and tripod_flat[0].span > .127 and tripod_flat[0].width < .060:
                # The tripod sees the full silhouette when the wrist only sees a fragment.
                return pose, tripod_flat[:1]
            if not upright and tripod_flat[0].span < .083 and abs(parts[0].axis[2]) > .60:
                # The cropped silhouettes can localize a grasp while obscuring the bolt pose.
                return pose, [replace(parts[0], flat_tray_release=True)]
            if upright:
                return pose, parts[:1]
        planar = [p for p in flat if p.span >= .083 and p.width < p.span * .64]
        if planar:
            return pose, planar[:1]
        return pose, parts[:1]
    return pose, parts
