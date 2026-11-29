"""Stand one explicitly specified bolt head-down in the tray."""

from dataclasses import dataclass, replace
from math import atan2
import re

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from . import fasteners as arm
from .fixture_vision import SourcePose, fit_part, silhouettes
from .goal_vision import (SEATS, SeatModel, clear_nut_setdowns, locate_staged_part,
                          observed_scene, source_masks)
from .vision import cyan, decode, fixture_transform, neutral_foreground, wrist_camera


_MODELS = {model.size: model for model in SEATS if model.kind == 'bolt' and model.size in (16, 24)}
_INTENT = re.compile(
    r'(?:stand|place|set|put) (?:the )?m(?P<size>16(?:\s*[x×]\s*50)?|24(?:\s*[x×]\s*70)?) bolt '
    r'(?:(?:upright )?(?:head[- ]down|on its head) (?:in|into) (?:the )?tray'
    r'|(?:in|into) (?:the )?tray[,]? (?:upright )?(?:head[- ]down|on its head))\.?'
)
_TRAY_FLOOR = .004
_PICKUP_TILTS = (.87, .96, .73, 1.03, .60, 1.12)
_RELEASE_YAWS = (0., -.38, .38, -.72, .72, -1., 1.)


@dataclass(frozen=True)
class StandingTrayScan:
    fixture: np.ndarray
    model: SeatModel
    expected: np.ndarray
    prior: SourcePose | None
    alternate: np.ndarray
    oblique: bool = False
    setdown: tuple[np.ndarray, float] | None = None
    surveyed_setdown: bool = False
    landing: tuple[SourcePose, np.ndarray] | None = None


def specified_size(instruction):
    match = _INTENT.fullmatch(' '.join(instruction.lower().split()))
    return int(match['size'][:2]) if match else None


def _projected_density(camera, origin, radius, lower, upper, evidence):
    angles = np.linspace(0., 2. * np.pi, 8, endpoint=False)
    xy = radius * np.column_stack((np.cos(angles), np.sin(angles)))
    lower_ring = np.column_stack((xy, np.full(8, lower))) + origin
    upper_ring = np.column_stack((xy, np.full(8, upper))) + origin
    pixels = camera.project(np.vstack((lower_ring, upper_ring)))
    outline = cv2.convexHull(np.rint(pixels).astype(np.int32))
    region = np.zeros(evidence.shape, dtype=np.uint8)
    cv2.fillConvexPoly(region, outline, 1)
    inside = region.astype(bool)
    return float(np.mean(evidence[inside])) if np.count_nonzero(inside) >= 10 else 0.


def standing_goal_matches(fixture, views, model):
    origin = fixture_transform(np.r_[arm.TRAY, arm.TABLE + _TRAY_FLOOR], fixture)
    height = np.ptp(model.geometry.vertices[:, 0])
    radius = model.size * .00038
    confirmations = 0
    for camera, current, goal in views:
        delta = np.max(np.abs(goal.astype(np.int16) - current.astype(np.int16)), axis=2)
        evidence = (delta > 26) & ~cyan(goal) & (np.mean(goal, axis=2) > 43)
        shaft = _projected_density(camera, origin, radius, .036, height - .006, evidence)
        tip = _projected_density(camera, origin, radius, height - .012, height - .004, evidence)
        above = _projected_density(camera, origin, radius, height + .021, height + .040, evidence)
        confirmations += shaft >= .36 and tip >= .60 and above < .38
    return confirmations >= 2


def _projected_components(masks, height):
    return [(shape.radius, camera.on_plane(np.array([shape.center]), arm.TABLE + height)[0, :2])
            for camera, shapes in masks for shape in shapes]


def _scan_path(q, model, center, yaw=0.):
    home, rotation = arm.frames(arm.HOME)[4:]
    rotation = arm.z_rotation(yaw) @ rotation
    level = .270
    reference = arm.solve(arm.HOME, np.r_[home[:2], level], rotation)
    if reference is None:
        return []
    height = arm.TABLE + model.geometry.heights['flat_bolt']
    image_center = np.array([[319.5, 179.5]])
    reference_xy = wrist_camera(reference).on_plane(image_center, height)[0, :2]
    xy = np.clip(center + home[:2] - reference_xy, [.53, -.50], [.86, -.15])
    return arm.survey_moves(q, np.r_[xy, level], rotation)


def begin(q, obs, size):
    fixture, views = observed_scene(obs)
    model = _MODELS[size]
    if fixture is None or not standing_goal_matches(fixture, views, model):
        return [], None

    masks = source_masks(views)
    fitted = fit_part('bolt', masks, fixture, geometry=model.geometry)
    prior = fitted if fitted is not None and fitted.error < 4. else None
    height = model.geometry.heights['flat_bolt']
    if fitted is not None:
        approx = fitted.center[:2]
    else:
        _, parts = arm.locate(obs)
        broad = [part for part in parts if part.span > .042]
        if len(broad) == 1:
            approx = broad[0].center[:2]
        else:
            guesses = [(radius, xy) for radius, xy in _projected_components(masks, height)
                       if .48 < xy[0] < .88 and -.55 < xy[1] < -.21]
            if not guesses:
                return [], None
            approx = max(guesses, key=lambda guess: guess[0])[1]

    side = [(radius, xy) for radius, xy in _projected_components(masks[1:], height)
            if np.linalg.norm(xy - approx) < .075]
    alternate = max(side, key=lambda guess: guess[0])[1] if side else approx
    moves = _scan_path(q, model, approx)
    return (moves, StandingTrayScan(fixture, model, approx, prior, alternate)) if moves else ([], None)


def finish(q, obs, scan, motion):
    if scan.landing is not None:
        source, expected = scan.landing
        if not _landing_visible_and_clear(obs, scan.model, source, expected):
            return [], None
        height = scan.model.geometry.heights['flat_bolt']
        moves, setdown = arm.lay_bolt_flat(q, source, motion, resting_height=height)
        if moves and np.allclose(setdown[0], expected) and _commands_reach_waypoints(q, moves):
            return moves, replace(scan, setdown=setdown, landing=None, prior=None)
        return [], None

    if scan.setdown is not None and not scan.surveyed_setdown:
        # The flat transfer returns home, where the parked cameras can see the setdown.
        parked = locate_staged_part(obs, scan.model, scan.setdown)
        if (parked is None or parked.error > 3.5
                or np.linalg.norm(parked.center[:2] - scan.setdown[0]) > .027):
            return [], None
        moves = _scan_path(q, scan.model, parked.center[:2])
        if moves:
            # A strong parked fit can justify one further close view if the first fails.
            center = parked.center[:2]
            return moves, replace(scan, expected=center, prior=parked, alternate=center,
                                  oblique=parked.error > 2.4, surveyed_setdown=True)
        return [], None

    frame = decode(obs['images']['wrist'])
    camera = wrist_camera(np.asarray(obs['proprio']['joint_pos']))
    foreground = neutral_foreground(frame)
    luminance = np.mean(frame, axis=2)
    choices = []
    for threshold in (118, 89, 68):
        shapes = silhouettes(foreground & (luminance > threshold))
        fit = fit_part('bolt', [(camera, shapes)], scan.fixture, (scan.expected, None),
                       camera, scan.model.geometry)
        if fit is not None and np.linalg.norm(fit.center[:2] - scan.expected) < .05:
            choices.append(fit)

    if choices:
        source = min(choices, key=lambda fit: fit.error)
        prior = scan.prior
        close_to_prior = prior is not None and np.linalg.norm(source.center - prior.center) < .025
        agreement = source.rotation[:, 0] @ prior.rotation[:, 0] if close_to_prior else 0.
        conflicting_polarity = close_to_prior and prior.error < 2.4 and agreement < -.86
        if close_to_prior and source.error > 3.4 and prior.error < 3.2 and agreement > .94:
            source = prior
        staged_heading_matches = (scan.setdown is None
                                  or source.rotation[:, 0] @ arm.z_rotation(np.deg2rad(scan.setdown[1]))[:, 0] > .93)
        if source.error <= 4.75 and not conflicting_polarity and staged_heading_matches:
            moves = _rotate_and_place(q, scan.fixture, source, scan.model, motion)
            if moves:
                return moves, None
            if (scan.oblique and scan.setdown is None and agreement > .95
                    and source.error < 3.2 and prior.error < 3.2):
                return _stage_for_regrasp(q, obs, scan, source, motion)

    if not scan.oblique:
        moves = _scan_path(q, scan.model, scan.alternate, .47)
        if moves:
            return moves, replace(scan, expected=scan.alternate, oblique=True)
    return [], None


def _stage_for_regrasp(q, obs, scan, source, motion):
    height = scan.model.geometry.heights['flat_bolt']
    moves, setdown = arm.lay_bolt_flat(q, source, motion, resting_height=height)
    if not moves:
        return [], None
    center, _ = setdown
    axis = .028 * source.rotation[:2, 0]
    footprint = (center - axis, center + axis)
    if np.min(arm.fixture_clearance(scan.fixture, np.array(footprint))) < .070:
        return [], None
    if len(clear_nut_setdowns(obs, footprint)) == len(footprint):
        if _commands_reach_waypoints(q, moves):
            return moves, replace(scan, setdown=setdown, prior=None)
        return [], None
    # Inspect the footprint directly when side views cannot show a clear landing.
    survey = _scan_path(q, scan.model, center, .62)
    if survey and _commands_reach_waypoints(q, survey):
        return survey, replace(scan, landing=(source, center))
    return [], None


def _landing_visible_and_clear(obs, model, source, center):
    camera = wrist_camera(np.asarray(obs['proprio']['joint_pos']))
    frame = decode(obs['images']['wrist'])
    axis = source.rotation[:2, 0]
    axis = axis / np.linalg.norm(axis)
    normal = np.array([-axis[1], axis[0]])
    half_length = .5 * np.ptp(model.geometry.vertices[:, 0]) + .022
    points = np.array([np.r_[center + u * axis + v * normal, arm.TABLE + z]
                       for u in (-half_length, half_length)
                       for v in (-.032, .032) for z in (0., .035)])
    projected = np.rint(camera.project(points)).astype(np.int32)
    if np.any(projected < [4, 4]) or np.any(projected >= [636, 356]):
        return False
    mask = np.zeros(frame.shape[:2], dtype=np.uint8)
    cv2.fillConvexPoly(mask, cv2.convexHull(projected), 1)
    inside = mask.astype(bool)
    blocked = cyan(frame) | neutral_foreground(frame)
    return np.count_nonzero(inside) >= 500 and np.mean(blocked[inside]) < .035


def _gripper_clearance(fixture, palm, wrist):
    y = np.array([-.025, -.025, .025, .025, -.039, -.039, .039, .039, -.030, -.030, .030, .030])
    x = np.tile([-.015, .015], 6)
    z = np.repeat([.048, .088, .134], 4)
    samples = np.column_stack((x, y, z)) @ wrist.T + palm
    low = samples[:, 2] < arm.BLOCK_TOP + .008
    return bool(np.all(arm.fixture_clearance(fixture, samples[low, :2]) > .007))


def _commands_reach_waypoints(q, waypoints):
    # Check the actual command interpolation between the PathBuilder's coarse safety samples.
    q = q.copy()
    for waypoint in waypoints:
        while np.max(np.abs(q - waypoint.q)) > 1e-5:
            delta = arm.step_towards(q, waypoint.q, waypoint.speed)
            if not np.any(delta):
                return False
            q += delta
    return True


def _rotate_and_place(q, fixture, source, model, motion):
    axis = source.rotation[:, 0]
    pivot = np.cross(axis, -arm.UP)
    pivot /= np.linalg.norm(pivot)
    rotate = arm.rotation_between(axis, -arm.UP)
    jaws = arm.yaw_for_opening(pivot, arm.frames(q)[5])
    reverse = jaws @ np.diag([-1., -1., 1.])
    length = np.ptp(model.geometry.vertices[:, 0])
    drop_center = fixture_transform(np.r_[arm.TRAY, arm.TABLE + _TRAY_FLOOR + length / 2 + .013],
                                    fixture)
    opening, preopen = (.41, .21) if model.size == 16 else (.51, .265)
    for tilt in _PICKUP_TILTS:
        for jaw_frame in (jaws, reverse):
            grip = Rotation.from_rotvec(-tilt * pivot).as_matrix() @ jaw_frame
            floor = arm.TABLE + .003 - arm.FINGERTIP_OFFSET * grip[2, 2] + .014 * abs(grip[2, 0])
            pick = source.center - .18 * model.length * axis - .124 * grip[:, 2]
            if floor > pick[2]:
                pick -= (floor - pick[2]) / -grip[2, 2] * grip[:, 2]
            drop = rotate @ grip
            clock = fixture[2] - atan2(drop[1, 2], drop[0, 2])
            offset = rotate @ (source.center - pick)
            for correction in _RELEASE_YAWS:
                yaw = arm.z_rotation(clock + correction)
                wrist = yaw @ drop
                release = drop_center - yaw @ offset
                if not _gripper_clearance(fixture, release, wrist):
                    continue
                try:
                    path = arm.transfer(q, pick, grip, release, wrist, motion['bolt_to_fixture']['close_steps'],
                                        opening, .22, approach_open=.74, preopen=preopen)
                except ValueError:
                    continue
                if _commands_reach_waypoints(q, path.moves):
                    return path.moves
    return []
