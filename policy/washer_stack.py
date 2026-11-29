"""Fit a stationary upright M24 and a separate M33 washer from RGB."""
from dataclasses import dataclass, replace
from math import pi
import re

import numpy as np
from scipy.spatial.transform import Rotation

from . import fasteners as arm
from .fixture_vision import PartGeometry, fit_part, ring, silhouettes
from .goal_vision import SEATS, WASHER_GEOMETRY, WASHER_SEATS, observed_scene, source_masks
from .tray_nut import darker_nut_masks, nut_silhouette_errors, projected_mask
from .tray_vision import locate_table_washer
from .vision import cyan, decode, wrist_camera
from .washer_identity import corroborates_table_washer

MODEL = next(x for x in SEATS if x.kind == "bolt" and x.size == 24)
DOWN_SIDE = Rotation.from_rotvec([0., pi / 2, 0.]).as_matrix()


def standing_model(model):
    center_height = np.ptp(model.geometry.vertices[:, 0]) / 2
    return replace(model, geometry=PartGeometry(model.geometry.vertices @ DOWN_SIDE.T, {"flat_washer": center_height}))


STANDING = standing_model(MODEL)
RIVALS = tuple(standing_model(model) for model in SEATS if model.kind == "bolt" and model.size != 24)
WASHER = next(seat for seat in WASHER_SEATS if seat.size == 24)
WASHER_ROUND = ring(.030, 20)
SHAFT_ROUND = ring(.013, 16)
INTENT = re.compile(
    r"(?:place|put|slide|lower) (?:the )?(?:m33 )?washer "
    r"(?:on(?:to)?|over|around) (?:the )?(?:standing|upright) m24(?:\s*[x×]\s*70)? bolt\.?")


@dataclass(frozen=True)
class StackScan:
    aim: np.ndarray
    washer: np.ndarray
    parked_images: dict[str, str]
    first_view: tuple[str, list[float]] | None = None


def requested(instruction):
    return INTENT.fullmatch(" ".join(instruction.lower().split())) is not None


def steel_mask(image, tone):
    blue, _, red = image.astype(np.int16).transpose(2, 0, 1)
    return ~cyan(image) & (blue >= red - 5) & (np.mean(image, axis=2) > tone) & (np.ptp(image, axis=2) < 24)


def competing_bolt(source, fixture, masks, margin):
    for model in RIVALS:
        vertices = model.geometry.vertices @ source.rotation.T + source.center
        vertices[:, 2] += model.geometry.heights["flat_washer"] - STANDING.geometry.heights["flat_washer"]
        nearby = []
        for camera, shapes in masks:
            pixels = camera.project(vertices)
            center = (pixels.min(axis=0) + pixels.max(axis=0)) * .5
            local = [shape for shape in shapes if np.linalg.norm(shape.center - center) < 24.]
            nearby.append((camera, local))
        alternative = fit_part("bolt", nearby, fixture, (source.center[:2], None), geometry=model.geometry)
        if (alternative is None or alternative.error >= source.error + margin
                or np.linalg.norm(alternative.center[:2] - source.center[:2]) >= .039):
            continue
        support = nut_silhouette_errors(alternative, model, nearby)
        if len(support) >= 2 and support[1] < 3.65:
            return True
    return False


def standing_pose(fixture, views, aim=None):
    candidates = []
    for tone in (78, 93, 108) if aim is not None else (84, 100, 115):
        masks = [(camera, silhouettes(steel_mask(image, tone))) for camera, image, _ in views]
        source = fit_part("bolt", masks, fixture, geometry=STANDING.geometry)
        if (source is None or source.error > 3.1
                or arm.fixture_clearance(fixture, source.center[:2]) < .120
                or (aim is not None and np.linalg.norm(source.center[:2] - aim[:2]) > .045)):
            continue
        residuals = nut_silhouette_errors(source, STANDING, masks)
        if len(residuals) < 2 or residuals[1] >= 3.5:
            continue
        if competing_bolt(source, fixture, masks, .45):
            continue
        candidates.append(source)
    if not candidates:
        return None
    best = min(candidates, key=lambda candidate: candidate.error)
    agreeing = sum(np.linalg.norm(candidate.center[:2] - best.center[:2]) < .007 for candidate in candidates)
    return best if agreeing >= 2 else None


def second_wrist_pose(fixture, scan, second):
    views = [(wrist_camera(np.asarray(joints)), decode(image))
             for image, joints in (scan.first_view, second)]
    if np.linalg.norm(views[0][0].origin - views[1][0].origin) < .07:
        return None
    found = []
    for level in (114, 130, 143):
        masks = []
        for camera, frame in views:
            metal = ~cyan(frame) & (np.ptp(frame, axis=2) < 36) & (np.mean(frame, axis=2) > level)
            center = camera.project(scan.aim)
            nearby = [s for s in silhouettes(metal)
                      if np.linalg.norm(s.center - center) < 42. and s.radius >= 8.]
            masks.append((camera, nearby))
        source = fit_part("bolt", masks, fixture, geometry=STANDING.geometry)
        if (source is None or source.error >= 2.25
                or np.linalg.norm(source.center[:2] - scan.aim[:2]) >= .040
                or arm.fixture_clearance(fixture, source.center[:2]) < .120):
            continue
        support = nut_silhouette_errors(source, STANDING, masks)
        if len(support) != 2 or support[1] >= 2.4:
            continue
        if competing_bolt(source, fixture, masks, .75):
            continue
        found.append(source)
    if len(found) >= 2 and all(np.linalg.norm(x.center[:2] - found[0].center[:2]) < .004 for x in found[1:]):
        return min(found, key=lambda fit: fit.error)
    return None


def aim_from_left(fixture, views):
    camera, image, _ = views[1]
    masks = [(camera, silhouettes(steel_mask(image, 70)))]
    return fit_part("bolt", masks, fixture, geometry=STANDING.geometry)


def washer_goal_near_bolt(views, center):
    marks = 0
    face = center.copy()
    face[2] = arm.TABLE + .019
    annulus = face + np.column_stack((WASHER_ROUND, np.zeros(len(WASHER_ROUND))))
    shaft = face + np.column_stack((SHAFT_ROUND, np.zeros(len(SHAFT_ROUND))))
    for camera, current, goal in views:
        region = projected_mask(camera, annulus, current.shape[:2]) & ~projected_mask(camera, shaft, current.shape[:2])
        if np.count_nonzero(region) < 50:
            continue
        delta = np.mean(np.abs(current.astype(np.int16) - goal), axis=2)
        metal = (np.ptp(goal, axis=2) < 27) & (~cyan(goal)) & (np.mean(goal, axis=2) >= 47)
        marks += np.mean((metal & (delta >= 15))[region]) > .22
    return marks >= 2


def sightline(q, scan, fixture):
    from .late_empty_retry import checked_leg

    moves = arm.centered_survey(q, scan.aim, .284, ([.45, -.51], [.88, -.04]),
                                yaw=-pi / 3 if scan.first_view is not None else 0.)
    return moves if moves and checked_leg(q, moves[0], fixture) else []


def flat_washer_beats_nut(fixture, views, center):
    # A genuine disc can produce a cropped size match for a taller nut.
    for masks in (source_masks(views), darker_nut_masks(views)):
        pose = fit_part("nut", masks, fixture, (center, None), geometry=WASHER_GEOMETRY)
        if pose is None or pose.error >= .76 or np.linalg.norm(pose.center[:2] - center) >= .006:
            return False
        errors = nut_silhouette_errors(pose, WASHER, masks)
        if len(errors) < 2 or errors[1] >= .93:
            return False
    return True


def begin(q, obs, motion):
    fixture, views = observed_scene(obs)
    if fixture is None:
        return [], None
    washer = locate_table_washer(obs)
    if washer is None or arm.fixture_clearance(fixture, washer) < .115:
        return [], None
    if (not corroborates_table_washer(fixture, views, washer)
            and not flat_washer_beats_nut(fixture, views, washer)):
        return [], None
    confirmed = standing_pose(fixture, views)
    if confirmed is not None and washer_goal_near_bolt(views, confirmed.center):
        return transfer(q, fixture, washer, confirmed.center, motion), None
    estimate = aim_from_left(fixture, views)
    if (estimate is None or estimate.error > 4.40
            or arm.fixture_clearance(fixture, estimate.center[:2]) < .125
            or np.linalg.norm(washer - estimate.center[:2]) < .125):
        return [], None
    scan = StackScan(estimate.center, washer, obs["images"].copy())
    moves = sightline(q, scan, fixture)
    return (moves, scan) if moves else ([], None)


def finish(q, obs, scan, motion):
    fixture, parked = observed_scene(dict(obs, images=scan.parked_images))
    if fixture is None:
        return [], None
    view = obs["images"]["wrist"], obs["proprio"]["joint_pos"]
    if scan.first_view is None:
        wrist, frame = wrist_camera(np.asarray(view[1])), decode(view[0])
        source = standing_pose(fixture, [(wrist, frame, None), *parked[1:]], aim=scan.aim)
    else:
        source = second_wrist_pose(fixture, scan, view)
    if source is None or not washer_goal_near_bolt(parked, source.center):
        if scan.first_view is not None:
            return [], None
        again = replace(scan, first_view=view)
        moves = sightline(q, again, fixture)
        return (moves, again) if moves else ([], None)
    if arm.pickup_crosses_fixture(q, arm.HOME, 1., fixture, check_home=True):
        return [], None
    park = arm.PathBuilder(q)
    try:
        park.target(arm.HOME, 1., 5, .21)
    except ValueError:
        return [], None
    moves = transfer(arm.HOME, fixture, scan.washer, source.center, motion)
    return (park.moves + moves, None) if moves else ([], None)


def transfer(q, fixture, xy, target, motion, *, shaft_height=.085, thickness=.005, diameter=.060):
    if np.linalg.norm(xy - target[:2]) < .130:
        return []
    rotation = arm.yaw_for_opening(arm.z_rotation(fixture[2])[:, 0], arm.frames(q)[5])
    pick = np.r_[xy, arm.TABLE + .134]
    release = np.r_[target[:2], arm.TABLE + shaft_height + .0035 + .5 * thickness + .131]
    try:
        path = arm.transfer(q, pick, rotation, release, rotation, motion["close_steps"],
                            .77, .18, pickup_fixture=fixture)
    except ValueError:
        return []
    previous, opening = q, 1.
    for move in path.moves:
        span = max(.51, opening, move.gripper)
        if arm.pickup_crosses_fixture(previous, move.q, span, fixture, check_home=True):
            return []
        previous, opening = move.q, move.gripper
    checkpoint = path.lift_end - 1
    hold_range = (.39 * diameter / .060, .51 * diameter / .060)
    path.moves[checkpoint] = replace(path.moves[checkpoint], washer_hold_range=hold_range)
    return path.moves
