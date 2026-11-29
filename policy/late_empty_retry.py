"""One observation-gated recovery for an empty retry on a far public M16."""

from dataclasses import replace
from math import atan2, degrees

import numpy as np

from . import fasteners as arm
from .fixture_vision import fit_part, silhouettes
from .goal_vision import M16_BORE_MODEL, SEATS, observed_scene, source_masks
from .tray_nut import nut_silhouette_errors as silhouette_errors
from .tray_pair import fit_near
from .vision import decode, neutral_foreground, wrist_camera


def wrist_source_fits(obs, center, fixture):
    frame = decode(obs["images"]["wrist"])
    camera = wrist_camera(np.asarray(obs["proprio"]["joint_pos"]))
    reflectance = neutral_foreground(frame)
    luminance = np.mean(frame, axis=2)
    fits = []
    views = []
    for threshold in (118, 95, 82):
        view = [(camera, silhouettes(reflectance & (luminance > threshold)))]
        views.append(view)
        fits.append(fit_part("bolt", view, fixture, (center, None), camera, M16_BORE_MODEL.geometry))
    return camera, views, fits


def confirmed_oblique_source(obs, prior, stock, fixture):
    _, _, fits = wrist_source_fits(obs, prior.center[:2], fixture)
    selected, *alternatives = fits
    if (selected is None or selected.error >= 2.45
            or np.linalg.norm(selected.center[:2] - stock.center[:2]) >= .012
            or selected.rotation[:, 0] @ stock.rotation[:, 0] <= .98
            or arm.fixture_clearance(fixture, selected.center[:2]) <= .070):
        return None
    if any(fit is not None and fit.rotation[:, 0] @ selected.rotation[:, 0] <= .92
           and fit.error <= selected.error + .60 for fit in alternatives):
        return None
    return selected


def confirmed_late_source(obs, source, fixture):
    camera, views, fits = wrist_source_fits(obs, source.center[:2], fixture)
    if any(fit is None or fit.error >= 2.9 for fit in fits):
        return None
    selected, *others = fits
    if any(np.linalg.norm(selected.center[:2] - other.center[:2]) >= .006
           or selected.rotation[:, 0] @ other.rotation[:, 0] <= .98 for other in others):
        return None
    displacement = np.linalg.norm(selected.center[:2] - source.center[:2])
    if not .006 < displacement < .035 or arm.fixture_clearance(fixture, selected.center[:2]) <= .055:
        return None
    rival_geometry = next(part.geometry for part in SEATS if part.kind == "bolt" and part.size == 24)
    for index in (0, 2):
        larger = fit_part("bolt", views[index], fixture, (selected.center[:2], None), camera, rival_geometry)
        if (larger is not None and np.linalg.norm(larger.center[:2] - selected.center[:2]) < .023
                and abs(larger.rotation[:, 0] @ selected.rotation[:, 0]) > .84
                and larger.error <= fits[index].error + .25):
            return None
    return selected


def confirmed_staged_heading(obs, parked_images, prior, fixture):
    _, parked = observed_scene(dict(obs, images=parked_images))
    if len(parked) != 3:
        return None
    frame = decode(obs["images"]["wrist"])
    camera = wrist_camera(np.asarray(obs["proprio"]["joint_pos"]))
    foreground = neutral_foreground(frame) & (np.mean(frame, axis=2) > 118)
    views = [(camera, silhouettes(foreground))] + source_masks(parked[2:])
    return corroborated_staged_heading(views, prior, fixture, survey_camera=camera)


def corroborated_staged_wrist_heading(first, second, prior, fixture):
    views = []
    for image, joints in (first, second):
        frame = decode(image)
        camera = wrist_camera(np.asarray(joints))
        foreground = neutral_foreground(frame) & (np.mean(frame, axis=2) > 95)
        views.append((camera, silhouettes(foreground)))
    if np.linalg.norm(views[0][0].origin - views[1][0].origin) < .09:
        return None
    return corroborated_staged_heading(views, prior, fixture)


def corroborated_staged_heading(views, prior, fixture, *, survey_camera=None):
    axis = prior.rotation[:, 0]
    heading = degrees(atan2(axis[1], axis[0]))
    forward, reverse = [
        fit_part("bolt", views, fixture, (prior.center[:2], yaw), survey_camera, M16_BORE_MODEL.geometry)
        for yaw in (heading, heading + 180)
    ]
    if (forward is None or reverse is None or forward.error > 2.2
            or forward.error + .25 >= reverse.error or forward.rotation[:, 0] @ axis < .96
            or np.linalg.norm(forward.center[:2] - prior.center[:2]) > .020
            or arm.fixture_clearance(fixture, forward.center[:2]) < .075):
        return None
    for view in views:
        best = silhouette_errors(forward, M16_BORE_MODEL, [view])
        other = silhouette_errors(reverse, M16_BORE_MODEL, [view])
        if not best or not other or best[0] + .12 >= other[0]:
            return None
    medium = next(model for model in SEATS if model.kind == "bolt" and model.size == 24)
    rival = fit_near(medium, views, fixture, forward.center, .044)
    if (rival is not None and rival.error <= forward.error + .50
            and np.linalg.norm(rival.center[:2] - forward.center[:2]) < .030):
        return None
    return forward


def upright_staged_retry(q, source, fixture, motion, *, step=None):
    axis = source.rotation[:, 0]
    # Raise the flat shaft with a vertical approach, then turn it upright at transit height.
    grip = arm.yaw_for_opening(np.cross(axis, arm.UP), arm.frames(q)[5])
    pick = source.center - .010 * axis - .132 * grip[:, 2]
    pick[2] = max(pick[2], arm.TABLE + .142)
    drop = arm.rotation_between(axis, arm.UP) @ grip
    center = arm.fixture_transform(np.r_[arm.SMALL_BORE, arm.BLOCK_TOP + .044], fixture)
    release = center - drop @ (grip.T @ (source.center - pick))
    opening = .58
    span = .032 + .055 * opening
    pads = np.array([(x, y, z) for x in (-.018, .018) for y in (-span, span) for z in (.105, .141)])
    if np.min((release + pads @ drop.T)[:, 2]) < arm.BLOCK_TOP + .012:
        return []
    try:
        path = arm.transfer(q, pick, grip, release, drop, motion["close_steps"], opening, .20,
                            approach_open=.24, pickup_fixture=fixture)
    except ValueError:
        return []
    close = path.lift_start - 1
    path.moves.insert(close, replace(path.moves[close], gripper=.24, dwell=6))
    path.lift_start += 1
    path.lift_end += 1
    path.release_start += 1
    start, aperture = q, 1.
    for move in path.moves[:path.release_start]:
        if arm.pickup_crosses_fixture(start, move.q, max(aperture, move.gripper), fixture, check_home=True):
            return []
        start, aperture = move.q, move.gripper
    pickup = arm.BoltPickup(fixture, source, path.lift_end - path.lift_start, True)
    move = path.moves[path.lift_start]
    path.moves[path.lift_start] = replace(move, late_retry_pickup=pickup, verify_late_retry=True)
    if step is not None:
        ticks = estimated_ticks_to_release(q, path.moves)
        if ticks is None or step + ticks + 32 >= 1200 or not checked_leg(q, path.moves[0], fixture):
            return []
    return path.moves


def checked_leg(start, waypoint, fixture, opening=1.):
    if arm.pickup_crosses_fixture(start, waypoint.q, opening, fixture):
        return False
    span = .032 + .055 * opening
    pads = np.array([(x, y, z) for x in (-.018, .018) for y in (-span, span) for z in (.105, .141)])
    q = start.copy()
    for _ in range(200):
        if np.max(np.abs(q - waypoint.q)) <= 1e-5:
            return True
        delta = arm.step_towards(q, waypoint.q, waypoint.speed)
        if not np.any(delta):
            return False
        q += delta
        palm, rotation = arm.frames(q)[4:]
        if np.min((palm + pads @ rotation.T)[:, 2]) < arm.TABLE + .012:
            return False
    return False


def estimated_ticks_to_release(start, path, *, opening=.58):
    q = start.copy()
    total = 0
    for waypoint in path:
        for ticks in range(200):
            if np.max(np.abs(waypoint.q - q)) <= 1e-5:
                total += ticks + waypoint.dwell + 1
                break
            delta = arm.step_towards(q, waypoint.q, waypoint.speed)
            if not np.any(delta):
                return None
            q += delta
        else:
            return None
        if waypoint.gripper == opening:
            return total
    return total if opening is None else None
