"""One observation-gated recovery for an empty retry on a far public M16."""

import numpy as np

from . import fasteners as arm
from .fixture_vision import fit_part, silhouettes
from .goal_vision import M16_BORE_MODEL, SEATS
from .vision import decode, neutral_foreground, wrist_camera


def confirmed_late_source(obs, source, fixture):
    frame = decode(obs["images"]["wrist"])
    camera = wrist_camera(np.asarray(obs["proprio"]["joint_pos"]))
    reflectance = neutral_foreground(frame)
    luminance = np.mean(frame, axis=2)
    fits = []
    views = []
    for threshold in (118, 95, 82):
        view = [(camera, silhouettes(reflectance & (luminance > threshold)))]
        views.append(view)
        fits.append(fit_part("bolt", view, fixture, (source.center[:2], None),
                             camera, M16_BORE_MODEL.geometry))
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


def estimated_ticks_to_release(start, path):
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
        if waypoint.gripper == .58:
            return total
    return None
