"""Place a named flat M24 nut in the tray before seating a named flat M30."""
from dataclasses import dataclass, replace
from math import atan2, cos, pi
import re

import numpy as np

from . import fasteners as arm
from . import mixed_bolts
from .fixture_vision import SourcePose, fit_part, silhouettes
from .goal_vision import (M30_POCKET_MODEL, coarse_nut_source, observed_scene, seat_evidence,
                          source_masks)
from .tray_nut import NUT_MODELS, nut_silhouette_errors, tray_goal_size
from .vision import decode, neutral_foreground, wrist_camera

TRAY_NUT = next(model for model in NUT_MODELS if model.size == 24)
POCKET_NUT = M30_POCKET_MODEL
MOVE = r"(?:put|place|move|set|lay|seat)"
TRAY_CLAUSE = re.compile(rf"{MOVE} (?:the )?m24 nut (?:flat )?(?:in|into|inside) (?:the )?tray")
POCKET_CLAUSE = re.compile(rf"{MOVE} (?:the )?m30 nut (?:in|into) (?:its |the |a )?"
                           r"(?:matching )?(?:m30 )?(?:hex )?pocket")


@dataclass(frozen=True)
class MixedNuts:
    fixture: np.ndarray
    tray: np.ndarray
    pocket: np.ndarray
    background: dict[str, str]
    phase: str
    angle: int = 0
    previous: SourcePose | None = None
    viewpoint: np.ndarray | None = None


def requested(instruction):
    clauses = [" ".join(clause.split()) for clause in re.split(r"[,;.]|\b(?:and|then)\b", instruction.lower())
               if clause.strip()]
    return (len(clauses) == 2 and TRAY_CLAUSE.fullmatch(clauses[0]) is not None
            and POCKET_CLAUSE.fullmatch(clauses[1]) is not None)


def separated(point, other):
    return np.linalg.norm(point[:2] - other[:2]) >= .085


def supported(source, model, masks, *, minimum=2, threshold=4.25):
    return (source is not None and source.mode == "flat_nut" and source.error < threshold
            and sum(value < threshold for value in nut_silhouette_errors(source, model, masks)) >= minimum)


def local_fits(fixture, masks, expected):
    return [(model, fit_part("nut", masks, fixture, geometry=model.geometry, staged=(expected[:2], None)))
            for model in NUT_MODELS]


def conflicting_size(source, model, fits, masks, *, minimum=2, larger_only=False, margin=.45):
    return any(other.size != model.size and (not larger_only or other.size > model.size)
               and candidate is not None and np.linalg.norm(candidate.center[:2] - source.center[:2]) < .026
               and candidate.error < source.error + margin
               and supported(candidate, other, masks, minimum=minimum)
               for other, candidate in fits)


def anchor(model, fixture, masks, excluded=()):
    source = fit_part("nut", masks, fixture, geometry=model.geometry, exclude=excluded)
    if source is not None and source.mode == "flat_nut" and conflicting_size(
            source, model, local_fits(fixture, masks, source.center), masks, larger_only=True):
        excluded = (*excluded, source.center)
        source = fit_part("nut", masks, fixture, geometry=model.geometry, exclude=excluded)
    if (source is None or source.mode != "flat_nut" or source.error >= 4.6
            or any(not separated(source.center, other) for other in excluded)):
        return None
    return source


def rough_tray_anchor(fixture, masks, pocket):
    filtered = []
    for camera, shapes in masks:
        if not shapes:
            continue
        centers = camera.on_plane(np.array([shape.center for shape in shapes]), pocket[2])
        filtered.append((camera, [shape for shape, center in zip(shapes, centers) if separated(center, pocket)]))
    source = coarse_nut_source(TRAY_NUT, filtered, fixture)
    if source is None or not separated(source.center, pocket):
        return None
    return replace(source, center=np.r_[source.center[:2], arm.TABLE + TRAY_NUT.geometry.heights["flat_nut"]])


def survey(q, state):
    point = state.tray if state.phase == "tray_scan" else state.pocket
    yaw = (0., -pi / 3, pi / 5)[state.angle]
    moves = arm.centered_survey(q, point, .262, ([.44, -.53], [.89, -.04]), yaw=yaw)
    return (moves, state) if moves else ([], None)


def begin(policy, obs):
    fixture, views = observed_scene(obs)
    if (fixture is None or tray_goal_size(fixture, views, arm.TRAY) != TRAY_NUT.size
            or seat_evidence(POCKET_NUT, fixture, views) < .62):
        return False, [], None
    masks = source_masks(views)
    # A clipped M30 can look smaller. Claim the larger outline before looking for M24.
    pocket = anchor(POCKET_NUT, fixture, masks)
    if pocket is None:
        return True, [], None
    tray = anchor(TRAY_NUT, fixture, masks, (pocket.center,)) or rough_tray_anchor(fixture, masks, pocket.center)
    if (tray is None or min(arm.fixture_clearance(fixture, source.center[:2]) for source in (tray, pocket)) < .075):
        return True, [], None
    state = MixedNuts(fixture, tray.center, pocket.center, obs["images"].copy(), "tray_scan")
    moves, state = survey(policy.commanded, state)
    return True, moves, state


def wrist_source(obs, state, views):
    camera = wrist_camera(np.asarray(obs["proprio"]["joint_pos"]))
    frame = decode(obs["images"]["wrist"])
    gray = np.mean(frame, axis=2)
    blue, _, red = frame.astype(np.int16).transpose(2, 0, 1)
    model, point, other = ((TRAY_NUT, state.tray, state.pocket) if state.phase == "tray_scan"
                           else (POCKET_NUT, state.pocket, state.tray))
    fixed = source_masks(views[1:])
    confirmed, strong = [], []
    for mask in (neutral_foreground(frame) & (gray > 100),
                 (gray > 87) & (blue >= red - 4) & (np.ptp(frame, axis=2) < 21)):
        shapes = silhouettes(mask)
        if not shapes:
            continue
        centers = camera.on_plane(np.array([shape.center for shape in shapes]), point[2])
        near = [shape for shape, center in zip(shapes, centers) if np.linalg.norm(center[:2] - point[:2]) < .062]
        wrist = [(camera, near)]
        fits = local_fits(state.fixture, wrist, point)
        source = next(candidate for other_model, candidate in fits if other_model.size == model.size)
        if (not supported(source, model, wrist, minimum=1, threshold=3.75)
                or np.linalg.norm(source.center[:2] - point[:2]) >= .043
                or not separated(source.center, other)
                or arm.fixture_clearance(state.fixture, source.center[:2]) < .075
                or conflicting_size(source, model, fits, wrist, minimum=1)):
            continue
        if supported(source, model, fixed, minimum=1, threshold=4.45):
            confirmed.append(source)
        if source.error < 3.15 and not conflicting_size(source, model, fits, wrist, minimum=1, margin=.70):
            strong.append(source)
    return (min(confirmed, key=lambda pose: pose.error, default=None),
            min(strong, key=lambda pose: pose.error, default=None), camera.origin)


def agreeing_views(current, previous, viewpoint, previous_viewpoint):
    if current is None or previous is None or previous_viewpoint is None:
        return False
    def heading(pose):
        return atan2(pose.rotation[1, 0], pose.rotation[0, 0])
    # A flat hex repeats its orientation every sixty degrees.
    return (np.linalg.norm(current.center[:2] - previous.center[:2]) < .012
            and cos(6 * (heading(current) - heading(previous))) > .65
            and np.linalg.norm(viewpoint - previous_viewpoint) >= .055)


def finish(policy, obs, state):
    if obs["step"] >= 820:
        return [], None
    q = policy.commanded
    _, views = observed_scene(obs)
    if not views:
        return [], None
    if state.phase == "tray_pick":
        moves = policy.move_tray_nut(state.fixture, TRAY_NUT, state.previous)
        return (moves, replace(state, phase="tray_placed", previous=None)) if moves else ([], None)
    if state.phase == "tray_placed":
        tray_views = [(camera, decode(state.background[name]), current)
                      for name, (camera, current, _) in zip(("wrist", "left", "right"), views)]
        if tray_goal_size(state.fixture, tray_views, arm.TRAY) != TRAY_NUT.size:
            return [], None
        return survey(q, replace(state, phase="pocket_scan", angle=0, viewpoint=None))
    source, strong, viewpoint = wrist_source(obs, state, views)
    if source is None and agreeing_views(strong, state.previous, viewpoint, state.viewpoint):
        source = strong
    if source is None:
        if state.angle >= 2:
            return [], None
        # Change the shadow direction while retaining any positively sized prior view.
        earlier = strong or state.previous
        origin = viewpoint if strong is not None else state.viewpoint
        return survey(q, replace(state, angle=state.angle + 1, previous=earlier, viewpoint=origin))
    restore = mixed_bolts.park(q)
    if not restore:
        return [], None
    if state.phase == "tray_scan":
        return restore, replace(state, tray=source.center, phase="tray_pick", previous=source)
    return restore + policy.matching_moves(arm.HOME, state.fixture, [(POCKET_NUT, source)]), None
