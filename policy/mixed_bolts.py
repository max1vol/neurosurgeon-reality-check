"""Place a named M16 in the tray before a separate named M24 or M30 bore bolt."""
from dataclasses import dataclass, replace
from math import pi
import re

import numpy as np

from . import fasteners as arm
from .fixture_vision import SourcePose, fit_part
from .goal_vision import (SeatModel, bolt_fit_view_count, coarse_bolt_source, locate_surveyed_bolt,
                          observed_scene, seat_evidence, source_masks)
from .tray_pair import (MODELS, TrayPairScan, close_confirmation, competing_size_error, focus,
                        place, tray_slot_scores)
from .vision import decode

TRAY_CLAUSE = re.compile(r"(?:put|place|move|set|lay) (?:the )?m16 bolt (?:flat )?(?:in|into|inside) (?:the )?tray")
BORE_CLAUSE = re.compile(r"(?:put|place|move|set|seat|insert) (?:the )?m(24|30) bolt (?:in|into) "
                         r"(?:(?:its|the|a) )?(?:matching )?(?:m(?:24|30) )?(?:hole|bore)")


@dataclass(frozen=True)
class MixedBoltBore:
    fixture: np.ndarray
    seat: SeatModel
    tray: np.ndarray
    bore: np.ndarray
    background: dict[str, str]
    phase: str
    scan: TrayPairScan | None = None
    angle: int = 0
    observed: SourcePose | None = None


def requested_bore(instruction):
    clauses = [" ".join(clause.split()) for clause in re.split(r"[,;.]|\b(?:and|then)\b", instruction.lower())
               if clause.strip()]
    if len(clauses) != 2 or TRAY_CLAUSE.fullmatch(clauses[0]) is None:
        return None
    match = BORE_CLAUSE.fullmatch(clauses[1])
    if match is None or len(set(re.findall(r"\bm(?:24|30)\b", clauses[1]))) != 1:
        return None
    return MODELS[int(match[1])]


def tray_match(fixture, views, minimum):
    scores = tray_slot_scores(fixture, views, arm.TRAY)
    return scores[16] >= minimum and scores[16] - max(scores[24], scores[30]) >= .085


def separated(a, b):
    return np.linalg.norm(a[:2] - b[:2]) >= .090


def fit_source(model, masks, fixture, excluded=()):
    source = fit_part("bolt", masks, fixture, geometry=model.geometry, exclude=excluded)
    if source is None or source.error >= 4.7:
        return None
    return source if all(separated(source.center, point) for point in excluded) else None


def parked_confirmed(source, model, masks, fixture):
    return (source is not None and source.error < 4.1
            and bolt_fit_view_count(source, model, masks) >= 2
            and competing_size_error(model.size, masks, fixture, source, .047, .039) >= source.error + .40)


def begin(q, obs, seat, motion):
    fixture, views = observed_scene(obs)
    if fixture is None or not tray_match(fixture, views, .52) or seat_evidence(seat, fixture, views) < .60:
        return False, [], None
    masks = source_masks(views)
    tray_model = MODELS[16]
    tray = fit_source(tray_model, masks, fixture)
    bore = fit_source(seat, masks, fixture)
    tray_confirmed = parked_confirmed(tray, tray_model, masks, fixture)
    if tray is not None and bore is not None and not separated(tray.center, bore.center):
        if tray_confirmed:
            bore = fit_source(seat, masks, fixture, (tray.center,))
        else:
            tray = fit_source(tray_model, masks, fixture, (bore.center,))
            tray_confirmed = parked_confirmed(tray, tray_model, masks, fixture)
    if bore is None and tray is not None:
        bore = coarse_bolt_source(seat, masks, fixture, (tray.center,))
    if tray is None and bore is not None:
        tray = coarse_bolt_source(tray_model, masks, fixture, (bore.center,))
    if (tray is None or bore is None or not separated(tray.center, bore.center)
            or min(arm.fixture_clearance(fixture, item.center[:2]) for item in (tray, bore)) < .065):
        return True, [], None
    state = MixedBoltBore(fixture, seat, tray.center, bore.center, obs["images"].copy(), "tray_placed")
    if tray_confirmed:
        moves = place(q, fixture, 16, tray, arm.TRAY, motion)
        return True, moves, state if moves else None
    moves = focus(q, tray.center)
    scan = TrayPairScan(fixture, (16, seat.size), bore.center, expected=tray.center)
    return True, moves, replace(state, phase="tray_scan", scan=scan) if moves else None


def park(q):
    builder = arm.PathBuilder(q)
    try:
        builder.target(arm.HOME, 1., 5, .21)
    except ValueError:
        return []
    return builder.moves


def wrist_bore(obs, state):
    source = locate_surveyed_bolt(obs, state.fixture, state.seat, state.bore)
    if (source is None or source.error >= 3.85 or not separated(source.center, state.tray)
            or arm.fixture_clearance(state.fixture, source.center[:2]) < .065):
        return None
    alternatives = [locate_surveyed_bolt(obs, state.fixture, model, source.center)
                    for size, model in MODELS.items() if size != state.seat.size]
    if any(other is not None and other.error < source.error + .60
           and np.linalg.norm(other.center[:2] - source.center[:2]) < .038 for other in alternatives):
        return None
    return source


def survey_bore(q, state):
    angles = (0., -pi / 3, -19 * pi / 36)
    moves = arm.centered_survey(q, state.bore, .27, ([.44, -.52], [.88, -.04]), yaw=angles[state.angle])
    return (moves, state) if moves else ([], None)


def finish(policy, obs, state):
    q = policy.commanded
    if obs["step"] >= 800:
        return [], None
    if state.phase == "tray_scan":
        source, observed, viewpoint = close_confirmation(obs, 16, state.scan)
        if source is None:
            if state.scan.oblique:
                return [], None
            moves = focus(q, state.tray, oblique=True)
            scan = replace(state.scan, observation=observed, viewpoint=viewpoint, oblique=True)
            return (moves, replace(state, scan=scan)) if moves else ([], None)
        restore = park(q)
        if not restore:
            return [], None
        moves = place(arm.HOME, state.fixture, 16, source, arm.TRAY, policy.motion)
        return (restore + moves, replace(state, tray=source.center, phase="tray_placed")) if moves else ([], None)
    _, views = observed_scene(obs)
    if state.phase == "tray_placed":
        tray_views = [(camera, decode(state.background[name]), current)
                      for name, (camera, current, _) in zip(("wrist", "left", "right"), views)]
        if not tray_match(state.fixture, tray_views, .38):
            return [], None
        masks = source_masks(views)
        source = fit_source(state.seat, masks, state.fixture, (state.tray,))
        if source is not None and np.linalg.norm(source.center[:2] - state.bore[:2]) < .075:
            if parked_confirmed(source, state.seat, masks, state.fixture) and source.error < 2.9:
                return policy.matching_moves(q, state.fixture, [(state.seat, source)]), None
            state = replace(state, bore=source.center)
        return survey_bore(q, replace(state, phase="bore_scan"))
    source = wrist_bore(obs, state)
    if source is not None:
        fixed = bolt_fit_view_count(source, state.seat, source_masks(views[1:]))
        old = state.observed
        agreed = (old is not None and np.linalg.norm(source.center[:2] - old.center[:2]) < .014
                  and source.rotation[:, 0] @ old.rotation[:, 0] > .94)
        if fixed or agreed:
            restore = park(q)
            return (restore + policy.matching_moves(arm.HOME, state.fixture, [(state.seat, source)]), None) if restore else ([], None)
    if state.angle < 2:
        return survey_bore(q, replace(state, angle=state.angle + 1, observed=source or state.observed))
    return [], None
