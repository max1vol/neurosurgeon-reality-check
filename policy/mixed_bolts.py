"""Place separate named bolts in the tray and a matching bore."""
from dataclasses import dataclass, replace
from math import pi
import re

import cv2
import numpy as np

from . import fasteners as arm
from .fixture_vision import SourcePose, fit_part
from .goal_vision import (SeatModel, bolt_fit_view_count, coarse_bolt_source, locate_surveyed_bolt,
                          observed_scene, seat_evidence, source_masks)
from .late_empty_retry import checked_leg
from .tray_pair import (MODELS, TrayPairScan, close_confirmation, competing_size_error, fit_near, focus,
                        place, steel_silhouettes, tray_slot_scores)
from .tray_nut import tray_goal_masks
from .vision import decode, wrist_camera, fixture_transform

TRAY_CLAUSE = re.compile(r"(?:put|place|move|set|lay) (?:the )?m(16|24|30) bolt (?:flat )?(?:in|into|inside) (?:the )?tray")
BORE_CLAUSE = re.compile(r"(?:put|place|move|set|seat|insert) (?:the )?m(16|24|30) bolt (?:in|into) "
                         r"(?:(?:its|the|a) )?(?:matching )?(?:m(16|24|30) )?(?:hole|bore)")
SINGLE_TRAY_CLAUSE = re.compile(
    r"(?:put|place|move|set|lay) (?:the )?m(?P<size>16(?:\s*[x×]\s*50)?|24(?:\s*[x×]\s*70)?) bolt"
    r"(?: flat)? (?:in|into|inside|to) (?:the )?tray\.?"
)


@dataclass(frozen=True)
class MixedBoltBore:
    fixture: np.ndarray
    seat: SeatModel
    tray_size: int
    tray: np.ndarray
    bore: np.ndarray
    background: dict[str, str]
    phase: str
    scan: TrayPairScan | None = None
    angle: int = 0
    observed: SourcePose | None = None
    possible_swap: bool = False
    confirmed_bore: SourcePose | None = None


def requested_bolts(instruction):
    clauses = [" ".join(clause.split()) for clause in re.split(r"[,;.]|\b(?:and|then)\b", instruction.lower())
               if clause.strip()]
    if len(clauses) != 2:
        return None
    tray_clause = TRAY_CLAUSE.fullmatch(clauses[0])
    bore_clause = BORE_CLAUSE.fullmatch(clauses[1])
    if tray_clause is None or bore_clause is None:
        return None
    tray_size, bolt_size = int(tray_clause[1]), int(bore_clause[1])
    bore_size = int(bore_clause[2]) if bore_clause[2] is not None else bolt_size
    model = MODELS[bolt_size] if tray_size != bolt_size and bolt_size == bore_size else None
    return tray_size, model


def requested_single_tray_bolt(instruction):
    match = SINGLE_TRAY_CLAUSE.fullmatch(" ".join(instruction.lower().split()))
    return int(match["size"][:2]) if match else None


def tray_match(fixture, views, size, minimum, *, parked=False):
    # The centered M30 extends beyond the visual crop used for short bolts.
    scores = tray_slot_scores(fixture, views, arm.TRAY, half_extent=.067 if size == 30 else .045)
    competing = max(score for other, score in scores.items() if other != size)
    if scores[size] >= minimum and scores[size] - competing >= .085:
        return True
    return (parked and size == 30 and scores[size] >= .60 and scores[size] > competing
            and parked_m30_length(fixture, views))


def parked_m30_length(fixture, views):
    if len(views) != 3:
        return False
    center = fixture_transform(np.r_[arm.TRAY, arm.TABLE], fixture)
    yaw = fixture[2]
    tray_axes = np.array([[-np.sin(yaw), np.cos(yaw)], [np.cos(yaw), np.sin(yaw)]])
    height = arm.TABLE + .004 + MODELS[30].geometry.heights["flat_bolt"]
    lengths, midpoints = [], []
    # The calibrated wrist and right camera both see the tray from above.
    masks = tray_goal_masks(fixture, (views[0], views[2]), arm.TRAY, half_extent=.067)
    for camera, observed, _ in masks:
        count, labels, stats, _ = cv2.connectedComponentsWithStats(observed.astype(np.uint8))
        if count < 2:
            return False
        areas = stats[1:, cv2.CC_STAT_AREA]
        largest = int(np.argmax(areas))
        if areas[largest] < 54 or areas[largest] < .90 * areas.sum():
            return False
        rows, cols = np.nonzero(labels == largest + 1)
        points = camera.on_plane(np.column_stack((cols, rows)), height)[:, :2]
        local = (points - center[:2]) @ tray_axes.T
        low, high = np.quantile(local, (.015, .985), axis=0)
        length, width = high - low
        midpoint = (high + low) / 2
        _, axes = np.linalg.eigh(np.cov(local.T))
        # An M24 is 85 mm long. Both projections need substantial extra length.
        if (not .103 <= length <= .150 or not .024 <= width <= .060
                or length < 1.9 * width or abs(axes[0, -1]) < .965
                or np.max(np.abs(midpoint)) > .025):
            return False
        lengths.append(length)
        midpoints.append(midpoint)
    return (abs(lengths[0] - lengths[1]) <= .030
            and np.linalg.norm(midpoints[0] - midpoints[1]) <= .025)


def matching_bore_goal(fixture, views, seat, strict):
    score = seat_evidence(seat, fixture, views)
    if score < .60:
        return False
    return not strict or all(score >= seat_evidence(other, fixture, views) + .15
                             for other in MODELS.values() if other.size != seat.size)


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


def begin_single_tray_bolt(q, obs, size, motion):
    fixture, views = observed_scene(obs)
    if fixture is None or not tray_match(fixture, views, size, .52):
        return [], None
    model = MODELS[size]
    masks = source_masks(views)
    source = fit_source(model, masks, fixture)
    if source is None:
        source = coarse_bolt_source(model, masks, fixture, ())
    if (source is None or source.mode != "flat_bolt"
            or arm.fixture_clearance(fixture, source.center[:2]) < (.085 if size == 16 else .105)):
        return [], None
    if parked_confirmed(source, model, masks, fixture):
        return place(q, fixture, size, source, arm.TRAY, motion), None
    moves = focus(q, source.center)
    if not moves or not checked_leg(q, moves[0], fixture):
        return [], None
    return moves, TrayPairScan(fixture, (size,), None, expected=source.center)


def finish_single_tray_bolt(q, obs, scan, motion):
    size, = scan.order
    source, observed, viewpoint = close_confirmation(obs, size, scan)
    if source is None:
        if scan.oblique:
            return [], None
        moves = focus(q, scan.expected, oblique=True)
        if not moves or not checked_leg(q, moves[0], scan.fixture):
            return [], None
        return moves, replace(scan, oblique=True, observation=observed, viewpoint=viewpoint)
    restore = park(q)
    if not restore or not checked_leg(q, restore[0], scan.fixture):
        return [], None
    moves = place(arm.HOME, scan.fixture, size, source, arm.TRAY, motion)
    return (restore + moves, None) if moves else ([], None)


def opposing_size_evidence(tray, bore, seat, fixture, masks):
    if (seat.size != 30 or tray.center[1] + .075 >= bore.center[1]
            or bolt_fit_view_count(tray, MODELS[16], masks) > 1
            or bolt_fit_view_count(bore, seat, masks) > 1):
        return False

    def supported_at(model, point):
        alternate = fit_near(model, masks, fixture, point, .080)
        return (alternate is not None and alternate.error < 4.15
                and np.linalg.norm(alternate.center[:2] - point[:2]) < .055
                and bolt_fit_view_count(alternate, model, masks) >= 2)

    # A partial silhouette can show that the putative M16 is bigger than
    # M16. Two wrist views still have to resolve its requested M30 size.
    return supported_at(MODELS[16], bore.center) and any(
        supported_at(model, tray.center) for model in (seat, MODELS[24]))


def begin(q, obs, tray_size, seat, motion):
    fixture, views = observed_scene(obs)
    if (fixture is None or not tray_match(fixture, views, tray_size, .52)
            or not matching_bore_goal(fixture, views, seat, strict=tray_size != 16)):
        return [], None
    masks = source_masks(views)
    tray_model = MODELS[tray_size]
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
            or arm.fixture_clearance(fixture, tray.center[:2]) < (.065 if tray_size == 16 else .105)
            or arm.fixture_clearance(fixture, bore.center[:2]) < .065):
        return [], None
    state = MixedBoltBore(fixture, seat, tray_size, tray.center, bore.center, obs["images"].copy(), "tray_placed")
    if tray_confirmed:
        moves = place(q, fixture, tray_size, tray, arm.TRAY, motion)
        return moves, state if moves else None
    moves = focus(q, tray.center)
    scan = TrayPairScan(fixture, (tray_size, seat.size), bore.center, expected=tray.center)
    swap = tray_size == 16 and opposing_size_evidence(tray, bore, seat, fixture, masks)
    return moves, replace(state, phase="tray_scan", scan=scan, possible_swap=swap) if moves else None


def park(q):
    builder = arm.PathBuilder(q)
    try:
        builder.target(arm.HOME, 1., 5, .21)
    except ValueError:
        return []
    return builder.moves


def wrist_bore(obs, state):
    source = locate_surveyed_bolt(obs, state.fixture, state.seat, state.bore)
    if (state.confirmed_bore is not None and (source is None or source.error >= 3.85
                                            or not agrees_with_confirmed_bore(source, state))):
        scan = TrayPairScan(state.fixture, (state.tray_size, state.seat.size), state.tray, expected=state.bore)
        confirmed, observed, _ = close_confirmation(obs, state.seat.size, scan)
        source = confirmed or observed
    if (source is None or not agrees_with_confirmed_bore(source, state)
            or source.error >= 3.85 or not separated(source.center, state.tray)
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


def retarget_large_bore(q, obs, state, views):
    if (state.tray_size != 24 or state.seat.size != 30 or state.angle != 0
            or state.confirmed_bore is not None or len(views) != 3 or obs["step"] >= 680
            or obs["proprio"]["gripper"] < .93):
        return [], None
    fixed = [(camera, steel_silhouettes(frame)) for camera, frame, _ in views[1:]]
    source = fit_source(state.seat, fixed, state.fixture, (state.tray, state.bore))
    if (source is None or not .075 < np.linalg.norm(source.center[:2] - state.bore[:2]) < .180
            or arm.fixture_clearance(state.fixture, source.center[:2]) < .105
            or not parked_confirmed(source, state.seat, fixed, state.fixture) or source.error >= 2.30):
        return [], None
    updated = replace(state, bore=source.center, confirmed_bore=source, observed=None)
    moves, _ = survey_bore(q, updated)
    camera = wrist_camera(np.asarray(obs["proprio"]["joint_pos"]))
    if (not moves or not checked_leg(q, moves[0], state.fixture)
            or np.linalg.norm(wrist_camera(moves[-1].q).origin - camera.origin) < .055):
        return [], None
    return moves, updated


def agreeing_views(current, previous, camera, earlier_camera, *, signed):
    if current is None or previous is None or earlier_camera is None:
        return False
    heading = current.rotation[:, 0] @ previous.rotation[:, 0]
    return (np.linalg.norm(current.center[:2] - previous.center[:2]) < .014
            and (heading if signed else abs(heading)) > .94
            and np.linalg.norm(camera - earlier_camera) >= .055)


def agrees_with_confirmed_bore(source, state):
    prior = state.confirmed_bore
    return (prior is None or (np.linalg.norm(source.center[:2] - prior.center[:2]) < .030
                              and source.rotation[:, 0] @ prior.rotation[:, 0] > .94))


def try_swapped_tray(obs, state):
    if not state.possible_swap:
        return None
    confirmed, observed, viewpoint = close_confirmation(obs, state.seat.size, state.scan)
    source = confirmed or observed
    if not state.scan.oblique:
        return source
    if not agreeing_views(source, state.observed, viewpoint, state.scan.viewpoint, signed=True):
        return None
    return min((source, state.observed), key=lambda pose: pose.error)


def retry_tray_scan(q, state, observed, viewpoint):
    moves = focus(q, state.tray, oblique=True)
    scan = replace(state.scan, observation=observed, viewpoint=viewpoint, oblique=True)
    return (moves, replace(state, scan=scan)) if moves else ([], None)


def finish(policy, obs, state):
    q = policy.commanded
    if obs["step"] >= 800:
        return [], None
    if state.phase in ("tray_scan", "swapped_tray_scan"):
        source, observed, viewpoint = close_confirmation(obs, state.tray_size, state.scan)
        if state.phase == "swapped_tray_scan":
            source = source or observed
            if not state.scan.oblique:
                return retry_tray_scan(q, replace(state, observed=source), observed, viewpoint) if source else ([], None)
            if not agreeing_views(source, state.observed, viewpoint, state.scan.viewpoint, signed=False):
                return [], None
            source = min((source, state.observed), key=lambda pose: pose.error)
        elif source is None:
            swapped = try_swapped_tray(obs, state)
            if not state.scan.oblique:
                return retry_tray_scan(q, replace(state, observed=swapped), observed, viewpoint)
            if swapped is None:
                return [], None
            moves = focus(q, state.bore)
            scan = TrayPairScan(state.fixture, state.scan.order, swapped.center, expected=state.bore)
            updated = replace(state, tray=state.bore, bore=swapped.center, scan=scan, observed=None,
                              phase="swapped_tray_scan", confirmed_bore=swapped)
            return (moves, updated) if moves else ([], None)
        restore = park(q)
        if not restore:
            return [], None
        moves = place(arm.HOME, state.fixture, state.tray_size, source, arm.TRAY, policy.motion)
        return (restore + moves, replace(state, tray=source.center, phase="tray_placed", observed=None)) if moves else ([], None)
    _, views = observed_scene(obs)
    if state.phase == "tray_placed":
        tray_views = [(camera, decode(state.background[name]), current)
                      for name, (camera, current, _) in zip(("wrist", "left", "right"), views)]
        if not tray_match(state.fixture, tray_views, state.tray_size, .38, parked=True):
            return [], None
        masks = source_masks(views)
        source = fit_source(state.seat, masks, state.fixture, (state.tray,))
        if (source is not None and agrees_with_confirmed_bore(source, state)
                and np.linalg.norm(source.center[:2] - state.bore[:2]) < .075):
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
        if fixed or agreed or state.confirmed_bore is not None:
            restore = park(q)
            return (restore + policy.matching_moves(arm.HOME, state.fixture, [(state.seat, source)]), None) if restore else ([], None)
    if source is None:
        changed, updated = retarget_large_bore(q, obs, state, views)
        if changed:
            return changed, updated
    if state.angle < 2:
        return survey_bore(q, replace(state, angle=state.angle + 1, observed=source or state.observed))
    return [], None
