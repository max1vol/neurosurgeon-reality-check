"""Reality Check schema-v3 policy with RGB localization and demonstration-fitted motion priors."""
from dataclasses import dataclass, replace
import json
from math import atan2, pi
import os
import re
from pathlib import Path

import numpy as np
from rc_sdk.policy import Policy
from scipy.spatial.transform import Rotation, Slerp

from .arm import HOME, TABLE, down, frames, safe, solve, step_towards, z_rotation
from .fixture_vision import SourcePose, locate_fixture_sources
from .goal_vision import (M16_BORE_MODEL, M30_POCKET_MODEL, SeatModel, alternate_bolt_setdowns,
                          bolt_is_nearer_tray, clear_nut_setdowns, coarse_bolt_source, confirmed_fixture_pair_views,
                          locate_matching_seats, locate_staged_part,
                          locate_surveyed_bolt, locate_surveyed_nut, matches_unordered_fixture_pair,
                          observed_scene, opposite_bolt_fit, ordered_fixture_reference, paired_long_bolt_survey_point,
                          separated_bolt_survey_angles, source_masks, visually_seated_m16)
from .held_nut import HeldNutModel
from .m16_rim import M16RimCalibration
from . import mixed_bolts, mixed_nuts, mixed_tray
from .mixed_goals import (confirm_mixed_bore, fit_mixed_bolt_survey, fit_reversed_mixed_bolt,
                          identify_mixed_washer_bore)
from .nut_yaw import held_nut_yaw
from .release_model import RELEASE_ADJUSTMENTS, M16DescentModel, ReleaseModel, release_features
from .tray_nut import (TrayNutSearch, confirm_flat_nut_from_fixed_views, confirm_staged_flat_nut, confirm_tray_nut,
                       identify_tray_nut, requested_tray_nut)
from .tray_pair import begin as begin_tray_pair, finish as finish_tray_pair, requested_pair
from .tray_vision import locate_block_washer, locate_edge_washer, locate_perched_bolt, locate_table_washer
from .vision import Part, fixture_transform, locate, wrist_camera
from . import washer_stack

TRAY = (-.0735, 0.)
SMALL_BORE = (.0072, .0035)
NUT_POCKET = (.07735, .07750)
BLOCK_TOP = TABLE + .115
GRASP_OFFSET = .106
FINGERTIP_OFFSET = .138
ZERO = np.zeros(6)
UP = np.array([0., 0., 1.])


@dataclass(frozen=True)
class NutRelease:
    fixture: np.ndarray
    destination: np.ndarray
    depth: float
    seat_yaw: float
    replace_count: int
    finish: np.ndarray
    park: bool
    corner_aperture: float


@dataclass(frozen=True)
class NutStage:
    fixture: np.ndarray
    center: np.ndarray
    remaining: list["Waypoint"]
    parked_images: dict[str, str] | None = None
    park_before_rescan: "Waypoint | None" = None
    inspection_fallback: "tuple[float, list[Waypoint]] | None" = None


@dataclass(frozen=True)
class BoreStage:
    fixture: np.ndarray
    seat: SeatModel
    expected: tuple[np.ndarray, float]
    remaining: list[tuple[SeatModel, SourcePose]]
    over_washer: bool = False


@dataclass(frozen=True)
class BoltSizeScan:
    fixture: np.ndarray
    items: list[tuple[SeatModel, SourcePose]]
    angles: tuple[int, int, int, int]
    view: int = 0
    confirmed: tuple[SourcePose, ...] = ()

    @property
    def index(self):
        return self.view // 2

    @property
    def yaw(self):
        return self.angles[self.view] * pi / 180


@dataclass(frozen=True)
class MatchingSourceScan:
    fixture: np.ndarray
    items: list[tuple[SeatModel, SourcePose]]
    index: int
    view: int = 0
    far_point: np.ndarray | None = None
    confirmed: SourcePose | None = None


@dataclass(frozen=True)
class FixtureScan:
    images: dict[str, str]
    fixture: np.ndarray
    sources: dict[str, SourcePose]
    staged: tuple[np.ndarray, float] | None
    focus: tuple[str, SourcePose] | None
    staged_oblique: bool = False


@dataclass(frozen=True)
class BoltPickup:
    fixture: np.ndarray
    source: SourcePose
    lift_count: int
    staged: bool
    retry_stage_at: tuple[float, float] | None = None


@dataclass(frozen=True)
class BoltRetry:
    pickup: BoltPickup
    opposite_end: bool
    parked_images: dict[str, str] | None = None
    high_views: tuple[tuple[str, list[float]], ...] | None = None


@dataclass
class WasherCarry:
    fixture: np.ndarray
    held_steps: int = 0
    empty_steps: int = 0


@dataclass(frozen=True)
class Waypoint:
    q: np.ndarray
    gripper: float
    dwell: int
    speed: float
    nut_release: NutRelease | None = None
    bolt_pickup: BoltPickup | None = None
    washer_lift_fixture: np.ndarray | None = None
    late_retry_pickup: BoltPickup | None = None
    verify_late_retry: bool = False
    m16_centering_limit: float = 0.
    washer_hold_range: tuple[float, float] | None = None
    settle_flat_nut_grasp: bool = False


def action(delta, gripper):
    return {"type": "joint_delta", "values": delta.tolist(), "gripper": float(gripper)}


def requested_skills(instruction, parts):
    text = instruction.lower()
    if "tray" in text and not any(k in text for k in ("bore", "hole", "pocket")):
        if len(parts) != 1:
            return []
        part = parts[0]
        if ("washer" in text and part.span <= .083 and part.top < TABLE + .032):
            return [("washer", "bolt_to_tray", part, TRAY)]
        if "bolt" in text and part.span >= .058:
            return [("bolt", "bolt_to_tray", part, TRAY)]
        return []
    if not all(term in text for term in ("bolt", "nut", "pocket")):
        return []
    if len(parts) == 1:
        part = parts[0]
        if .039 < part.width < .069 and part.span < part.width * 1.5:
            return [("nut", "nut_to_fixture", part, NUT_POCKET)]
        if .018 < part.width < .037 and .045 < part.span < .086 and part.span > part.width * 1.6:
            return [("bolt", "bolt_to_fixture", part, SMALL_BORE)]
        return []
    if len(parts) != 2:
        return []
    bolt, nut = sorted(parts, key=lambda part: part.span / max(part.width, .006), reverse=True)
    if bolt.span < .040 or nut.width < .022:
        return []
    return [
        ("nut", "nut_to_fixture", nut, NUT_POCKET),
        ("bolt", "bolt_to_fixture", bolt, SMALL_BORE),
    ]


class PathBuilder:
    def __init__(self, q):
        self.q = q.copy()
        self.moves = []

    def target(self, q, gripper, dwell, speed):
        if q is None or not all(safe(self.q + alpha * (q - self.q)) for alpha in np.linspace(0, 1, 9)):
            raise ValueError("waypoint unavailable within arm limits")
        self.q = q
        self.moves.append(Waypoint(q, gripper, dwell, speed))

    def pose(self, palm, rotation, gripper, speed, dwell=0):
        self.target(solve(self.q, palm, rotation), gripper, dwell, speed)

    def line(self, palm, rotation, gripper, speed):
        _, _, _, _, start, initial = frames(self.q)
        angle = Rotation.from_matrix(initial.T @ rotation).magnitude()
        count = int(max(1, np.ceil(np.linalg.norm(start - palm) / .055), np.ceil(angle / .20)))
        slerp = Slerp([0., 1.], Rotation.from_matrix(np.stack((initial, rotation))))
        for t in np.linspace(0., 1., count + 1)[1:]:
            self.pose(start + t * (palm - start), slerp(t).as_matrix(), gripper, speed)


def yaw_for_opening(opening, initial):
    yaw = atan2(opening[1], opening[0])
    candidates = [down(yaw), down(yaw + pi)]
    return min(candidates, key=lambda r: Rotation.from_matrix(initial.T @ r).magnitude())


def axis_orientation(part, kind):
    axis = part.axis.copy()
    if kind != "bolt":
        return axis
    if abs(axis[2]) > .43:
        return axis if axis[2] > 0 else -axis
    # A bolt head is wider than the shank at the other end.
    return axis if part.asymmetry >= 0 else -axis


def build_skill(q, fixture, item, priors, approach_tilt=0., *, align_washer=True, wall_opening=None,
                check_washer_lift=False, approach_open=1.):
    kind, skill, part, seat = item
    motion = priors[skill]
    speed = float(np.clip(motion["travel_m_s"], .12, .27))
    builder = PathBuilder(q)
    axis = axis_orientation(part, kind)
    initial = frames(q)[5]
    opening = np.array([-axis[1], axis[0], 0.])
    if wall_opening is not None:
        opening = wall_opening
    elif kind == "washer" and align_washer:
        # A round washer can be picked at its release angle.
        opening = np.array([-np.sin(fixture[2]), np.cos(fixture[2]), 0.])
    if kind == "bolt" and abs(axis[2]) > .70:
        opening = np.array([-np.sin(fixture[2]), np.cos(fixture[2]), 0.])
    if np.linalg.norm(opening) < .22:
        opening = initial[:, 1].copy()
    grip_rot = yaw_for_opening(opening, initial)
    pick = part.center.copy()
    if kind == "washer":
        pick[2] = part.center[2] + .131
    elif skill == "bolt_to_fixture":
        pivot = np.cross(axis, [0., 0., 1.])
        pivot /= np.linalg.norm(pivot)
        grip_rot = Rotation.from_rotvec(-approach_tilt * pivot).as_matrix() @ grip_rot
        point = part.center - .007 * axis
        pick = point - grip_rot[:, 2] * .114
    else:
        pick[2] = max(TABLE + FINGERTIP_OFFSET + .004, pick[2] + GRASP_OFFSET)
    above = pick + [0, 0, max(.095, min(.17, motion["lift_m"]))]
    if approach_open < 1.:
        builder.target(builder.q, approach_open, 12, speed)
    builder.pose(above, grip_rot, approach_open, speed)
    builder.line(pick, grip_rot, approach_open, min(speed, .115))
    builder.target(builder.q, 0., motion["close_steps"], speed)
    builder.line(above, grip_rot, 0., min(speed, .15))

    zone = fixture_transform(np.array([*seat, 0.]), fixture)
    if skill == "bolt_to_tray":
        tray_long = np.array([-np.sin(fixture[2]), np.cos(fixture[2]), 0.])
        if kind == "bolt":
            # Align the bolt's horizontal projection with the long dimension of the tray.
            open_at_drop = np.array([-tray_long[1], tray_long[0], 0.])
            drop_rot = yaw_for_opening(open_at_drop, grip_rot)
        else:
            drop_rot = grip_rot if wall_opening is not None else yaw_for_opening(tray_long, grip_rot)
        pick_offset = part.center[2] - pick[2]
        release_z = TABLE + (.035 if kind == "washer" else .022 + .5 * (part.top - part.bottom))
        release = np.array([*zone[:2], max(TABLE + .17, release_z - pick_offset)])
        if wall_opening is not None:
            release[2] = max(release[2], BLOCK_TOP + FINGERTIP_OFFSET + .012)
        elif part.flat_tray_release:
            # Leave extra clearance above the tray wall for the uncertain grasp offset.
            release[2] = max(release[2], TABLE + .022 + FINGERTIP_OFFSET + .09)
        elif kind == "bolt" and abs(axis[2]) > .60 and approach_tilt:
            tray_direction = tray_long if axis @ tray_long >= 0 else -tray_long
            rotation_axis = np.cross(axis, tray_direction)
            rotation_axis /= np.linalg.norm(rotation_axis)
            angle = np.arccos(np.clip(axis @ tray_direction, -1., 1.))
            drop_rot = Rotation.from_rotvec(approach_tilt * angle * rotation_axis).as_matrix() @ grip_rot
            held_offset = drop_rot @ grip_rot.T @ (part.center - pick)
            drop_height = .097 if approach_tilt > .80 else .072
            release = np.array([*zone[:2], TABLE + drop_height]) - held_offset
            release[2] = max(release[2], TABLE + .030 - FINGERTIP_OFFSET * drop_rot[2, 2])
            if abs(axis[2]) > .90 and part.span < .085:
                # A short upright silhouette can understate the offset of the held bolt.
                clearance = BLOCK_TOP + .012 - FINGERTIP_OFFSET * drop_rot[2, 2]
                release[2] = max(release[2], clearance)
            if approach_tilt > .80 and part.span >= .105:
                # A partly occluded long-bolt silhouette needs stronger evidence of overlap.
                open_jaws = np.array([[x, y, z] for x in (-.014, .014) for y in (-.075, .075)
                                      for z in (.115, FINGERTIP_OFFSET)])
                envelope = open_jaws @ drop_rot.T
                local = (envelope[:, :2] + release[:2] - fixture[:2]) @ z_rotation(fixture[2])[:2, :2]
                front_limit = -.038 if part.span >= .115 else -.035
                over_block = (local[:, 0] > front_limit) & (local[:, 0] < .137) & (np.abs(local[:, 1]) < .127)
                if np.any(over_block):
                    release[2] = max(release[2], BLOCK_TOP + .012 - np.min(envelope[over_block, 2]))
    elif kind == "nut":
        drop_rot = grip_rot
        release = np.array([*zone[:2], BLOCK_TOP + .150])
    else:
        # Transfer the shank to a head-up pose above the chamfer before releasing.
        if abs(axis[2]) < .83:
            desired_axis = np.array([0., 0., 1.])
            rot_axis = np.cross(axis, desired_axis)
            rot_axis /= np.linalg.norm(rot_axis)
            angle = np.arccos(np.clip(axis @ desired_axis, -1., 1.))
            drop_rot = Rotation.from_rotvec(angle * rot_axis).as_matrix() @ grip_rot
        else:
            drop_rot = grip_rot
        # The inclined grasp contacts the shank at the fingertip end of the pads.
        grasp_to_palm = -FINGERTIP_OFFSET * drop_rot[:, 2]
        release = np.array([*zone[:2], BLOCK_TOP + .039]) + grasp_to_palm

    carry_height = .143 if kind == "washer" else .205
    carried = np.array([*zone[:2], max(carry_height, release[2] + .085)])
    transit = above.copy()
    transit[2] = carried[2]
    builder.line(transit, grip_rot, 0., speed)
    if check_washer_lift:
        builder.moves[-1] = replace(builder.moves[-1], washer_lift_fixture=fixture)
    builder.line(carried, grip_rot, 0., speed)
    builder.line(carried, drop_rot, 0., min(speed, .12))
    builder.line(release, drop_rot, 0., min(speed, .095))
    release_open = 1. if skill == "bolt_to_tray" else .58 if kind == "bolt" else .76
    builder.target(builder.q, release_open, 19, speed)
    builder.line(carried, drop_rot, release_open, min(speed, .16))
    builder.target(HOME, 1., 7, speed)
    return builder.moves


def rotation_between(source, target):
    axis = np.cross(source, target)
    length = np.linalg.norm(axis)
    if length < 1e-6:
        return np.eye(3)
    angle = np.arctan2(length, source @ target)
    return Rotation.from_rotvec(axis * (angle / length)).as_matrix()


def fixture_clearance(fixture, xy):
    local = (xy - fixture[:2]) @ z_rotation(fixture[2])[:2, :2]
    block = np.clip(local, [-.026, -.115], [.125, .115])
    return np.linalg.norm(local - block, axis=-1)


def pickup_crosses_fixture(start, end, opening, fixture, *, check_home=False):
    if not check_home and np.max(np.abs(start - HOME)) < .01:
        return False
    span = .032 + .055 * opening
    pads = np.array([(x, y, z) for x in (-.018, 0., .018) for y in (-span, span)
                     for z in (.105, .141)])
    for fraction in np.linspace(0., 1., 31 if check_home else 15):
        palm, grip = frames(start + fraction * (end - start))[4:]
        projected = palm + pads @ grip.T
        low = projected[:, 2] < BLOCK_TOP + .010
        if np.any(fixture_clearance(fixture, projected[low, :2]) < .014):
            return True
    return False


def tray_pickup_overlaps_block(q, fixture, path, opening):
    for waypoint in path:
        if waypoint.gripper == 0.:
            break
        if pickup_crosses_fixture(q, waypoint.q, opening, fixture, check_home=True):
            return True
        q = waypoint.q
    return False


def clear_pickup_waypoint(start, hover, opening, fixture, pick):
    palm, grip = frames(start)[4:]
    for fraction in (.65, .85, 1.):
        xy = (1. - fraction) * palm[:2] + fraction * pick[:2]
        via = solve(start, np.r_[xy, max(.132, palm[2])], grip)
        if (via is not None and not pickup_crosses_fixture(start, via, opening, fixture)
                and not pickup_crosses_fixture(via, hover, opening, fixture)
                and all(safe(via + t * (hover - via)) for t in np.linspace(0, 1, 9))):
            return via
    raise ValueError("no clearance to the bolt pickup")


def transfer(q, pick, grip_rot, release, drop_rot, dwell, opening, speed, park=True, approach_open=1.,
             preopen=None, *, pickup_fixture=None, soft_m16_descent=False):
    builder = PathBuilder(q)
    above = pick + [.0, .0, .077]
    transit_height = max(.132, release[2] + .055, above[2])
    source_clear = np.array([*pick[:2], transit_height])
    goal_clear = np.array([*release[:2], transit_height])
    hover = solve(q, above, grip_rot)
    if (pickup_fixture is not None and hover is not None
            and pickup_crosses_fixture(q, hover, approach_open, pickup_fixture)):
        via = clear_pickup_waypoint(q, hover, approach_open, pickup_fixture, pick)
        builder.target(via, approach_open, 0, speed)
    builder.target(hover, approach_open, 0, speed)
    builder.line(pick, grip_rot, approach_open, .105)
    builder.target(builder.q, 0., dwell, speed)
    builder.lift_start = len(builder.moves)
    builder.line(source_clear, grip_rot, 0., .16)
    builder.lift_end = len(builder.moves)
    builder.line(goal_clear, drop_rot, 0., speed)
    builder.release_start = len(builder.moves)
    if soft_m16_descent:
        builder.line(release + [0., 0., .016], drop_rot, 0., .085)
        builder.line(release, drop_rot, 0., .040)
    else:
        builder.line(release, drop_rot, 0., .085)
    if preopen is not None:
        builder.target(builder.q, preopen, 7, speed)
    builder.target(builder.q, opening, 16, speed)
    builder.line(goal_clear, drop_rot, opening, .16)
    if park:
        builder.target(HOME, 1., 5, speed)
    return builder


def build_nut_path(q, fixture, source, motion, park=True, seat=NUT_POCKET, *, edge_approach_open=None):
    target = fixture_transform(np.r_[seat, TABLE + .134], fixture)
    seat_yaw = fixture[2] + pi / 2
    initial = frames(q)[5]
    normal = source.rotation[:, 2]
    approach_open = 1.
    if source.mode == "edge_nut":
        if edge_approach_open is not None:
            approach_open = edge_approach_open
        elif fixture_clearance(fixture, source.center[:2]) < .085:
            approach_open = .62
        if normal[0] < 0:
            normal = -normal
        closing = np.cross(normal, UP)
        base = yaw_for_opening(closing, initial)
        turns = (rotation_between(normal, -UP), rotation_between(normal, UP))
        choices = [(turn, Rotation.from_rotvec(-fraction * Rotation.from_matrix(turn).as_rotvec()).as_matrix() @ base)
                   for fraction in (.57, .44, .67) for turn in turns]
    else:
        base = yaw_for_opening(source.rotation[:, 0], initial)
        choices = [(np.eye(3), base)]
        if tuple(seat) == NUT_POCKET:
            def pad_clearance(grip, half_span):
                pads = np.array([[x, y] for x in (-.021, 0., .021) for y in (-half_span, half_span)])
                projected = source.center[:2] + pads @ grip[:2, :2].T
                return np.min(fixture_clearance(fixture, projected))

            if pad_clearance(base, .075) < .008:
                # The hex flats give three equivalent grasps. Keep the open pads outside the fixture.
                approach_open = .60
                alternatives = [base, z_rotation(-pi / 3) @ base, z_rotation(pi / 3) @ base]
                alternatives.sort(key=lambda grip: pad_clearance(grip, .051), reverse=True)
                choices = [(np.eye(3), grip) for grip in alternatives]
    for turn, grip in choices:
        flat = turn @ source.rotation
        yaw = atan2(flat[1, 0], flat[0, 0])
        correction = (seat_yaw - yaw + pi / 6) % (pi / 3) - pi / 6
        drop = z_rotation(correction) @ turn @ grip
        pick_depth = .116 if source.mode == "edge_nut" else .129
        release_depth = .121 if source.mode == "edge_nut" else .127
        pick = source.center - pick_depth * grip[:, 2]
        release = target - release_depth * drop[:, 2]
        try:
            path = transfer(q, pick, grip, release, drop, motion["close_steps"], .77, .23,
                            park=park, approach_open=approach_open)
        except ValueError:
            continue
        if seat == NUT_POCKET:
            if source.mode == "flat_nut" and approach_open == 1. and fixture_clearance(fixture, source.center[:2]) >= .10:
                close = path.lift_start - 1
                path.moves[close] = replace(path.moves[close], settle_flat_nut_grasp=True)
            cut = path.release_start
            corner_aperture = .378 if source.mode == "edge_nut" else .394
            switch = NutRelease(fixture, target, release_depth, seat_yaw,
                                len(path.moves) - cut, path.q, park, corner_aperture)
            path.moves[cut] = replace(path.moves[cut], nut_release=switch)
        return path.moves
    return []


def tip_nut(q, fixture, source):
    direction = source.rotation[:, 2].copy()
    direction[2] = 0.
    direction /= np.linalg.norm(direction)
    if direction[:2] @ (source.center[:2] - fixture[:2]) < 0:
        direction *= -1.
    center = source.center[:2] + .036 * direction[:2]
    # Keep the flattened nut within reach of the pickup and wrist survey.
    if center[0] > .89:
        return [], None
    # Start closer to the nut when the fixture limits room behind it.
    for setback in (.046, .035, .028):
        stroke = source.center[:2] + np.linspace(-setback, .055, 9)[:, None] * direction[:2]
        if np.min(fixture_clearance(fixture, stroke)) >= .030:
            break
    else:
        return [], None
    pose = source.center + (.017 + FINGERTIP_OFFSET) * UP
    start = pose - setback * direction
    end = pose + .009 * direction
    above = np.array([0., 0., .085])
    palm, rotation = frames(q)[4:]
    grip = yaw_for_opening(direction, rotation)
    builder = PathBuilder(q)
    try:
        if palm[2] < .13:
            builder.line(np.array([*palm[:2], .13]), rotation, .02, .16)
        builder.pose(start + above, grip, .02, .19)
        builder.line(start, grip, .02, .105)
        builder.line(end, grip, .02, .035)
        builder.line(end + above, grip, .02, .12)
        builder.target(HOME, 1., 10, .20)
    except ValueError:
        return [], None
    return builder.moves, center


def build_washer_seat(q, fixture, source, seat, motion, *, low_release=False):
    grip = yaw_for_opening(z_rotation(fixture[2])[:, 0], frames(q)[5])
    pick = np.r_[source.center[:2], TABLE + .134]
    release_height = .132 if low_release else .143
    release = fixture_transform(np.r_[seat, BLOCK_TOP + release_height], fixture)
    if low_release:
        # Compensate for the offset of a washer held by this grasp.
        release += (.0025, -.001, 0.)
    try:
        return transfer(q, pick, grip, release, grip, motion["close_steps"], .78, .22,
                        preopen=None if low_release else .49).moves
    except ValueError:
        return []


def survey_moves(q, palm, rotation=None):
    builder = PathBuilder(q)
    try:
        builder.pose(palm, frames(HOME)[5] if rotation is None else rotation, 1., .21, 8)
    except ValueError:
        return []
    return builder.moves


def centered_survey(q, point, height, limits, *, yaw=0.):
    home, rotation = frames(HOME)[4:]
    if yaw:
        rotation = z_rotation(yaw) @ rotation
    reference = solve(HOME, np.r_[home[:2], height], rotation)
    if reference is None:
        return []
    pixels = np.array([[319.5, 179.5]])
    center = wrist_camera(reference).on_plane(pixels, point[2])[0, :2]
    xy = np.clip(point[:2] + home[:2] - center, *limits)
    return survey_moves(q, np.r_[xy, height], rotation)


def distant_bolt_needs_survey(bolt):
    return bolt is not None and bolt.center[1] < -.43 and bolt.error > 1.65


def edge_nut_needs_survey(nut):
    return nut is not None and nut.mode == "edge_nut" and nut.error > 2.9


def align_nut_release(q, plan, aperture, adjustment=RELEASE_ADJUSTMENTS[0], held_offset=None, *, measured_yaw=None):
    # The closed aperture distinguishes a pinch on opposing flats from a
    # pinch on corners. The two alignments for the pocket differ by 30 degrees.
    palm, rotation = frames(q)[4:]
    opening_yaw = atan2(rotation[1, 1], rotation[0, 1])
    desired = plan.seat_yaw + (pi / 6 if aperture >= plan.corner_aperture else 0.)
    if measured_yaw is not None:
        desired, opening_yaw = plan.seat_yaw, measured_yaw
    shift = (desired - opening_yaw + pi / 6) % (pi / 3) - pi / 6
    if abs(shift) < .025:
        shift = 0.
    if aperture < .24 or (shift == 0. and adjustment == RELEASE_ADJUSTMENTS[0] and held_offset is None):
        return []
    drop = z_rotation(shift) @ rotation
    release = plan.destination + adjustment - plan.depth * drop[:, 2]
    if held_offset is not None:
        release[:2] -= drop[:2, :2] @ held_offset
    high = np.array([*release[:2], palm[2]])
    builder = PathBuilder(q)
    try:
        builder.line(high, drop, 0., .16)
        builder.line(release, drop, 0., .085)
        builder.target(builder.q, .77, 16, .23)
        builder.line(high, drop, .77, .16)
        builder.target(plan.finish, 1. if plan.park else .77, 5 if plan.park else 0, .23)
    except ValueError:
        return []
    return builder.moves


def build_large_bore_path(q, fixture, source, priors, seat):
    axis = source.rotation[:, 0]
    turn = rotation_between(axis, UP)
    pivot = np.cross(axis, UP)
    pivot /= np.linalg.norm(pivot)
    base = yaw_for_opening(pivot, frames(q)[5])
    # Place the long shank in the chamfer before releasing the jaws.
    destination = fixture_transform(np.r_[seat, BLOCK_TOP + .041], fixture)
    for tilt in (.87, .96, 1.03, .68, .49, .36):
        for opening in (base, base @ np.diag([-1., -1., 1.])):
            grip = Rotation.from_rotvec(-tilt * pivot).as_matrix() @ opening
            upright = turn @ grip
            pick = source.center - .007 * axis - .114 * grip[:, 2]
            floor = TABLE + .002 - FINGERTIP_OFFSET * grip[2, 2] + .0135 * abs(grip[2, 0])
            if pick[2] < floor:
                pick -= ((floor - pick[2]) / -grip[2, 2]) * grip[:, 2]

            # Axial rotation keeps the bolt upright while giving the wrist
            # room to approach the hole from the open side of the fixture.
            approaches = []
            for yaw in (0., pi, -pi / 2, pi / 2):
                drop = z_rotation(yaw) @ upright
                release = destination - .122 * drop[:, 2]
                horizontal = drop[:2, 2]
                release[:2] -= .006 * horizontal / np.linalg.norm(horizontal)
                cost = abs(yaw) * (.9 / pi) + 5. * np.linalg.norm(release[:2] - [.60, -.14])
                approaches.append((cost, release, drop))
            for _, release, drop in sorted(approaches, key=lambda approach: approach[0]):
                try:
                    return transfer(q, pick, grip, release, drop, priors["bolt_to_fixture"]["close_steps"],
                                    .60, .24, approach_open=.82, preopen=.29).moves
                except ValueError:
                    continue
    return []


def build_bore_path(q, fixture, source, priors, staged=False, seat=SMALL_BORE, shaft_length=.050,
                    *, check_pickup=False, retry=False, over_washer=False,
                    late_retry=False, verify_late_retry=False, soft_m16_descent=False, terminal_yaw=0., terminal_offset=None):
    if shaft_length > .09:
        return build_large_bore_path(q, fixture, source, priors, seat)
    approach_open = .41 if retry else .45 if staged else 1.
    if approach_open == 1. and shaft_length <= .06 and fixture_clearance(fixture, source.center[:2]) < .14:
        # The open outer links can catch the fixture at a tilted pickup.
        approach_open = .57
    # Grip the straight part of the short shaft farther from the head after staging.
    grasp_offset = .013 if staged and shaft_length <= .06 else .007
    grasp_depth = .119 if retry else .114
    axis = source.rotation[:, 0]
    turn = rotation_between(axis, UP)
    pivot = np.cross(axis, UP)
    pivot /= np.linalg.norm(pivot)
    base = yaw_for_opening(pivot, frames(q)[5])
    for height, clear_table in ((.031, True), (.039, False)) if staged else ((.039, False), (.031, True)):
        extra_height = min((shaft_length - .050) / 2, .010)
        release_height = BLOCK_TOP + height + extra_height
        if over_washer:
            release_height -= .008
        destination = fixture_transform(np.r_[seat, release_height], fixture)
        if terminal_offset is not None:
            destination[:2] += terminal_offset
        for opening in (base, base @ np.diag([-1., -1., 1.])):
            for tilt in (.49, .68, .36, .87, .96, 1.03):
                grip = Rotation.from_rotvec(-tilt * pivot).as_matrix() @ opening
                drop = z_rotation(terminal_yaw) @ turn @ grip if terminal_yaw else turn @ grip
                pick = source.center - grasp_offset * axis - grasp_depth * grip[:, 2]
                floor = TABLE + .001 - FINGERTIP_OFFSET * grip[2, 2] + .0135 * abs(grip[2, 0])
                if clear_table and pick[2] < floor:
                    pick -= ((floor - pick[2]) / -grip[2, 2]) * grip[:, 2]
                depth = .127 if shaft_length > .06 else FINGERTIP_OFFSET
                release = destination - depth * drop[:, 2]
                try:
                    path = transfer(q, pick, grip, release, drop, priors["bolt_to_fixture"]["close_steps"],
                                    .58, .22, approach_open=approach_open,
                                    pickup_fixture=fixture if check_pickup and not staged else None,
                                    soft_m16_descent=soft_m16_descent)
                except ValueError:
                    continue
                if terminal_yaw:
                    before_descent = path.moves[:path.release_start]
                    starts = [q, *(move.q for move in before_descent[:-1])]
                    if any(pickup_crosses_fixture(start, move.q, move.gripper, fixture, check_home=True)
                           for start, move in zip(starts, before_descent)):
                        continue
                if (check_pickup and not retry and not over_washer and not terminal_yaw
                        and tuple(seat) == SMALL_BORE and shaft_length == .050):
                    index = next(i for i, move in enumerate(path.moves) if move.gripper == .58)
                    # Use a narrower optical residual envelope after regrasping a staged bolt.
                    maximum_offset = .0015 if staged else .005
                    path.moves[index] = replace(path.moves[index], m16_centering_limit=maximum_offset)
                if check_pickup or late_retry or verify_late_retry:
                    index = path.lift_start
                    pickup = BoltPickup(fixture, source, path.lift_end - index, staged)
                    path.moves[index] = replace(path.moves[index],
                                                bolt_pickup=pickup if check_pickup else None,
                                                late_retry_pickup=pickup if late_retry or verify_late_retry else None,
                                                verify_late_retry=verify_late_retry)
                return path.moves
    return []


def lay_bolt_flat(q, source, priors, resting_height=.010, *, spots=((.525, -.29), (.548, -.26), (.565, -.35)),
                  verify_fixture=None, retry_empty_stage=False):
    axis = source.rotation[:, 0]
    initial = frames(q)[5]
    flat_axis = axis.copy()
    flat_axis[2] = 0.
    if np.linalg.norm(flat_axis) < .1:
        flat_axis = source.rotation[:, 1].copy()
        flat_axis[2] = 0.
    flat_axis /= np.linalg.norm(flat_axis)
    grip = yaw_for_opening(np.cross(flat_axis, UP), initial)
    if source.mode in ("leaning_bolt", "standing_bolt"):
        # Open above the table with the head still tilted down. The wrist
        # housing stays clear while the bolt settles onto its side.
        set_down_axis = np.sqrt(1.0 - .42 ** 2) * flat_axis - .42 * UP
        drop = rotation_between(axis, set_down_axis) @ grip
        lift = .040
        depth = .124
    else:
        # Relocate bolts whose side-on grasp would exceed the arm envelope.
        set_down_axis = flat_axis
        drop = grip
        lift = .017
        # Lower the pads for a better pinch on distant bolts lying flat on the table.
        depth = .132 if source.center[1] < -.40 else .137
    for x, y in spots:
        # Put the leaning bolt on its side in the free area beside the fixture.
        flat_center = np.array([x, y, TABLE + resting_height])
        pick = source.center - .008 * axis - depth * grip[:, 2]
        release = flat_center + lift * UP - .008 * set_down_axis - depth * drop[:, 2]
        pad_floor = FINGERTIP_OFFSET * drop[2, 2] - .018 * abs(drop[2, 0])
        release[2] = max(release[2], TABLE + .009 - pad_floor)
        try:
            first = transfer(q, pick, grip, release, drop, priors["bolt_to_fixture"]["close_steps"],
                             .50, .20)
        except ValueError:
            continue
        if verify_fixture is not None:
            index = first.lift_start
            pickup = BoltPickup(verify_fixture, source, first.lift_end - index, True,
                                (x, y) if retry_empty_stage else None)
            first.moves[index] = replace(first.moves[index], late_retry_pickup=pickup,
                                         verify_late_retry=not retry_empty_stage)
        heading = np.degrees(atan2(flat_axis[1], flat_axis[0]))
        return first.moves, (flat_center[:2], heading)
    return [], None


class FastenerPolicy(Policy):
    route_fixture_pairs = True

    def load(self):
        path = Path(os.environ.get("RC_WEIGHTS_DIR", "/weights")) / "motion.json"
        model = json.loads(path.read_text())
        if model.get("version") != 1:
            raise ValueError("motion.json requires version 1")
        self.motion = model["skills"]
        for skill in ("bolt_to_tray", "bolt_to_fixture", "nut_to_fixture"):
            fields = self.motion[skill]
            if (not .04 <= fields["lift_m"] <= .5 or not .01 <= fields["travel_m_s"] <= .7
                    or not 8 <= fields["close_steps"] <= 20):
                raise ValueError(f"invalid motion priors for {skill}")
        pose_file = path.with_name("bolt_pose.json")
        self.pose_model = None
        if pose_file.is_file():
            model = json.loads(pose_file.read_text())
            mean, scale, beta = (np.asarray(model[key], dtype=float)
                                 for key in ("mean", "scale", "beta"))
            if (model.get("version") != 1 or mean.shape != (11,) or scale.shape != (11,)
                    or beta.shape != (12,) or np.any(scale <= 0)
                    or not all(np.isfinite(values).all() for values in (mean, scale, beta))):
                raise ValueError("invalid bolt pose model")
            self.pose_model = lambda features: np.dot((features - mean) / scale, beta[:11]) + beta[-1] >= 0
        release_file = path.with_name("nut_release.json")
        self.release_model = ReleaseModel.load(release_file) if release_file.is_file() else None
        held_file = path.with_name("held_nut.json")
        self.held_nut_model = HeldNutModel.load(held_file) if held_file.is_file() else None
        descent_file = path.with_name("m16_descent.json")
        self.m16_descent = M16DescentModel.load(descent_file) if descent_file.is_file() else None
        rim_file = path.with_name("m16_rim.json")
        self.m16_rim = M16RimCalibration.load(rim_file) if rim_file.is_file() else None
        self.episode_id = None
        self.fixture_pair_route = False
        self.ordered_fixture_reference = None
        self.ordered_fixture = None
        self.ordered_nut_pending = False

    def nut_release_action(self, q, release, aperture):
        if self.release_model is None:
            return 0
        features = release_features(q, release.destination, release.seat_yaw, release.depth, aperture)
        return self.release_model.select(features)

    def plan(self, obs, initial_right=None):
        instruction = obs["instruction"].lower()
        task_id = obs.get("task_id")
        if self.ordered_fixture_reference:
            return self.plan_ordered_fixture(obs)
        if washer_stack.requested(instruction):
            if initial_right is not None:
                return []
            moves, self.washer_stack_scan = washer_stack.begin(self.commanded, obs, self.motion["bolt_to_tray"])
            return moves
        shared_tray_size = mixed_tray.requested(instruction) if "tray" in instruction and "washer" in instruction else None
        if shared_tray_size is not None:
            if initial_right is not None:
                return []
            moves, self.mixed_tray = mixed_tray.begin(self.commanded, obs, shared_tray_size, self.motion)
            return moves
        if "tray" in instruction and requested_pair(instruction):
            if initial_right is not None:
                return []
            moves, self.tray_pair_scan = begin_tray_pair(self.commanded, obs, self.motion)
            return moves
        if "tray" in instruction:
            named_size = mixed_bolts.requested_single_tray_bolt(instruction)
            if named_size is not None:
                if initial_right is not None:
                    return []
                moves, self.named_tray_bolt = mixed_bolts.begin_single_tray_bolt(
                    self.commanded, obs, named_size, self.motion)
                return moves
            roles = mixed_bolts.requested_bolts(instruction)
            if roles is not None:
                tray_size, seat = roles
                if initial_right is not None or seat is None:
                    return []
                moves, self.mixed_bolt_bore = mixed_bolts.begin(self.commanded, obs, tray_size, seat, self.motion)
                return moves
        mixed_nut_seat = mixed_nuts.requested(instruction) if "tray" in instruction else None
        if initial_right is None and mixed_nut_seat is not None:
            recognized, moves, self.mixed_nuts = mixed_nuts.begin(self, obs, mixed_nut_seat)
            if recognized:
                return moves
        nut_size = requested_tray_nut(instruction) if "nut" in instruction and "tray" in instruction else None
        if nut_size is not None:
            return self.plan_tray_nut(obs, nut_size) if initial_right is None else []
        if (task_id and task_id not in ("bolt_to_tray", "bolt_and_nut_to_fixture")
                and any(term in instruction for term in ("hole", "bore", "pocket", "hex"))):
            if initial_right is not None:
                return []
            recognized, mixed = identify_mixed_washer_bore(obs)
            if recognized:
                return self.start_mixed_washer_bore(mixed)
            return self.matching_seat_moves(obs)
        if initial_right is None and all(word in instruction for word in ("bolt", "nut", "pocket")):
            fixture, sources = locate_fixture_sources(obs)
            bolt = sources.get("bolt")
            uncertain_nut = edge_nut_needs_survey(sources.get("nut"))
            if fixture is not None and (len(sources) < 2 or distant_bolt_needs_survey(bolt) or uncertain_nut):
                survey = self.survey_fixture(obs, fixture, sources)
                if survey:
                    return survey
            moves = self.fixture_moves(fixture, sources, obs)
            if moves:
                return moves
        fixture, targets = locate(obs, initial_right, self.pose_model)
        # The normal stereo crop misses tall bolts at the far edge of the table.
        far_bolt = False
        if initial_right is None and fixture is not None and not targets and re.fullmatch(
                r"(?:put|place|move) (?:the )?bolt (?:in|into|to) (?:the )?tray\.?",
                " ".join(instruction.split())):
            _, far = locate(obs, pose_model=lambda _: True, expanded_source=True)
            targets = [p for p in far if p.center[1] < -.435 and abs(p.axis[2]) >= .90
                       and p.span > .075 and fixture_clearance(fixture, p.center[:2]) > .105]
            far_bolt = bool(targets)
        if initial_right is not None and self.blocked_tray_images is not None:
            return self.rescan_blocked_tray_pickup(obs, initial_right, fixture, targets)
        # A washer at the edge can still have a consistent silhouette in two cameras.
        if (initial_right is None and fixture is not None and not targets
                and re.fullmatch(r"(?:put|place|move) (?:the )?washer (?:in|into|to) (?:the )?tray\.?",
                                 " ".join(instruction.split()))):
            center = locate_table_washer(obs, min_y=-.515)
            if center is not None and fixture_clearance(fixture, center) > .105:
                part = Part(np.r_[center, TABLE + .003], np.array([1., 0., 0.]), .060, .060,
                            TABLE, TABLE + .006, 0.)
                try:
                    item = ("washer", "bolt_to_tray", part, TRAY)
                    path = build_skill(self.commanded, fixture, item, self.motion, check_washer_lift=True)
                except ValueError:
                    path = []
                if path and not tray_pickup_overlaps_block(self.commanded, fixture, path, 1.):
                    self.washer_retry_pending = True
                    return path
        moves = []
        if fixture is not None:
            for item in requested_skills(obs["instruction"], targets):
                kind, skill, part, _ = item
                if kind == "bolt" and skill == "bolt_to_fixture":
                    relative = (part.center[:2] - fixture[:2]) @ z_rotation(fixture[2])[:2, :2]
                    if relative[0] < .178 and abs(relative[1]) < .13:
                        continue
                    tilts = (.49, .68, .36, .87)
                elif kind == "bolt" and abs(part.axis[2]) > .60 and not part.flat_tray_release:
                    # A slightly leaning estimate needs more rotation to land
                    # along the tray. Leave more vertical room for that turn.
                    tilts = (.87, .55, .70, 0.) if .905 < abs(part.axis[2]) < .978 else (.55, .70, 0.)
                else:
                    tilts = (0.,)
                for tilt in tilts:
                    try:
                        check_lift = (kind == "washer" and obs.get("task_id") == "bolt_to_tray"
                                      and fixture_clearance(fixture, part.center[:2]) > .105)
                        path = build_skill(self.commanded if not moves else HOME, fixture, item, self.motion,
                                           tilt, check_washer_lift=check_lift)
                    except ValueError:
                        continue
                    if far_bolt and tray_pickup_overlaps_block(self.commanded, fixture, path, 1.):
                        continue
                    if (initial_right is None and task_id == "bolt_to_tray" and kind == "bolt"
                            and part.span >= .100 and abs(part.axis[2]) < .45
                            and fixture_clearance(fixture, part.center[:2]) < .075
                            and tray_pickup_overlaps_block(self.commanded, fixture, path, 1.)
                            and tray_pickup_overlaps_block(self.commanded, fixture, path, .58)):
                        self.blocked_tray_images = obs["images"].copy()
                        return []
                    moves.extend(path)
                    if kind == "washer":
                        self.washer_retry_pending = True
                    break
        return moves

    def rescan_blocked_tray_pickup(self, obs, initial_right, fixture, targets):
        backgrounds = self.blocked_tray_images
        self.blocked_tray_images = None
        if fixture is None or len(targets) != 1:
            return []
        flat = targets[0]
        if abs(flat.axis[2]) >= .45 or fixture_clearance(fixture, flat.center[:2]) >= .075:
            return []

        # The elevated wrist and original tripod view can resolve a tall source
        # whose low projection incorrectly puts the open fingers into the block.
        _, spatial = locate(obs, initial_right, pose_model=lambda features: True)
        if len(spatial) != 1:
            return []
        bolt = spatial[0]
        if (not .64 <= abs(bolt.axis[2]) < .90 or not .110 <= bolt.span <= .160
                or not .065 < bolt.width <= .085 or bolt.top <= TABLE + .075
                or np.linalg.norm(bolt.center[:2] - flat.center[:2]) > .055):
            return []
        try:
            path = build_skill(self.commanded, fixture, ("bolt", "bolt_to_tray", bolt, TRAY),
                               self.motion, .87)
        except ValueError:
            return []
        if tray_pickup_overlaps_block(self.commanded, fixture, path, 1.):
            return []
        self.tray_backgrounds = backgrounds
        return path

    def start_mixed_washer_bore(self, mixed):
        if mixed is None:
            return []
        fixture = mixed.fixture
        if min(fixture_clearance(fixture, part.center[:2]) for part in (mixed.washer, mixed.bolt)) < .065:
            return []
        if mixed.initial_view:
            view = centered_survey(self.commanded, mixed.bolt.center, .25, ([.44, -.52], [.83, -.04]))
            if view:
                self.mixed_bore = mixed
            return view
        try:
            item = ("washer", "bolt_to_tray", mixed.washer, TRAY)
            moves = build_skill(self.commanded, fixture, item, self.motion, check_washer_lift=True)
        except ValueError:
            return []
        self.mixed_bore = mixed
        return moves

    def resume_mixed_washer_bore(self, obs):
        mixed = self.mixed_bore
        self.mixed_bore = None
        if mixed.initial_view:
            previous = mixed.initial_heading
            if previous is not None:
                source = fit_reversed_mixed_bolt(obs, mixed)
                if (source is None or np.linalg.norm(source.center[:2] - previous.center[:2]) >= .014
                        or source.rotation[:, 0] @ previous.rotation[:, 0] < .94):
                    return []
                source = min((source, previous), key=lambda pose: pose.error)
            else:
                source = fit_mixed_bolt_survey(obs, mixed)
                if source is None:
                    reversed_fit = fit_reversed_mixed_bolt(obs, mixed)
                    if reversed_fit is not None and fixture_clearance(mixed.fixture, reversed_fit.center[:2]) >= .065:
                        view = centered_survey(self.commanded, mixed.bolt.center, .25,
                                               ([.44, -.52], [.83, -.04]), yaw=-pi / 3)
                        if view:
                            self.mixed_bore = replace(mixed, initial_heading=reversed_fit)
                            return view
            if source is None or fixture_clearance(mixed.fixture, source.center[:2]) < .065:
                return []
            builder = PathBuilder(self.commanded)
            try:
                builder.target(HOME, 1., 6, .21)
                item = ("washer", "bolt_to_tray", mixed.washer, TRAY)
                moves = build_skill(HOME, mixed.fixture, item, self.motion, check_washer_lift=True)
            except ValueError:
                return []
            self.mixed_bore = replace(mixed, initial_view=False, bolt=source)
            return builder.moves + moves
        if mixed.washer_empty:
            mixed = replace(mixed, washer_empty=False)
            retry = self.retry_mixed_washer(obs, mixed)
            if retry:
                self.mixed_bore = mixed
                return retry
        if mixed.close_view:
            source = locate_surveyed_bolt(obs, mixed.fixture, mixed.seat, mixed.bolt.center)
            if (source is None or source.error > 3.55
                    or np.linalg.norm(source.center[:2] - mixed.bolt.center[:2]) > .028
                    or source.rotation[:, 0] @ mixed.bolt.rotation[:, 0] < .88):
                source = fit_mixed_bolt_survey(obs, mixed)
        else:
            source = confirm_mixed_bore(obs, mixed)
            if source is None and obs["step"] < 740:
                view = centered_survey(self.commanded, mixed.bolt.center, .25, ([.44, -.52], [.83, -.04]))
                if view:
                    self.mixed_bore = replace(mixed, close_view=True)
                    return view
        if source is None or fixture_clearance(mixed.fixture, source.center[:2]) < .065:
            return []
        return self.matching_moves(self.commanded, mixed.fixture, [(mixed.seat, source)])

    def park_after_empty_washer(self, fixture):
        if self.mixed_bore is not None:
            self.mixed_bore = replace(self.mixed_bore, washer_empty=True)
        if self.mixed_tray is not None:
            self.mixed_tray = replace(self.mixed_tray, washer_empty=True)
        if pickup_crosses_fixture(self.commanded, HOME, 1., fixture):
            return
        builder = PathBuilder(self.commanded)
        try:
            builder.target(HOME, 1., 7, .20)
        except ValueError:
            return
        self.moves[self.index + 1:] = builder.moves

    def retry_mixed_washer(self, obs, mixed):
        if obs["step"] >= 540:
            return []
        center = locate_table_washer(obs)
        if (center is None or np.linalg.norm(center - mixed.washer.center[:2]) > .018
                or np.linalg.norm(center - mixed.bolt.center[:2]) < .075
                or fixture_clearance(mixed.fixture, center) < .105):
            return []
        # Offset the pickup heading while retaining the tray release angle.
        axis = z_rotation(mixed.fixture[2] + pi / 4)[:, 0]
        washer = replace(mixed.washer, center=np.r_[center, TABLE + .003], axis=axis)
        try:
            return build_skill(self.commanded, mixed.fixture, ("washer", "bolt_to_tray", washer, TRAY),
                               self.motion, align_washer=False)
        except ValueError:
            return []

    def plan_tray_nut(self, obs, size):
        assignment = identify_tray_nut(obs, size, TRAY)
        if assignment is None:
            return []
        fixture, model, source, require_fixed = assignment
        if source.mode == "survey_two_wrist":
            if fixture_clearance(fixture, source.center[:2]) < .115:
                return []
            view = centered_survey(self.commanded, source.center, .251, ([.45, -.51], [.88, -.04]))
            if view:
                self.tray_nut_search = TrayNutSearch(fixture, model, source.center, two_wrist=True)
            return view
        if source.mode == "survey_clipped":
            if fixture_clearance(fixture, source.center[:2]) < .105:
                return []
            view = centered_survey(self.commanded, source.center, .251, ([.45, -.51], [.88, -.04]))
            if view:
                self.tray_nut_search = TrayNutSearch(fixture, model, source.center, clipped_views=source.views)
            return view
        if source.mode == "survey_size":
            if model.size == 30 and fixture_clearance(fixture, source.center[:2]) < .105:
                return []
            view = centered_survey(self.commanded, source.center, .251, ([.40, -.53], [.87, -.03]))
            if view:
                self.tray_nut_search = TrayNutSearch(fixture, model, source.center, confirm_size=True)
            return view
        if source.mode not in ("survey_only", "survey_edge"):
            return self.move_tray_nut(fixture, model, source)
        if source.mode == "survey_edge" and fixture_clearance(fixture, source.center[:2]) < .095:
            return []
        height = .265 if source.mode == "survey_edge" else .25
        view = centered_survey(self.commanded, source.center, height, ([.45, -.51], [.84, -.04]))
        if view:
            self.tray_nut_search = TrayNutSearch(fixture, model, source.center, require_fixed=require_fixed)
        return view

    def move_tray_nut(self, fixture, model, source):
        clearance = fixture_clearance(fixture, source.center[:2])
        if source.mode == "edge_nut":
            if clearance < .090:
                return []
            moves, center = tip_nut(self.commanded, fixture, source)
            if moves:
                self.tray_nut_search = TrayNutSearch(fixture, model, center, flattened=True)
            return moves
        if clearance < .075:
            return []
        axis = z_rotation(-pi / 2) @ source.rotation[:, 0]
        diameter = 2 * model.radius
        part = Part(source.center, axis, diameter, diameter, TABLE, TABLE + model.length, 0.)
        try:
            return build_skill(self.commanded, fixture, ("nut", "bolt_to_tray", part, TRAY), self.motion)
        except ValueError:
            return []

    def resume_tray_nut(self, obs):
        search = self.tray_nut_search
        self.tray_nut_search = None
        source = confirm_tray_nut(obs, search)
        if source is not None:
            if search.two_wrist:
                return self.resume_two_wrist_nut(obs, search, source)
            return self.move_tray_nut(search.fixture, search.model, source)
        if search.model.size != 36 or not search.flattened or search.close_view or obs["step"] >= 690:
            return []
        height = TABLE + search.model.geometry.heights["flat_nut"]
        center = np.r_[search.center, height]
        view = centered_survey(self.commanded, center, .268, ([.45, -.51], [.84, -.04]))
        if view:
            self.tray_nut_search = replace(search, center=center, close_view=True)
        return view

    def resume_two_wrist_nut(self, obs, search, source):
        if fixture_clearance(search.fixture, source.center[:2]) < .105:
            return []
        camera = wrist_camera(np.asarray(obs["proprio"]["joint_pos"]))
        if search.first_viewpoint is not None:
            if (np.linalg.norm(camera.origin - search.first_viewpoint) >= .055
                    and np.linalg.norm(source.center[:2] - search.center[:2]) < .015):
                return self.move_tray_nut(search.fixture, search.model, source)
            return []
        view = centered_survey(self.commanded, source.center, .241, ([.45, -.51], [.88, -.04]), yaw=-pi / 2)
        if view:
            self.tray_nut_search = replace(search, center=source.center, first_viewpoint=camera.origin)
        return view

    def retry_perched_bolt(self, obs):
        backgrounds = self.tray_backgrounds
        self.tray_backgrounds = None
        if obs["step"] > 850:
            return []
        fixture, part = locate_perched_bolt(obs, backgrounds, TRAY)
        if part is None:
            return []
        opening = np.array([-part.axis[1], part.axis[0], 0.])
        grip = yaw_for_opening(opening, frames(self.commanded)[5])
        tray_across = np.array([-np.cos(fixture[2]), -np.sin(fixture[2]), 0.])
        drop = yaw_for_opening(tray_across, grip)
        pick = np.array([*part.center[:2], max(TABLE + FINGERTIP_OFFSET + .026, part.center[2] + .113)])
        release = fixture_transform(np.array([*TRAY, 0.]), fixture)
        release[2] = TABLE + FINGERTIP_OFFSET + .068
        try:
            return transfer(self.commanded, pick, grip, release, drop, 14, 1., .20, approach_open=.66).moves
        except ValueError:
            return []

    def retry_washer(self, obs, *, dropped_near=None):
        self.washer_retry_pending = False
        if obs["step"] > 850:
            return []
        fixture, parts = locate(obs)
        if fixture is None:
            return []
        items = requested_skills(obs["instruction"], parts)
        part = items[0][2] if len(items) == 1 and items[0][0] == "washer" else None
        confirmed_table = False
        if obs.get("task_id") == "bolt_to_tray":
            center = locate_table_washer(obs)
            if dropped_near is not None and (part is None or center is None
                                             or np.linalg.norm(part.center[:2] - center) > .012
                                             or np.linalg.norm(center - dropped_near) > .20):
                return []
            confirmed_table = (part is not None and center is not None
                               and np.linalg.norm(part.center[:2] - center) <= .007)
            if center is not None and not confirmed_table:
                axis = np.array([.013, 1., 0.]) if part is None else part.axis
                part = Part(np.r_[center, TABLE + .003], axis, .060, .060, TABLE, TABLE + .006, 0.)
            elif (dropped_near is None and part is not None and obs["step"] < 520
                  and fixture_clearance(fixture, part.center[:2]) > .105):
                camera = wrist_camera(np.asarray(obs["proprio"]["joint_pos"]))
                px, py = camera.project(part.center)
                if not (20. <= px <= 620. and 20. <= py <= 340.):
                    survey = centered_survey(self.commanded, part.center, .25, ([.49, -.52], [.86, -.035]))
                    if survey:
                        self.washer_scan = (obs["images"]["right"], part.center[:2])
                        return survey
        if part is None:
            return []
        item = ("washer", "bolt_to_tray", part, TRAY)
        local = (part.center[:2] - fixture[:2]) @ z_rotation(fixture[2])[:2, :2]
        if abs(local[0]) < .155 and abs(local[1]) < .145:
            return []
        wall = np.clip(local, [-.026, -.115], [.125, .115])
        offset = local - wall
        distance = np.linalg.norm(offset)
        wall_opening = None
        if part.center[1] > .055:
            if local[0] >= -.125 or distance < .105:
                return []
            # Keep the offset pickup angle and release above the block.
            wall_opening = z_rotation(fixture[2] + .35)[:, 0]
        elif .025 < distance < .075:
            turn = z_rotation(fixture[2])
            opening = np.array([-part.axis[1], part.axis[0]]) @ turn[:2, :2]
            normal = offset / distance
            # The open jaw span can overlap the block before the fingers close.
            if distance < .082 * abs(opening @ normal) + .016:
                wall_opening = turn @ [-normal[1], normal[0], 0.]
        # A confirmed circular washer has no useful silhouette heading on open table.
        # Grasp it at the tray release yaw, so the wrist can keep that angle throughout.
        align_washer = confirmed_table and distance >= .105 and wall_opening is None
        try:
            moves = build_skill(self.commanded, fixture, item, self.motion, align_washer=align_washer,
                                wall_opening=wall_opening)
        except ValueError:
            return []
        if dropped_near is not None:
            return [] if tray_pickup_overlaps_block(self.commanded, fixture, moves, 1.) else moves
        if align_washer:
            self.washer_carry = WasherCarry(fixture)
        return moves

    def check_washer_carry(self, obs):
        carry = self.washer_carry
        target = self.moves[self.index]
        if self.gripper != 0.:
            return
        if target.gripper != 0.:
            self.washer_carry = None
            return
        aperture = obs["proprio"]["gripper"]
        if carry.held_steps < 6:
            carry.held_steps = carry.held_steps + 1 if .35 < aperture < .53 else 0
            return
        carry.empty_steps = carry.empty_steps + 1 if aperture < .105 else 0
        if carry.empty_steps < 3:
            return

        self.washer_carry = None
        joints = np.asarray(obs["proprio"]["joint_pos"])
        palm, tool = frames(joints)[4:]
        if (obs["step"] >= 650 or palm[2] < .13 or tool[2, 2] > -.98
                or np.max(np.abs(self.commanded - joints)) >= .04):
            return
        from .late_empty_retry import checked_leg
        park = Waypoint(HOME, 1., 7, .20)
        if checked_leg(self.commanded, park, carry.fixture):
            self.dropped_washer = palm[:2]
            self.moves[self.index:] = [park]
            self.waiting = 0

    def resume_washer_scan(self, obs):
        initial_right, expected = self.washer_scan
        self.washer_scan = None
        fixture, parts = locate(obs, initial_right)
        if fixture is None:
            return []
        nearby = [part for part in parts if part.width > .044 and np.linalg.norm(part.center[:2] - expected) < .047]
        if not nearby or fixture_clearance(fixture, nearby[0].center[:2]) < .105:
            return []
        part = nearby[0]
        opening = np.array([-part.axis[1], part.axis[0], 0.])
        try:
            item = ("washer", "bolt_to_tray", part, TRAY)
            return build_skill(self.commanded, fixture, item, self.motion, wall_opening=opening)
        except ValueError:
            return []

    def retry_block_washer(self, obs):
        if obs["step"] > 850 or obs.get("task_id") != "bolt_to_tray":
            return []
        fixture, part = locate_block_washer(obs)
        if part is None:
            return self.retry_edge_washer(obs)
        try:
            item = ("washer", "bolt_to_tray", part, TRAY)
            return build_skill(self.commanded, fixture, item, self.motion, align_washer=False)
        except ValueError:
            return []

    def retry_edge_washer(self, obs):
        fixture, washer = locate_edge_washer(obs)
        if washer is None:
            return []
        center, normal = washer
        # Grip the upper rim across the faces while clearing the block top.
        grip = yaw_for_opening(normal, frames(self.commanded)[5])
        tray_long = np.array([-np.sin(fixture[2]), np.cos(fixture[2]), 0.])
        drop = yaw_for_opening(tray_long, grip)
        pick = np.array([*center[:2], max(BLOCK_TOP + FINGERTIP_OFFSET + .008, center[2] + .146)])
        release = fixture_transform(np.array([*TRAY, 0.]), fixture)
        release[2] = TABLE + FINGERTIP_OFFSET + .060
        try:
            return transfer(self.commanded, pick, grip, release, drop, 18, 1., .18, approach_open=.70).moves
        except ValueError:
            return []

    def matching_seat_moves(self, obs):
        fixture, items = locate_matching_seats(obs)
        for index, (seat, source) in enumerate(items):
            survey_bolt = seat.kind == "bolt" and seat.size == 30 and source.error >= 2.12
            survey_nut = seat.kind == "nut" and seat.size == 36
            if not (survey_bolt or survey_nut):
                continue
            scan = centered_survey(self.commanded, source.center, .27, ([.49, -.49], [.81, -.04]))
            if scan:
                far_point = paired_long_bolt_survey_point(obs, fixture, items) if survey_bolt else None
                if far_point is not None and fixture_clearance(fixture, far_point[:2]) < .065:
                    far_point = None
                self.matching_source_scan = MatchingSourceScan(fixture, items, index, far_point=far_point)
                return scan
            break
        if (len(items) == 2 and items[0][0].kind == items[1][0].kind == "bolt"
                and items[1][1].error >= 2.8
                and not (items[1][0].size == 24 and items[1][1].mode == "survey_only")):
            if (items[0][0].size == 16 and items[1][0].size == 24
                    and not re.search(r"\b(?:first|then|before|after)\b", obs["instruction"], re.IGNORECASE)):
                if (not re.search(r"\blast\b", obs["instruction"], re.IGNORECASE)
                        and all(fixture_clearance(fixture, source.center[:2]) >= .065 for _, source in items)):
                    angles = separated_bolt_survey_angles(obs, fixture, items)
                    if angles is not None:
                        return self.scan_bolt_sizes(BoltSizeScan(fixture, items, angles))
                raw_medium = locate_staged_part(obs, items[1][0], None)
                small_center = items[0][1].center
                if (raw_medium is not None and raw_medium.error < 3.0
                        and np.linalg.norm(raw_medium.center[:2] - small_center[:2]) < .045):
                    center = (small_center + raw_medium.center) / 2
                    scan = centered_survey(self.commanded, center, .27, ([.49, -.49], [.81, -.04]))
                    if scan:
                        self.matching_pair_scan = (fixture, items, center, obs["images"].copy())
                        return scan
            if (items[0][0].size == 24 and items[1][0].size == 16 and items[1][1].error >= 3.8
                    and not re.search(r"\b(?:first|then|before|after|last)\b", obs["instruction"], re.IGNORECASE)):
                medium, small = items[0][1], items[1][1]
                raw_small = locate_staged_part(obs, items[1][0], None)
                if (raw_small is not None and raw_small.error < 4.1
                        and np.linalg.norm(raw_small.center[:2] - medium.center[:2]) < .030
                        and np.linalg.norm(raw_small.center[:2] - small.center[:2]) > .075
                        and raw_small.rotation[:, 0] @ medium.rotation[:, 0] < -.80):
                    center = (medium.center + raw_small.center) / 2
                    scan = centered_survey(self.commanded, center, .27,
                                           ([.49, -.49], [.81, -.04]), yaw=pi / 3)
                    if scan:
                        self.matching_pair_scan = (fixture, items, center, obs["images"].copy())
                        return scan
                    return []
            # Once the first bolt leaves the pickup area, its silhouette
            # cannot be reused by the fit for the second bolt.
            moves = self.matching_moves(self.commanded, fixture, items[:1])
            if moves:
                self.matching_survey = (fixture, items[1], False)
            return moves
        return self.matching_moves(self.commanded, fixture, items, solo_washer=len(items) == 1)

    def scan_bolt_sizes(self, state):
        _, source = state.items[state.index]
        moves = centered_survey(self.commanded, source.center, .27,
                                ([.49, -.52], [.81, -.04]), yaw=state.yaw)
        if moves:
            self.matching_size_scan = state
        return moves

    def resume_bolt_size_scan(self, obs):
        state = self.matching_size_scan
        self.matching_size_scan = None
        wrong_size, old_source = state.items[state.index]
        correct_size, _ = state.items[1 - state.index]
        correct = locate_surveyed_bolt(obs, state.fixture, correct_size, old_source.center)
        wrong = locate_surveyed_bolt(obs, state.fixture, wrong_size, old_source.center)
        if (correct is None or correct.error >= 3.85
                or fixture_clearance(state.fixture, correct.center[:2]) < .065
                or (wrong is not None and correct.error + .60 >= wrong.error)):
            return []
        confirmed = state.confirmed + (correct,)
        if state.view % 2:
            previous = state.confirmed[-1]
            if (np.linalg.norm(previous.center[:2] - correct.center[:2]) >= .018
                    or previous.rotation[:, 0] @ correct.rotation[:, 0] < .94):
                return []
            confirmed = state.confirmed[:-1] + (min((previous, correct), key=lambda pose: pose.error),)
        if state.view < 3:
            return self.scan_bolt_sizes(replace(state, view=state.view + 1, confirmed=confirmed))
        if np.linalg.norm(confirmed[0].center[:2] - confirmed[1].center[:2]) < .090:
            return []
        items = [(seat, source) for (seat, _), source in zip(state.items, reversed(confirmed))]
        park = PathBuilder(self.commanded)
        try:
            park.target(HOME, 1., 5, .21)
        except ValueError:
            return []
        return park.moves + self.matching_moves(HOME, state.fixture, items)

    def resume_matching_source_scan(self, obs):
        state = self.matching_source_scan
        self.matching_source_scan = None
        fixture, items, index, view = state.fixture, state.items, state.index, state.view
        if state.far_point is not None and view > 0:
            return self.resume_far_long_bolt(obs, state)
        seat, source = items[index]
        coarse = source.mode == "survey_only"
        if seat.kind == "nut":
            refined = locate_surveyed_nut(obs, fixture, seat, source.center, coarse=coarse)
        else:
            refined = locate_surveyed_bolt(obs, fixture, seat, source.center)
        if coarse and refined is not None and refined.error >= 4.35:
            refined = None
        if refined is None and state.far_point is not None:
            scan = centered_survey(self.commanded, state.far_point, .27,
                                   ([.49, -.52], [.81, -.04]), yaw=-pi / 3)
            if scan:
                self.matching_source_scan = replace(state, view=1)
                return scan
        if coarse and seat.kind == "bolt" and seat.size == 24 and refined is not None:
            smaller = locate_surveyed_bolt(obs, fixture, M16_BORE_MODEL, source.center)
            if (refined.error >= 3.85 or fixture_clearance(fixture, refined.center[:2]) < .065
                    or (smaller is not None and refined.error + .60 >= smaller.error)):
                refined = None
        if refined is None and coarse and seat.kind == "bolt" and seat.size == 24 and view == 0:
            # Look across the shaft when the straight-on view cannot resolve its size.
            scan = centered_survey(self.commanded, source.center, .27,
                                   ([.49, -.52], [.81, -.04]), yaw=-pi / 3)
            if scan:
                self.matching_source_scan = replace(state, view=1)
                return scan
        if seat.kind == "nut" and refined is not None:
            # A contradictory view must fit better than the original pose.
            displaced = np.linalg.norm(refined.center[:2] - source.center[:2]) > .055
            different_pose = refined.mode != source.mode
            if ((displaced and refined.error + .40 >= source.error)
                    or (different_pose and refined.error + .15 >= source.error)):
                refined = None
        if refined is None and seat.kind == "nut":
            scan = []
            if view == 0:
                # Move the arm's shadow across the table before looking again.
                palm = frames(self.commanded)[4]
                xy = np.clip(palm[:2] + [-.035, .055], [.49, -.49], [.81, -.04])
                scan = survey_moves(self.commanded, np.r_[xy, palm[2]])
            elif coarse and view == 1:
                # A different viewing angle can expose the face of an edge nut.
                scan = centered_survey(self.commanded, source.center, .27,
                                       ([.49, -.49], [.81, -.04]), yaw=-pi / 3)
            if scan:
                self.matching_source_scan = replace(state, view=view + 1)
                return scan
        if refined is not None:
            items[index] = (seat, refined)
        elif coarse:
            del items[index]
        return self.matching_moves(self.commanded, fixture, items)

    def resume_far_long_bolt(self, obs, state):
        seat, source = state.items[state.index]
        other_seat, other = state.items[1 - state.index]
        candidate = locate_surveyed_bolt(obs, state.fixture, seat, state.far_point)
        smaller = locate_surveyed_bolt(obs, state.fixture, other_seat, state.far_point)
        if (candidate is not None and (candidate.error >= 3.85
                or fixture_clearance(state.fixture, candidate.center[:2]) < .065
                or np.linalg.norm(candidate.center[:2] - other.center[:2]) < .090
                or (smaller is not None and candidate.error + .60 >= smaller.error))):
            candidate = None
        if candidate is None and state.view == 1 and source.mode == "survey_only":
            # A bolt viewed end-on can blend into the table shadow.
            scan = centered_survey(self.commanded, state.far_point, .27,
                                   ([.49, -.52], [.81, -.04]), yaw=-19 * pi / 36)
            if scan:
                self.matching_source_scan = replace(state, view=3)
                return scan
        if candidate is not None and state.view in (1, 3):
            yaw = -4 * pi / 9 if state.view == 1 else -11 * pi / 18
            scan = centered_survey(self.commanded, state.far_point, .27,
                                   ([.49, -.52], [.81, -.04]), yaw=yaw)
            if scan:
                self.matching_source_scan = replace(state, view=state.view + 1, confirmed=candidate)
                return scan
        previous = state.confirmed
        items = state.items.copy()
        if (candidate is not None and previous is not None
                and np.linalg.norm(candidate.center[:2] - previous.center[:2]) < .018
                and candidate.rotation[:, 0] @ previous.rotation[:, 0] >= .94):
            items[state.index] = (seat, min((candidate, previous), key=lambda pose: pose.error))
        else:
            del items[state.index]
        park = PathBuilder(self.commanded)
        try:
            park.target(HOME, 1., 5, .21)
        except ValueError:
            return []
        return park.moves + self.matching_moves(HOME, state.fixture, items)

    def resume_matching_pair_scan(self, obs):
        fixture, items, center, parked = self.matching_pair_scan
        self.matching_pair_scan = None
        if items[0][0].size == 24:
            return self.resume_reverse_bolt_pair(obs, fixture, items, center, parked)
        (small, _), (medium, _) = items
        small_close = locate_surveyed_bolt(obs, fixture, small, center)
        medium_close = locate_surveyed_bolt(obs, fixture, medium, center)
        reassigned = False
        if (medium_close is not None and medium_close.error < 3.45
                and fixture_clearance(fixture, medium_close.center[:2]) >= .065
                and (small_close is None or medium_close.error + .65 < small_close.error)):
            source = locate_staged_part(dict(obs, images=parked), small, None,
                                        exclude=(medium_close.center,))
            if (source is not None and source.error < 4.35
                    and fixture_clearance(fixture, source.center[:2]) >= .065):
                items = [(medium, medium_close), (small, source)]
                reassigned = True
        moves = self.matching_moves(HOME, fixture, items[:1])
        if moves:
            self.matching_survey = (fixture, items[1], reassigned)
        else:
            moves = self.matching_moves(HOME, fixture, items)
        return [Waypoint(HOME, 1., 5, .21)] + moves

    def resume_reverse_bolt_pair(self, obs, fixture, items, center, parked):
        (medium, _), (small, _) = items
        small_close = locate_surveyed_bolt(obs, fixture, small, center)
        medium_close = locate_surveyed_bolt(obs, fixture, medium, center)
        if (small_close is None or small_close.error >= 3.85
                or fixture_clearance(fixture, small_close.center[:2]) < .065
                or (medium_close is not None and small_close.error + .65 >= medium_close.error)):
            return []
        _, views = observed_scene(dict(obs, images=parked))
        remaining = coarse_bolt_source(medium, source_masks(views), fixture, (small_close.center,))
        targets = [(small, small_close)]
        if remaining is not None:
            targets.append((medium, remaining))
        return [Waypoint(HOME, 1., 5, .21)] + self.matching_moves(
            HOME, fixture, targets, bolt_survey_yaw=pi / 3)

    def resume_matching_survey(self, obs):
        fixture, (seat, source), require_clearance = self.matching_survey
        self.matching_survey = None
        refreshed = locate_staged_part(obs, seat, None)
        if (refreshed is not None and refreshed.error < source.error
                and (not require_clearance or fixture_clearance(fixture, refreshed.center[:2]) >= .065)):
            source = refreshed
        return self.matching_moves(self.commanded, fixture, [(seat, source)])

    def matching_moves(self, start, fixture, items, *, solo_washer=False, bolt_survey_yaw=0.,
                       try_rotated_m16=False):
        moves = []
        for index, (seat, source) in enumerate(items):
            q = moves[-1].q if moves else start
            if source.mode == "survey_only":
                if seat.kind == "bolt":
                    min_y = -.52 if bolt_survey_yaw else -.49
                    scan = centered_survey(q, source.center, .27, ([.49, min_y], [.81, -.04]),
                                           yaw=bolt_survey_yaw)
                    if scan:
                        self.matching_source_scan = MatchingSourceScan(fixture, items[index:], 0)
                        return moves + scan
                continue
            if (moves and items[index - 1][0].kind == "nut" and items[index - 1][0].size == 36
                    and seat.kind == "bolt" and seat.size == 30 and source.error >= 2.12
                    and abs(source.rotation[0, 0]) < .34):
                scan = centered_survey(q, source.center, .27, ([.49, -.49], [.81, -.04]))
                if scan:
                    self.matching_polarity_scan = (fixture, seat, source, q)
                    return moves + scan
            if seat.kind == "nut":
                path = build_nut_path(q, fixture, source, self.motion["nut_to_fixture"], seat=seat.center)
            elif seat.kind == "washer":
                next_seat = items[index + 1][0] if index + 1 < len(items) else None
                stacked = (seat.size == 24 and next_seat is not None and next_seat.kind == "bolt"
                           and next_seat.size == seat.size and next_seat.center == seat.center)
                path = build_washer_seat(q, fixture, source, seat.center, self.motion["bolt_to_tray"],
                                         low_release=solo_washer or stacked)
            else:
                previous_seat = items[index - 1][0] if index else None
                over_washer = (seat.size == 24 and previous_seat is not None and previous_seat.kind == "washer"
                               and previous_seat.size == seat.size and previous_seat.center == seat.center)
                path = build_bore_path(q, fixture, source, self.motion, seat=seat.center,
                                       shaft_length=seat.length, over_washer=over_washer)
                if (not path and try_rotated_m16 and seat is M16_BORE_MODEL and not over_washer
                        and source.mode == "flat_bolt" and fixture_clearance(fixture, source.center[:2]) >= .105):
                    # Keep the bolt vertical while changing the jaw direction above the seat.
                    path = build_bore_path(q, fixture, source, self.motion, seat=seat.center,
                                           shaft_length=seat.length, verify_late_retry=True, terminal_yaw=pi / 3)
                if not path:
                    path, expected = lay_bolt_flat(q, source, self.motion, seat.geometry.heights["flat_bolt"])
                    if path:
                        self.bore_stage = BoreStage(fixture, seat, expected, items[index + 1:], over_washer)
                        moves.extend(path)
                        break
            if not path:
                break
            moves.extend(path)
        return moves

    def resume_matching_polarity_scan(self, obs):
        fixture, seat, source, start = self.matching_polarity_scan
        self.matching_polarity_scan = None
        refined = opposite_bolt_fit(obs, fixture, seat, source)
        if refined is not None:
            source = refined
        # Retrace the checked path to the pose that preceded the wrist survey.
        park = Waypoint(start, 1., 5, .21)
        return [park] + self.matching_moves(start, fixture, [(seat, source)])

    def resume_bore_stage(self, obs):
        stage = self.bore_stage
        self.bore_stage = None
        model = stage.seat
        source = locate_staged_part(obs, model, stage.expected)
        if source is None:
            return []
        moves = build_bore_path(self.commanded, stage.fixture, source, self.motion, staged=True,
                                seat=model.center, shaft_length=model.length, over_washer=stage.over_washer)
        if moves:
            moves.extend(self.matching_moves(moves[-1].q, stage.fixture, stage.remaining))
        return moves

    def survey_fixture(self, obs, fixture, sources, staged=None):
        focus = None
        moves = []
        bolt = sources.get("bolt")
        if staged is None and distant_bolt_needs_survey(bolt):
            moves = centered_survey(self.commanded, bolt.center, .25, ([.49, -.52], [.83, -.04]))
            if moves:
                focus = ("bolt", bolt)
        nut = sources.get("nut")
        if not moves and staged is None and edge_nut_needs_survey(nut):
            moves = centered_survey(self.commanded, nut.center, .27, ([.52, -.43], [.85, -.04]))
            if moves:
                focus = ("nut", nut)
        if not moves:
            moves = survey_moves(self.commanded, np.array([.80, -.24, .255]))
        if moves:
            self.fixture_scan = FixtureScan(obs["images"].copy(), fixture, sources, staged, focus)
        return moves

    def resurvey_staged_bolt(self, scan):
        point = np.r_[scan.staged[0], TABLE + .010]
        moves = centered_survey(self.commanded, point, .255, ([.42, -.50], [.83, -.04]), yaw=-pi / 3)
        if moves:
            self.fixture_scan = replace(scan, staged_oblique=True)
        return moves

    def resume_fixture_scan(self, obs):
        scan = self.fixture_scan
        self.fixture_scan = None
        fixture, sources = scan.fixture, scan.sources
        kind, prior = scan.focus if scan.focus is not None else (None, None)
        _, other = locate_fixture_sources(obs, scan.staged, parked_images=scan.images)
        for part, estimate in other.items():
            # A close nut view can crop a leaning bolt and make it look flat.
            if kind == "nut" and part == "bolt" and part in sources:
                continue
            if part not in sources or estimate.error < sources[part].error:
                sources[part] = estimate
        if kind == "bolt":
            refined = locate_surveyed_bolt(obs, fixture, M16_BORE_MODEL, prior.center)
            if refined is not None:
                # Two agreeing directions can support a center correction even when the wrist silhouette is imperfect.
                agreement = np.dot(refined.rotation[:, 0], prior.rotation[:, 0])
                error_limit = 3.60 if agreement > .91 else 2.65
                if (refined.error <= error_limit
                        and np.linalg.norm(refined.center[:2] - prior.center[:2]) < .042):
                    sources["bolt"] = refined
        elif kind == "nut":
            refined = locate_surveyed_nut(obs, fixture, M30_POCKET_MODEL, prior.center)
            if (refined is not None and refined.error + .15 < prior.error
                    and np.linalg.norm(refined.center[:2] - prior.center[:2]) < .105):
                sources["nut"] = refined
        if scan.staged is None:
            return self.fixture_moves(fixture, sources, dict(obs, images=scan.images))
        if "bolt" in sources:
            return self.fixture_bore_path(self.commanded, fixture, sources["bolt"], staged=True)
        if not scan.staged_oblique and obs["step"] < 850:
            # Center a second wrist view on the setdown when the usual view misses it.
            return self.resurvey_staged_bolt(scan)
        return []

    def plan_ordered_fixture(self, obs):
        if self.ordered_fixture is None:
            return []
        fixture, bolt, _, _ = self.ordered_fixture
        moves = [] if bolt.mode == "leaning_bolt" else self.fixture_bore_path(self.commanded, fixture, bolt)
        if not moves:
            moves, self.staged_bolt = self.stage_fixture_bolt(self.commanded, fixture, bolt, obs, verify=True)
        self.ordered_nut_pending = bool(moves)
        return moves

    def resume_ordered_nut(self, obs):
        self.ordered_nut_pending = False
        fixture, _, initial_nut, initial_views = self.ordered_fixture
        if (obs["step"] >= 910 or obs["proprio"]["gripper"] <= .91
                or not visually_seated_m16(obs, fixture, initial_views)):
            return []
        _, sources = locate_fixture_sources(obs)
        nut = sources.get("nut")
        if (nut is None or nut.error >= 4.
                or np.linalg.norm(nut.center[:2] - initial_nut.center[:2]) >= .028):
            return []
        return self.fixture_moves(fixture, {"nut": nut}, obs)

    def fixture_moves(self, fixture, sources, observed):
        moves = []
        nut = sources.get("nut")
        bolt = sources.get("bolt")
        if nut is not None:
            if nut.mode == "edge_nut":
                direct = self.direct_edge_grasp_from_hole(fixture, nut, bolt, observed)
                if direct:
                    return direct + self.bolt_moves(HOME, fixture, bolt, observed)
                moves, center = tip_nut(self.commanded, fixture, nut)
                if moves:
                    self.nut_stage = NutStage(fixture, center, self.bolt_moves(HOME, fixture, bolt, observed))
                    return moves
            moves = build_nut_path(self.commanded, fixture, nut, self.motion["nut_to_fixture"],
                                   park=bolt is None or nut.mode == "edge_nut")
        q = moves[-1].q if moves else self.commanded
        moves.extend(self.bolt_moves(q, fixture, bolt, observed))
        return moves

    def direct_edge_grasp_from_hole(self, fixture, nut, bolt, observed):
        if (observed.get("task_id") != "bolt_and_nut_to_fixture" or observed["step"] != 0
                or bolt is None or bolt.mode != "leaning_bolt"
                or fixture_clearance(fixture, nut.center[:2]) < .095):
            return []
        from .edge_nut_hole import edge_nut_from_hole
        edge = edge_nut_from_hole(observed, fixture, nut)
        if edge is None:
            return []
        opening = .62
        moves = build_nut_path(self.commanded, fixture, edge, self.motion["nut_to_fixture"],
                               edge_approach_open=opening)
        if not moves:
            return []
        settle = Waypoint(self.commanded, opening, 10, .18)
        path = [settle, *moves]
        return path if self.clears_nut_pickup(fixture, path) else []

    def fixture_bore_path(self, q, fixture, bolt, **options):
        if self.m16_rim_shift is not None:
            moves = build_bore_path(q, fixture, bolt, self.motion, check_pickup=True,
                                    terminal_offset=self.m16_rim_shift, **options)
            if moves:
                return moves
        return build_bore_path(q, fixture, bolt, self.motion, check_pickup=True, **options)

    def bolt_moves(self, q, fixture, bolt, observed):
        if bolt is None:
            return []
        path = [] if bolt.mode == "leaning_bolt" else self.fixture_bore_path(q, fixture, bolt)
        if path and self.m16_descent is not None and observed.get("task_id") == "bolt_and_nut_to_fixture":
            opening = next((move for move in path if move.gripper == .58), None)
            if opening is not None and self.m16_descent.prefer_slow_descent(opening.q, fixture, bolt):
                path = self.fixture_bore_path(q, fixture, bolt, soft_m16_descent=True) or path
        if not path:
            retry_empty_stage = (observed["task_id"] == "bolt_and_nut_to_fixture"
                                 and bolt.mode == "flat_bolt" and bolt.center[1] < -.43)
            path, self.staged_bolt = self.stage_fixture_bolt(q, fixture, bolt, observed,
                                                            retry_empty_stage=retry_empty_stage)
        return path

    def stage_fixture_bolt(self, q, fixture, bolt, observed, *, verify=False, retry_empty_stage=False):
        verify_fixture = fixture if verify or retry_empty_stage else None
        path, expected = lay_bolt_flat(q, bolt, self.motion, verify_fixture=verify_fixture,
                                       retry_empty_stage=retry_empty_stage)
        if not path:
            return path, expected
        centers = ((.488, -.300), (.525, -.351), (.495, -.352))
        # Keep the full setdown footprint at least 60 mm from the fixture.
        centers = [center for center in centers if fixture_clearance(fixture, center) >= .110]
        alternate = alternate_bolt_setdowns(observed, expected, centers)
        if alternate is not None:
            return lay_bolt_flat(q, bolt, self.motion, spots=alternate, verify_fixture=verify_fixture,
                                 retry_empty_stage=retry_empty_stage)
        if observed.get("task_id") == "bolt_and_nut_to_fixture":
            extra = (.457, -.328)
            if fixture_clearance(fixture, np.asarray(extra)) >= .110:
                centers.append(extra)
            clear = alternate_bolt_setdowns(observed, expected, centers, protect_regrasp=True)
            if clear:
                moves, staged = lay_bolt_flat(q, bolt, self.motion, spots=clear, verify_fixture=verify_fixture,
                                              retry_empty_stage=retry_empty_stage)
                if moves:
                    return moves, staged
        return path, expected

    def retry_empty_staged_pickup(self, pickup):
        # Lift clear before trying the alternate grasp from the localized staging area.
        lift = self.moves[self.index:self.index + min(pickup.lift_count, 2)]
        clearance = [replace(point, gripper=.52, bolt_pickup=None) for point in lift]
        retry = build_bore_path(clearance[-1].q, pickup.fixture, pickup.source, self.motion,
                                staged=True, retry=True)
        self.moves[self.index:] = clearance + retry

    def retreat_after_missed_pickup(self, pickup, wrong_end):
        lift = self.moves[self.index:self.index + pickup.lift_count]
        builder = PathBuilder(lift[-1].q)
        try:
            builder.target(HOME, 1., 5, .20)
        except ValueError:
            return
        # Release a bolt pinched by its head while the part is still over its source.
        release = [Waypoint(self.commanded.copy(), .49, 12, .16)] if wrong_end else []
        self.moves[self.index:] = release + [replace(point, gripper=.49, bolt_pickup=None) for point in lift] + builder.moves
        self.bolt_retry = BoltRetry(pickup, wrong_end)

    def survey_staged_retry(self, obs, retry, yaw):
        from .late_empty_retry import checked_leg

        # This route follows a measured empty pinch and opens fully while still high.
        if self.gripper != 1. or obs["proprio"]["gripper"] < .93:
            return []
        fixture = retry.pickup.fixture
        survey = centered_survey(self.commanded, retry.pickup.source.center, .255,
                                  ([.42, -.52], [.83, -.04]), yaw=yaw)
        if not survey or not checked_leg(self.commanded, survey[0], fixture):
            return []
        before = wrist_camera(np.asarray(obs["proprio"]["joint_pos"])).origin
        if np.linalg.norm(wrist_camera(survey[-1].q).origin - before) < .09:
            return []
        self.bolt_retry = retry
        return survey

    def resume_staged_retry(self, obs, retry):
        from .late_empty_retry import corroborated_staged_wrist_heading, upright_staged_retry

        if self.gripper != 1. or obs["proprio"]["gripper"] < .93:
            return []
        view = obs["images"]["wrist"], obs["proprio"]["joint_pos"]
        if not retry.high_views:
            if obs["step"] >= 820:
                return []
            return self.survey_staged_retry(obs, replace(retry, high_views=(view,)), pi / 3)
        pickup = retry.pickup
        source = corroborated_staged_wrist_heading(retry.high_views[0], view, pickup.source, pickup.fixture)
        return (upright_staged_retry(self.commanded, source, pickup.fixture, self.motion["bolt_to_fixture"],
                                     step=obs["step"]) if source is not None else [])

    def retry_bolt_pickup(self, obs):
        retry = self.bolt_retry
        self.bolt_retry = None
        if retry.high_views is not None:
            return self.resume_staged_retry(obs, retry)
        pickup = retry.pickup
        center = pickup.source.center[:2]
        direction = pickup.source.rotation[:, 0]
        heading = atan2(direction[1], direction[0]) * 180 / pi
        # A wide pinch can catch the head even when the original heading was right.
        use_opposite = retry.opposite_end and pickup.source.error > 1.25
        hint = (center, heading + 180 if use_opposite else None)
        if retry.parked_images is None:
            height = .255
            home = frames(HOME)[4]
            view_z = TABLE + .010 + home[2] - height
            look_at = wrist_camera().on_plane(np.array([[319.5, 179.5]]), view_z)[0, :2]
            camera_xy = np.clip(center + home[:2] - look_at, [.52, -.50], [.83, -.12])
            survey = survey_moves(self.commanded, np.r_[camera_xy, height])
            if survey:
                self.bolt_retry = replace(retry, parked_images=obs["images"].copy())
                return survey
        _, sources = locate_fixture_sources(obs, hint, parked_images=retry.parked_images)
        bolt = sources.get("bolt")
        if use_opposite and center[1] < -.425:
            # Test both directions when a distant center offset may have caused a head pinch.
            _, forward = locate_fixture_sources(obs, (center, heading), parked_images=retry.parked_images)
            same_direction = forward.get("bolt")
            if (same_direction is not None and np.linalg.norm(same_direction.center[:2] - center) < .040
                    and (bolt is None or same_direction.error + .20 < bolt.error)):
                bolt = same_direction
        missing_source = bolt is None or np.linalg.norm(bolt.center[:2] - center) > .060
        if missing_source and (obs["task_id"] == "bolt_and_nut_to_fixture" and pickup.staged
                               and not retry.opposite_end and retry.parked_images is not None
                               and obs["step"] < 760 and pickup.source.mode == "flat_bolt"
                               and pickup.source.error < 2.0 and fixture_clearance(pickup.fixture, center) >= .075):
            return self.survey_staged_retry(obs, replace(retry, high_views=()), -pi / 3)
        if (obs["task_id"] == "bolt_and_nut_to_fixture" and pickup.staged and retry.opposite_end
                and use_opposite and retry.parked_images is not None and obs["step"] < 800
                and pickup.source.mode == "flat_bolt" and center[1] > -.425
                and self.gripper == 1. and obs["proprio"]["gripper"] >= .93
                and np.max(np.abs(self.commanded - obs["proprio"]["joint_pos"])) < .025):
            from .late_empty_retry import (checked_leg, confirmed_staged_heading, estimated_ticks_to_release,
                                           upright_staged_retry)

            source = confirmed_staged_heading(obs, retry.parked_images, pickup.source, pickup.fixture)
            if source is not None:
                movement = center - source.center[:2]
                along = movement @ direction[:2]
                if .005 < along < .020 and np.linalg.norm(movement - along * direction[:2]) < .010:
                    checked = upright_staged_retry(self.commanded, source, pickup.fixture,
                                                  self.motion["bolt_to_fixture"], step=obs["step"])
                    if checked:
                        return checked
                    follow = build_bore_path(self.commanded, pickup.fixture, source, self.motion,
                                             staged=True, retry=True, verify_late_retry=True)
                    ticks = estimated_ticks_to_release(self.commanded, follow) if follow else None
                    if (ticks is not None and obs["step"] + ticks + 32 < 1200
                            and checked_leg(self.commanded, follow[0], pickup.fixture)):
                        start, opening = self.commanded, self.gripper
                        for move in follow:
                            if move.gripper == .58:
                                return follow
                            if pickup_crosses_fixture(start, move.q, max(opening, move.gripper),
                                                      pickup.fixture, check_home=True):
                                break
                            start, opening = move.q, move.gripper
                    return []
        if missing_source or fixture_clearance(pickup.fixture, bolt.center[:2]) < .055:
            return []
        if (obs["task_id"] == "bolt_and_nut_to_fixture" and pickup.staged and not retry.opposite_end
                and retry.parked_images is not None and obs["step"] < 800
                and pickup.source.mode == "flat_bolt" and pickup.source.error < 2.0
                and bolt.rotation[:, 0] @ direction < -.80):
            from .late_empty_retry import confirmed_staged_heading, upright_staged_retry

            source = confirmed_staged_heading(obs, retry.parked_images, pickup.source, pickup.fixture)
            if source is not None:
                checked = upright_staged_retry(self.commanded, source, pickup.fixture,
                                              self.motion["bolt_to_fixture"], step=obs["step"])
                if checked:
                    return checked
        eligible = (obs["task_id"] == "bolt_and_nut_to_fixture" and bolt.mode == "flat_bolt"
                    and bolt.center[1] < -.43)
        path = build_bore_path(self.commanded, pickup.fixture, bolt, self.motion, staged=True, retry=True,
                               late_retry=eligible)
        if (path or not eligible or retry.parked_images is None or not retry.opposite_end
                or obs["step"] >= 800 or pickup.source.mode != "flat_bolt"
                or pickup.source.center[1] >= -.43 or bolt.error >= 2.0):
            return path
        from .late_empty_retry import checked_leg
        aim = np.r_[center, TABLE + .010]
        survey = centered_survey(self.commanded, aim, .255, ([.52, -.50], [.83, -.12]), yaw=.62)
        if not survey or not checked_leg(self.commanded, survey[0], pickup.fixture):
            return []
        self.unreachable_bolt_scan = (retry, bolt)
        return survey

    def resume_unreachable_bolt_scan(self, obs):
        from .late_empty_retry import checked_leg, confirmed_oblique_source, estimated_ticks_to_release

        retry, stock = self.unreachable_bolt_scan
        self.unreachable_bolt_scan = None
        pickup = retry.pickup
        fixture = pickup.fixture
        source = confirmed_oblique_source(obs, pickup.source, stock, fixture)
        if source is None:
            return []
        path = build_bore_path(self.commanded, fixture, source, self.motion, staged=True,
                               retry=True, verify_late_retry=True)
        expected = None
        if path:
            estimate = estimated_ticks_to_release(self.commanded, path)
            if estimate is None or obs["step"] + estimate + 32 >= 1200:
                return []
        elif obs["step"] < 680:
            parked = dict(obs, images=retry.parked_images)
            path, expected = self.stage_fixture_bolt(self.commanded, fixture, source, parked, verify=True)
        if not path or not checked_leg(self.commanded, path[0], fixture):
            return []
        self.staged_bolt = expected
        return path

    def late_retry_lift(self, pickup):
        moves = []
        for point in self.moves[self.index:self.index + pickup.lift_count]:
            moves.append(replace(point, gripper=.49, late_retry_pickup=None, verify_late_retry=False))
            if frames(point.q)[4][2] > .10:
                return moves
        return []

    def prepare_late_empty_retry(self, pickup):
        from .late_empty_retry import checked_leg
        lift = self.late_retry_lift(pickup)
        if not lift or abs(lift[-1].q[0] - self.commanded[0]) > .23:
            return
        aim = np.r_[pickup.source.center[:2], TABLE + .010]
        survey = centered_survey(lift[-1].q, aim, .255, ([.52, -.50], [.83, -.12]), yaw=.62)
        if not survey or not checked_leg(lift[-1].q, survey[0], pickup.fixture):
            return
        self.late_retry_survey = pickup
        self.moves[self.index:] = lift + survey

    def finish_late_empty_retry(self, obs):
        from .late_empty_retry import checked_leg, confirmed_late_source, estimated_ticks_to_release
        pickup = self.late_retry_survey
        self.late_retry_survey = None
        source = confirmed_late_source(obs, pickup.source, pickup.fixture)
        if source is None:
            return []
        path = build_bore_path(self.commanded, pickup.fixture, source, self.motion,
                               staged=True, retry=True, verify_late_retry=True)
        estimate = estimated_ticks_to_release(self.commanded, path)
        if (path and estimate is not None and obs["step"] + estimate + 32 < 1200
                and checked_leg(self.commanded, path[0], pickup.fixture)):
            return path
        if pickup.retry_stage_at is None or obs["step"] >= 540:
            return []
        path, expected = lay_bolt_flat(self.commanded, source, self.motion, spots=(pickup.retry_stage_at,),
                                       verify_fixture=pickup.fixture)
        if not path or not checked_leg(self.commanded, path[0], pickup.fixture):
            return []
        from .fixture_vision import part_transform
        center, yaw = expected
        position, rotation = part_transform("flat_bolt", np.r_[center, np.deg2rad(yaw)], pickup.fixture, .010)
        staged = SourcePose(position, rotation, "flat_bolt", 0.)
        nominal = self.fixture_bore_path(HOME, pickup.fixture, staged, staged=True)
        staging_ticks = estimated_ticks_to_release(self.commanded, path, opening=None)
        placement_ticks = estimated_ticks_to_release(HOME, nominal)
        if (staging_ticks is None or placement_ticks is None
                or obs["step"] + staging_ticks + placement_ticks + 65 >= 1200):
            return []
        self.staged_bolt = expected
        return path

    def recover_edge_nut(self, obs, release):
        aperture = obs["proprio"]["gripper"]
        if (self.regrasped_edge or obs["task_id"] != "bolt_and_nut_to_fixture"
                or not .185 < aperture < .275 or obs["step"] >= 650):
            return False

        remaining = self.moves[self.index + release.replace_count:]
        if remaining and not release.park:
            # Rejoin the already planned bolt pickup at its original start pose.
            rejoin = PathBuilder(HOME)
            try:
                rejoin.target(release.finish, 1., 3, .20)
            except ValueError:
                return False
            remaining = rejoin.moves + remaining

        palm, rotation = frames(self.commanded)[4:]
        axis = np.cross(rotation[:, 1], UP)
        axis /= np.linalg.norm(axis)
        high = max(.17, palm[2])
        centers = np.array([[.78, -.31], [.81, -.26], [.76, -.35]])
        centers = centers[fixture_clearance(release.fixture, centers) >= .105]
        for xy in clear_nut_setdowns(obs, centers):
            for angle in (.8, -.8):
                tilt = Rotation.from_rotvec(angle * axis).as_matrix() @ rotation
                place = np.r_[xy, TABLE + .065] - release.depth * tilt[:, 2]
                # Clear the table with both angled pads as the fingers open.
                floor = TABLE + .016 - FINGERTIP_OFFSET * min(0., tilt[2, 2]) + .052 * abs(tilt[2, 1])
                place[2] = max(floor, place[2])
                clear = np.r_[place[:2], high]
                builder = PathBuilder(self.commanded)
                try:
                    builder.line(np.r_[palm[:2], high], rotation, 0., .16)
                    builder.line(clear, tilt, 0., .21)
                    builder.line(place, tilt, 0., .10)
                    builder.target(builder.q, .77, 15, .20)
                    builder.line(clear, tilt, .77, .16)
                    # Keep the checked park route available for the usual wrist rescan.
                    park = PathBuilder(builder.q)
                    park.target(HOME, 1., 8, .20)
                except ValueError:
                    continue
                self.regrasped_edge = True
                self.nut_stage = NutStage(release.fixture, xy, remaining, park_before_rescan=park.moves[0])
                self.moves[self.index:] = builder.moves
                return True
        return False

    def clears_nut_pickup(self, fixture, moves):
        q, opening = self.commanded, self.gripper
        for move in moves:
            if move.nut_release is not None:
                return True
            if pickup_crosses_fixture(q, move.q, max(opening, move.gripper), fixture, check_home=True):
                return False
            q, opening = move.q, move.gripper
        return False

    def resume_nut_stage(self, obs):
        stage = self.nut_stage
        self.nut_stage = None
        if stage.inspection_fallback is not None:
            prior_error, fallback = stage.inspection_fallback
            nut = confirm_staged_flat_nut(obs, stage.fixture, M30_POCKET_MODEL, stage.center, prior_error)
            if nut is not None:
                moves = build_nut_path(self.commanded, stage.fixture, nut, self.motion["nut_to_fixture"])
                if moves:
                    return moves + stage.remaining
            return fallback
        if stage.park_before_rescan is not None:
            nut = confirm_flat_nut_from_fixed_views(obs, stage.fixture, M30_POCKET_MODEL, stage.center)
            if nut is not None:
                moves = build_nut_path(self.commanded, stage.fixture, nut, self.motion["nut_to_fixture"])
                if moves:
                    return moves + stage.remaining
            self.nut_stage = replace(stage, park_before_rescan=None)
            return [stage.park_before_rescan]
        if (not self.regrasped_edge and stage.parked_images is None and obs["step"] < 550
                and obs["task_id"] == "bolt_and_nut_to_fixture"):
            from .tray_nut import confirm_edge_nut_after_tip
            edge = confirm_edge_nut_after_tip(obs, stage.fixture, M30_POCKET_MODEL, stage.center)
            if edge is not None and fixture_clearance(stage.fixture, edge.center[:2]) >= .095:
                moves = build_nut_path(self.commanded, stage.fixture, edge, self.motion["nut_to_fixture"])
                if moves and self.clears_nut_pickup(stage.fixture, moves):
                    return moves + stage.remaining
        _, sources = locate_fixture_sources(obs, parked_images=stage.parked_images, staged_nut=stage.center)
        nut = sources.get("nut")
        moves = []
        if nut is not None and np.linalg.norm(nut.center[:2] - stage.center) < .055:
            moves = build_nut_path(self.commanded, stage.fixture, nut, self.motion["nut_to_fixture"])
        if moves:
            if (stage.parked_images is None and nut.error >= 3.15 and nut.center[0] > .82
                    and np.linalg.norm(nut.center[:2] - stage.center) > .009 and obs["step"] < 780):
                # The parked wrist view can crop a nut staged near the far edge.
                expected = np.r_[stage.center, TABLE + M30_POCKET_MODEL.geometry.heights["flat_nut"]]
                survey = centered_survey(self.commanded, expected, .255, ([.72, -.44], [.83, -.14]))
                if survey:
                    restore = PathBuilder(survey[-1].q)
                    try:
                        restore.target(self.commanded.copy(), 1., 5, .21)
                    except ValueError:
                        return moves + stage.remaining
                    fallback = restore.moves + moves + stage.remaining
                    self.nut_stage = replace(stage, inspection_fallback=(nut.error, fallback))
                    return survey
            return moves + stage.remaining
        if stage.parked_images is None:
            height = .255
            home = frames(HOME)[4]
            view_z = TABLE + .013 + home[2] - height
            center = wrist_camera().on_plane(np.array([[319.5, 179.5]]), view_z)[0, :2]
            camera_xy = np.clip(stage.center + home[:2] - center, [.72, -.44], [.80, -.14])
            moves = survey_moves(self.commanded, np.r_[camera_xy, height])
            if moves:
                self.nut_stage = replace(stage, parked_images=obs["images"].copy())
                return moves
            return stage.remaining
        builder = PathBuilder(self.commanded)
        builder.target(HOME, 1., 5, .20)
        return builder.moves + stage.remaining

    def center_held_m16(self, obs, target):
        if (obs["task_id"] != "bolt_and_nut_to_fixture" or not .132 < obs["proprio"]["gripper"] < .156
                or np.max(np.abs(self.commanded - obs["proprio"]["joint_pos"])) >= .020):
            return []
        from .held_bolt import held_m16_centering
        displacement = held_m16_centering(obs, target.m16_centering_limit)
        if displacement is None:
            return []
        palm, tool = frames(target.q)[4:]
        builder = PathBuilder(self.commanded)
        try:
            builder.line(palm + displacement, tool, 0., .065)
            builder.target(builder.q, target.gripper, target.dwell, target.speed)
        except ValueError:
            return []
        return builder.moves

    def needs_camera_refresh(self):
        if self.index < len(self.moves):
            move = self.moves[self.index]
            return move.nut_release is not None or bool(move.m16_centering_limit)
        return (
            self.initial_right is not None or self.staged_bolt is not None or self.fixture_scan is not None
            or self.nut_stage is not None or self.bore_stage is not None or self.washer_retry_pending
            or self.dropped_washer is not None
            or self.bolt_retry is not None or self.late_retry_survey is not None
            or self.unreachable_bolt_scan is not None or self.matching_survey is not None or self.matching_source_scan is not None
            or self.matching_polarity_scan is not None or self.matching_pair_scan is not None
            or self.matching_size_scan is not None
            or self.tray_backgrounds is not None or self.washer_scan is not None or self.mixed_bore is not None
            or self.tray_nut_search is not None or self.standing_tray_scan is not None
            or self.tray_pair_scan is not None or self.mixed_bolt_bore is not None or self.mixed_nuts is not None
            or self.washer_stack_scan is not None or self.mixed_tray is not None or self.named_tray_bolt is not None
            or self.ordered_nut_pending
        )

    def reset_motion(self, episode_id):
        self.episode_id = episode_id
        self.commanded = HOME.copy()
        self.moves = []
        self.index = 0
        self.waiting = 0
        self.flat_nut_apertures = ()
        self.gripper = 1.
        self.tracking_errors = 0
        self.recovery_target = None
        self.actions = {}
        self.regrasped_edge = False
        self.initial_right = None
        self.staged_bolt = None
        self.fixture_scan = None
        self.nut_stage = None
        self.bore_stage = None
        self.bolt_retry = None
        self.late_retry_survey = None
        self.unreachable_bolt_scan = None
        self.matching_survey = None
        self.matching_source_scan = None
        self.matching_polarity_scan = None
        self.matching_pair_scan = None
        self.matching_size_scan = None
        self.washer_retry_pending = False
        self.washer_scan = None
        self.washer_carry = None
        self.dropped_washer = None
        self.mixed_bore = None
        self.tray_nut_search = None
        self.tray_backgrounds = None
        self.blocked_tray_images = None
        self.standing_tray_scan = None
        self.tray_pair_scan = None
        self.mixed_bolt_bore = None
        self.named_tray_bolt = None
        self.mixed_nuts = None
        self.mixed_tray = None
        self.washer_stack_scan = None
        self.m16_rim_shift = None
        self.ordered_nut_pending = False

    def start(self, obs):
        self.reset_motion(obs["episode_id"])
        if obs["step"] != 0:
            return
        from .head_down_tray import begin, specified_size
        standing_size = specified_size(obs["instruction"])
        if standing_size is not None:
            self.moves, self.standing_tray_scan = begin(self.commanded, obs, standing_size)
            return
        if (self.m16_rim is not None and obs.get("task_id") == "bolt_and_nut_to_fixture"
                and not self.ordered_fixture_reference):
            self.m16_rim_shift = self.m16_rim.release_offset(obs)
        self.moves = self.plan(obs)
        if self.moves:
            if obs.get("task_id") == "bolt_to_tray" and "bolt" in obs["instruction"].lower():
                self.tray_backgrounds = obs["images"].copy()
            return
        builder = PathBuilder(HOME)
        try:
            builder.pose(np.array([.848, -.182, .285]), frames(HOME)[5], 1., .21, 13)
        except ValueError:
            return
        self.initial_right = obs["images"]["right"]
        self.moves = builder.moves

    def confirm_ordered_fixture(self, obs):
        scene = confirmed_fixture_pair_views(obs)
        if scene is None:
            return None
        fixture, views = scene
        _, sources = locate_fixture_sources(obs)
        bolt, nut = sources.get("bolt"), sources.get("nut")
        if bolt is None or nut is None or bolt.error >= 4.2 or nut.error >= 4.2:
            return None
        if (self.ordered_fixture_reference == "nearer_tray"
                and not bolt_is_nearer_tray(fixture, views, bolt, nut, TRAY)):
            return None
        return fixture, bolt, nut, views

    def act(self, obs):
        step = obs["step"]
        new_episode = self.episode_id != obs["episode_id"]
        if new_episode and self.route_fixture_pairs:
            self.ordered_fixture_reference = None
            self.ordered_fixture = None
            if step == 0 and obs["task_id"] != "bolt_to_tray":
                self.ordered_fixture_reference = ordered_fixture_reference(obs["instruction"])
                if self.ordered_fixture_reference:
                    self.ordered_fixture = self.confirm_ordered_fixture(obs)
            self.fixture_pair_route = self.ordered_fixture is not None or (
                step == 0 and obs["task_id"] not in ("bolt_to_tray", "bolt_and_nut_to_fixture")
                and matches_unordered_fixture_pair(obs)
            )
        if self.fixture_pair_route:
            obs = dict(obs, task_id="bolt_and_nut_to_fixture")
        if new_episode:
            self.start(obs)
        if step not in self.actions:
            self.actions[step] = self.next_action(obs)
        return self.actions[step]

    def next_action(self, obs):
        if self.recovery_target is not None:
            delta = step_towards(self.commanded, self.recovery_target, .08)
            self.commanded += delta
            return action(delta, self.gripper)
        if self.index >= len(self.moves) and self.standing_tray_scan is not None:
            from .head_down_tray import finish
            self.moves, self.standing_tray_scan = finish(self.commanded, obs, self.standing_tray_scan, self.motion)
            self.index = 0
        if self.index >= len(self.moves) and self.washer_stack_scan is not None:
            self.moves, self.washer_stack_scan = washer_stack.finish(
                self.commanded, obs, self.washer_stack_scan, self.motion["bolt_to_tray"])
            self.index = 0
        if self.index >= len(self.moves) and self.mixed_tray is not None:
            self.moves, self.mixed_tray = mixed_tray.finish(self.commanded, obs, self.mixed_tray, self.motion)
            self.index = 0
        if self.index >= len(self.moves) and self.mixed_nuts is not None:
            self.moves, self.mixed_nuts = mixed_nuts.finish(self, obs, self.mixed_nuts)
            self.index = 0
        if self.index >= len(self.moves) and self.mixed_bolt_bore is not None:
            self.moves, self.mixed_bolt_bore = mixed_bolts.finish(self, obs, self.mixed_bolt_bore)
            self.index = 0
        if self.index >= len(self.moves) and self.named_tray_bolt is not None:
            self.moves, self.named_tray_bolt = mixed_bolts.finish_single_tray_bolt(
                self.commanded, obs, self.named_tray_bolt, self.motion)
            self.index = 0
        if self.index >= len(self.moves) and self.tray_pair_scan is not None:
            self.moves, self.tray_pair_scan = finish_tray_pair(self.commanded, obs, self.tray_pair_scan, self.motion)
            self.index = 0
        if self.index >= len(self.moves) and self.nut_stage is not None:
            self.moves = self.resume_nut_stage(obs)
            self.index = 0
        if self.index >= len(self.moves) and self.bore_stage is not None:
            self.moves = self.resume_bore_stage(obs)
            self.index = 0
        if self.index >= len(self.moves) and self.matching_source_scan is not None:
            self.moves = self.resume_matching_source_scan(obs)
            self.index = 0
        if self.index >= len(self.moves) and self.matching_polarity_scan is not None:
            self.moves = self.resume_matching_polarity_scan(obs)
            self.index = 0
        if self.index >= len(self.moves) and self.matching_size_scan is not None:
            self.moves = self.resume_bolt_size_scan(obs)
            self.index = 0
        if self.index >= len(self.moves) and self.matching_pair_scan is not None:
            self.moves = self.resume_matching_pair_scan(obs)
            self.index = 0
        if self.index >= len(self.moves) and self.matching_survey is not None:
            self.moves = self.resume_matching_survey(obs)
            self.index = 0
        if self.index >= len(self.moves) and self.fixture_scan is not None:
            self.moves = self.resume_fixture_scan(obs)
            self.index = 0
        if self.index >= len(self.moves) and self.initial_right is not None:
            self.moves = self.plan(obs, self.initial_right)
            self.initial_right = None
            self.index = 0
        if self.index >= len(self.moves) and self.staged_bolt is not None:
            staged = self.staged_bolt
            fixture, sources = locate_fixture_sources(obs, staged)
            self.staged_bolt = None
            self.fixture_scan = None
            self.moves = []
            self.index = 0
            if "bolt" in sources:
                bolt = sources["bolt"]
                planned_axis = z_rotation(np.radians(staged[1]))[:, 0]
                if bolt.error > 3.75 and bolt.rotation[:, 0] @ planned_axis < .88 and obs["step"] < 825:
                    # Recheck a weak fit that disagrees with the direction of the setdown.
                    scan = FixtureScan(obs["images"].copy(), fixture, sources, staged, None)
                    self.moves = self.resurvey_staged_bolt(scan)
                if not self.moves:
                    self.moves = self.fixture_bore_path(self.commanded, fixture, bolt, staged=True)
            elif fixture is not None:
                self.moves = self.survey_fixture(obs, fixture, {}, staged)
        if self.index >= len(self.moves) and self.tray_backgrounds is not None:
            self.moves = self.retry_perched_bolt(obs)
            self.index = 0
        if self.index >= len(self.moves) and self.washer_scan is not None:
            self.moves = self.resume_washer_scan(obs)
            self.index = 0
        if self.index >= len(self.moves) and self.washer_retry_pending:
            self.moves = self.retry_washer(obs) or self.retry_block_washer(obs)
            self.index = 0
        if self.index >= len(self.moves) and self.dropped_washer is not None:
            location = self.dropped_washer
            self.dropped_washer = None
            self.moves = self.retry_washer(obs, dropped_near=location)
            self.index = 0
        if self.index >= len(self.moves) and self.unreachable_bolt_scan is not None:
            self.moves = self.resume_unreachable_bolt_scan(obs)
            self.index = 0
        if self.index >= len(self.moves) and self.late_retry_survey is not None:
            self.moves = self.finish_late_empty_retry(obs)
            self.index = 0
        if self.index >= len(self.moves) and self.bolt_retry is not None:
            self.moves = self.retry_bolt_pickup(obs)
            self.index = 0
        if self.index >= len(self.moves) and self.mixed_bore is not None:
            self.moves = self.resume_mixed_washer_bore(obs)
            self.index = 0
        if self.index >= len(self.moves) and self.tray_nut_search is not None:
            self.moves = self.resume_tray_nut(obs)
            self.index = 0
        if (self.index >= len(self.moves) and self.ordered_nut_pending
                and all(state is None for state in (self.staged_bolt, self.fixture_scan, self.bolt_retry,
                                                    self.late_retry_survey, self.unreachable_bolt_scan))):
            self.moves = self.resume_ordered_nut(obs)
            self.index = 0
        if self.index >= len(self.moves):
            return action(ZERO, self.gripper)
        if self.washer_carry is not None:
            self.check_washer_carry(obs)
        target = self.moves[self.index]
        if target.late_retry_pickup is not None:
            aperture = obs["proprio"]["gripper"]
            pickup = target.late_retry_pickup
            if pickup.retry_stage_at is not None:
                if aperture < .105 and obs["step"] < 480:
                    self.prepare_late_empty_retry(pickup)
                    if self.late_retry_survey is not None:
                        self.staged_bolt = None
            elif target.verify_late_retry:
                if not .105 < aperture < .185:
                    self.staged_bolt = None
                    lift = self.late_retry_lift(target.late_retry_pickup)
                    release = Waypoint(self.commanded.copy(), .49, 12, .16)
                    self.moves[self.index:] = [release] + lift
            elif aperture < .105 and 775 <= obs["step"] < 900:
                self.prepare_late_empty_retry(target.late_retry_pickup)
            target = self.moves[self.index]
            if target.late_retry_pickup is not None:
                target = replace(target, late_retry_pickup=None, verify_late_retry=False)
                self.moves[self.index] = target
        if target.bolt_pickup is not None:
            aperture = obs["proprio"]["gripper"]
            empty = aperture < .105
            wrong_end = .185 < aperture < .25
            pickup = target.bolt_pickup
            if pickup.staged and empty and 775 <= obs["step"] < 925:
                self.retry_empty_staged_pickup(pickup)
            elif (empty or wrong_end) and obs["step"] < 775:
                self.retreat_after_missed_pickup(pickup, wrong_end)
            target = self.moves[self.index]
        if target.m16_centering_limit:
            self.moves[self.index] = replace(target, m16_centering_limit=0.)
            centered = self.center_held_m16(obs, target)
            if centered:
                self.moves[self.index:self.index + 1] = centered
            target = self.moves[self.index]
        if target.nut_release is not None and self.recover_edge_nut(obs, target.nut_release):
            target = self.moves[self.index]
        if target.nut_release is not None:
            release = target.nut_release
            aperture = obs["proprio"]["gripper"]
            choice = self.nut_release_action(self.commanded, release, aperture)
            held_offset = None
            if self.held_nut_model is not None and aperture > .24 and release.depth == .127:
                held_offset = self.held_nut_model.release_offset(obs)
            adjustment = RELEASE_ADJUSTMENTS[choice]
            measured_yaw = held_nut_yaw(obs, aperture) if release.depth == .127 else None
            updated = align_nut_release(self.commanded, release, aperture, adjustment, held_offset,
                                        measured_yaw=measured_yaw)
            if not updated and measured_yaw is not None:
                updated = align_nut_release(self.commanded, release, aperture, adjustment, held_offset)
            if held_offset is not None and not updated:
                updated = align_nut_release(self.commanded, release, aperture, adjustment)
            if choice and not updated:
                updated = align_nut_release(self.commanded, release, aperture)
            if updated:
                self.moves[self.index:self.index + release.replace_count] = updated
            else:
                self.moves[self.index] = replace(target, nut_release=None)
            target = self.moves[self.index]
        measured = np.asarray(obs["proprio"]["joint_pos"])
        if np.max(np.abs(self.commanded - measured)) > .075:
            self.tracking_errors += 1
        else:
            self.tracking_errors = 0
        if self.tracking_errors >= 4:
            # Unload the contact by tracking back toward the measured joints.
            self.recovery_target = measured
            delta = step_towards(self.commanded, measured, .08)
            self.commanded += delta
            self.moves.clear()
            self.initial_right = None
            self.staged_bolt = None
            self.fixture_scan = None
            self.nut_stage = None
            self.bore_stage = None
            self.bolt_retry = None
            self.late_retry_survey = None
            self.unreachable_bolt_scan = None
            self.matching_survey = None
            self.matching_source_scan = None
            self.matching_polarity_scan = None
            self.matching_pair_scan = None
            self.matching_size_scan = None
            self.washer_retry_pending = False
            self.washer_scan = None
            self.washer_carry = None
            self.dropped_washer = None
            self.mixed_bore = None
            self.tray_nut_search = None
            self.tray_backgrounds = None
            self.blocked_tray_images = None
            self.standing_tray_scan = None
            self.tray_pair_scan = None
            self.mixed_bolt_bore = None
            self.named_tray_bolt = None
            self.mixed_nuts = None
            self.mixed_tray = None
            self.washer_stack_scan = None
            return action(delta, self.gripper)
        delta = step_towards(self.commanded, target.q, target.speed)
        self.commanded += delta
        self.gripper = target.gripper
        distance = np.max(np.abs(target.q - measured))
        aperture = obs["proprio"]["gripper"]
        settled = False
        if (target.settle_flat_nut_grasp and obs.get("task_id") == "bolt_and_nut_to_fixture"
                and distance < .008 and np.max(np.abs(obs["proprio"]["joint_vel"])) < .025
                and .345 < aperture < .375):
            self.flat_nut_apertures = (*self.flat_nut_apertures[-2:], aperture)
            samples = self.flat_nut_apertures
            settled = self.waiting >= 11 and len(samples) == 3 and max(samples) - min(samples) <= .0008
        else:
            self.flat_nut_apertures = ()
        if np.max(np.abs(self.commanded - target.q)) <= 1e-5 and (distance < .028 or self.waiting > 45):
            if self.waiting >= target.dwell or settled:
                if target.washer_hold_range is not None and (
                        distance >= .028 or not target.washer_hold_range[0] < aperture < target.washer_hold_range[1]):
                    # Keep the uncertain grasp over the source rather than carrying it to the standing bolt.
                    del self.moves[self.index + 1:]
                elif target.washer_lift_fixture is not None and distance < .028 and aperture < .105:
                    self.park_after_empty_washer(target.washer_lift_fixture)
                self.index += 1
                self.waiting = 0
            else:
                self.waiting += 1
        elif np.max(np.abs(self.commanded - target.q)) <= 1e-5:
            self.waiting += 1
        return action(delta, self.gripper)
