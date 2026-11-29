"""Place a flat bolt and a washer into the two slots shown in the goal photos."""
from dataclasses import dataclass, replace
import re

import numpy as np

from . import fasteners as arm
from .arm import TABLE, z_rotation
from .fixture_vision import ring
from .goal_vision import WASHER_GEOMETRY, coarse_bolt_source, observed_scene, source_masks
from .mixed_bolts import fit_source, parked_confirmed
from .tray_nut import projected_mask, tray_goal_masks
from .tray_pair import MODELS, SLOTS, TrayPairScan, aim_from_steel, close_confirmation, focus, place, tray_slot_scores
from .tray_vision import locate_table_washer
from .vision import Part, cyan, decode, fixture_transform, wrist_camera
from .washer_identity import corroborates_table_washer

BOLT = r"m(?P<size>16(?:\s*[x×]\s*50)?|24(?:\s*[x×]\s*70)?) bolt"
WASHER = r"(?:m33 )?washer"
VERB = r"(?:put|place|move|set|lay)"
DESTINATION = r"(?:flat )?(?:in|into|inside) (?:the )?tray"
INTENTS = [re.compile(rf"{VERB} (?:both )?(?:the )?{a} and (?:the )?{b} {DESTINATION}\.?",
                      re.IGNORECASE) for a, b in ((BOLT, WASHER), (WASHER, BOLT))]
UNSPECIFIED_SIZE = 0
GENERIC_INTENT = re.compile(
    rf"{VERB} (?:both )?(?:the )?washer and (?:the )?bolt (?:in|into|inside) (?:the )?tray\.?",
    re.IGNORECASE,
)
WASHER_BORE = np.column_stack((ring(.012, 20), np.zeros(20)))


@dataclass(frozen=True)
class MixedTray:
    scan: TrayPairScan
    bolt_size: int
    bolt_slot: tuple[float, float]
    washer_slot: tuple[float, float]
    background: dict[str, str]
    surveying: bool = False
    washer_empty: bool = False
    washer_retried: bool = False


def requested(instruction):
    text = " ".join(instruction.split())
    for pattern in INTENTS:
        match = pattern.fullmatch(text)
        if match is not None:
            return int(match["size"][:2])
    return UNSPECIFIED_SIZE if GENERIC_INTENT.fullmatch(text) else None


def washer_view_support(fixture, views, slot, *, half_extent):
    center = fixture_transform(np.r_[slot, TABLE + .0065], fixture)
    disc = WASHER_GEOMETRY.vertices + center
    bore = WASHER_BORE + center
    support = []
    for (camera, _, target), (_, observed, visible) in zip(
            views, tray_goal_masks(fixture, views, slot, half_extent=half_extent)):
        outline = projected_mask(camera, disc, target.shape[:2]) & visible
        if np.count_nonzero(outline) < 40:
            continue
        overlap = np.count_nonzero(outline & observed) / max(1, np.count_nonzero(outline | observed))
        opening = projected_mask(camera, bore, target.shape[:2]) & visible
        hole = np.mean(cyan(target)[opening]) if np.count_nonzero(opening) >= 20 else 0.
        support.append((overlap, hole))
    return support


def washer_outline(fixture, views, slot, *, finishing=False):
    support = washer_view_support(fixture, views, slot, half_extent=.040)
    openings = any(hole >= .60 for _, hole in support)
    margin = .39 if finishing else .51
    if openings and len(support) >= 2 and sorted(overlap for overlap, _ in support)[-2] >= margin:
        return True
    if finishing:
        return False
    ring_views = [overlap for overlap, hole in support if hole >= .62]
    return len(ring_views) >= 2 and max(ring_views) >= .76 and sorted(ring_views)[-2] >= .43


def shifted_washer_outline(fixture, views, slot):
    # Leave enough space for the length of the bolt and the washer's radius.
    outward = np.sign(slot[1])
    for distance in (-.020, -.015, -.010, .010, .015, .020, .025):
        shifted = (slot[0], slot[1] + outward * distance)
        support = washer_view_support(fixture, views, shifted, half_extent=.046)
        if sum(overlap >= .58 and hole >= .60 for overlap, hole in support) >= 2:
            return True
    return False


def medium_bolt_extension(fixture, views, slot):
    yaw = z_rotation(fixture[2] + np.pi / 2)
    vertices = []
    for size in (16, 24):
        model = MODELS[size]
        height = model.geometry.heights["flat_bolt"]
        center = fixture_transform(np.r_[slot, TABLE + .004 + height], fixture)
        vertices.append(model.geometry.vertices @ yaw.T + center)
    supported = 0
    for camera, observed, visible in tray_goal_masks(fixture, views[1:], slot, half_extent=.047):
        smaller, medium = (projected_mask(camera, part, observed.shape) for part in vertices)
        extension = medium & ~smaller & visible
        if np.count_nonzero(extension) >= 45 and np.mean(observed[extension]) >= .48:
            supported += 1
    return supported == 2


def identified_slots(fixture, views, requested_size):
    sizes = (16, 24) if requested_size == UNSPECIFIED_SIZE else (requested_size,)
    slot_roles = []
    for bolt_slot, washer_slot in (SLOTS, SLOTS[::-1]):
        scores = tray_slot_scores(fixture, views, bolt_slot)
        for size in sizes:
            rivals = max(score for other, score in scores.items() if other != size)
            if scores[size] < .48 or scores[size] < rivals:
                continue
            if scores[size] < rivals + .065 and not (size == 24 and scores[24] >= scores[30] + .065
                    and medium_bolt_extension(fixture, views, bolt_slot)):
                continue
            if washer_outline(fixture, views, washer_slot):
                slot_roles.append((size, bolt_slot, washer_slot))
    return slot_roles[0] if len(slot_roles) == 1 else None


def begin(q, obs, size, motion):
    fixture, views = observed_scene(obs)
    if fixture is None:
        return [], None
    slots = identified_slots(fixture, views, size)
    if slots is None:
        return [], None
    size, bolt_slot, washer_slot = slots
    washer = locate_table_washer(obs)
    if (washer is None or arm.fixture_clearance(fixture, washer) < .115
            or not corroborates_table_washer(fixture, views, washer)):
        return [], None
    center = np.r_[washer, TABLE + .003]
    masks = source_masks(views)
    model = MODELS[size]
    bolt = fit_source(model, masks, fixture, (center,)) or coarse_bolt_source(model, masks, fixture, (center,))
    scan = TrayPairScan(fixture, (size, 0), center)
    expected = bolt.center if bolt is not None else aim_from_steel(obs, scan, views, model)
    if (expected is None or np.linalg.norm(expected[:2] - washer) < .110
            or arm.fixture_clearance(fixture, expected[:2]) < .105):
        return [], None
    part = Part(center, np.array([0., 1., 0.]), .060, .060, TABLE, TABLE + .006, 0.)
    try:
        moves = arm.build_skill(q, fixture, ("washer", "bolt_to_tray", part, washer_slot), motion,
                                check_washer_lift=True)
    except ValueError:
        return [], None
    return moves, MixedTray(replace(scan, expected=expected), size, bolt_slot, washer_slot, obs["images"].copy())


def observe_bolt(obs, state, views):
    scan = state.scan
    masks = source_masks(views)
    model = MODELS[state.bolt_size]
    source = fit_source(model, masks, scan.fixture, (scan.first_center,))
    if (source is not None and source.mode == "flat_bolt"
            and np.linalg.norm(source.center[:2] - scan.expected[:2]) < .048
            and parked_confirmed(source, model, masks, scan.fixture)):
        return source
    return None


def park_open(q, fixture):
    if arm.pickup_crosses_fixture(q, arm.HOME, 1., fixture, check_home=True):
        return []
    park = arm.PathBuilder(q)
    try:
        park.target(arm.HOME, 1., 5, .21)
    except ValueError:
        return []
    return park.moves


def clear_pickup(q, fixture, moves):
    opening, closed = 1., False
    for move in moves:
        if arm.pickup_crosses_fixture(q, move.q, max(opening, move.gripper), fixture, check_home=True):
            return False
        q, opening = move.q, move.gripper
        closed |= opening == 0.
        if closed and arm.frames(q)[4][2] >= .150:
            return True
    return False


def retry_empty_washer(q, obs, state, motion):
    if state.washer_retried or obs["step"] >= 510:
        return [], None
    scan = state.scan
    _, views = observed_scene(obs)
    center = locate_table_washer(obs)
    if (not views or center is None or np.linalg.norm(center - scan.first_center[:2]) > .018
            or arm.fixture_clearance(scan.fixture, center) < .115
            or np.linalg.norm(center - scan.expected[:2]) < .110
            or not corroborates_table_washer(scan.fixture, views, center)):
        return [], None
    grasp = np.r_[center, TABLE + .003]
    part = Part(grasp, np.array([0., 1., 0.]), .060, .060, TABLE, TABLE + .006, 0.)
    try:
        moves = arm.build_skill(q, scan.fixture, ("washer", "bolt_to_tray", part, state.washer_slot), motion,
                                check_washer_lift=True, align_washer=False)
    except ValueError:
        return [], None
    return moves, replace(state, scan=replace(scan, first_center=grasp), washer_empty=False, washer_retried=True)


def confirm_bolt_from_another_wrist_view(q, obs, state, observed, viewpoint):
    scan = state.scan
    if (state.bolt_size != 24 or scan.retargeted or scan.observation is not None
            or observed is None or viewpoint is None or observed.error >= 2.8 or obs["step"] >= 670
            or np.linalg.norm(observed.center[:2] - scan.expected[:2]) >= .040
            or arm.fixture_clearance(scan.fixture, observed.center[:2]) < .115):
        return [], None
    moves = arm.centered_survey(q, observed.center, .267, ([.44, -.53], [.90, -.04]), yaw=.97)
    if (not moves or arm.pickup_crosses_fixture(q, moves[0].q, 1., scan.fixture, check_home=True)
            or np.linalg.norm(wrist_camera(moves[-1].q).origin - viewpoint) < .062):
        return [], None
    updated = replace(scan, expected=observed.center, observation=observed, viewpoint=viewpoint, retargeted=True)
    return moves, replace(state, scan=updated)


def finish(q, obs, state, motion):
    scan = state.scan
    if obs["step"] >= 820:
        return [], None
    if state.washer_empty:
        return retry_empty_washer(q, obs, state, motion)
    if not state.surveying:
        _, views = observed_scene(obs)
        if len(views) != 3:
            return [], None
        cameras = ("wrist", "left", "right")
        comparison = [(camera, decode(state.background[name]), current)
                      for name, (camera, current, _) in zip(cameras, views)]
        # The transfer returns home, so its wrist image can be compared with the parked background.
        if np.max(np.abs(np.asarray(obs["proprio"]["joint_pos"]) - arm.HOME)) >= .06:
            comparison = comparison[1:]
        if (not washer_outline(scan.fixture, comparison, state.washer_slot, finishing=True)
                and not shifted_washer_outline(scan.fixture, comparison, state.washer_slot)):
            return [], None
        source = observe_bolt(obs, state, views)
        if source is not None:
            return place(q, scan.fixture, state.bolt_size, source, state.bolt_slot, motion), None
        moves = focus(q, scan.expected)
        return (moves, replace(state, surveying=True)) if moves else ([], None)
    source, observed, viewpoint = close_confirmation(obs, state.bolt_size, scan)
    if scan.retargeted:
        if (observed is None or np.linalg.norm(viewpoint - scan.viewpoint) < .055
                or np.linalg.norm(observed.center[:2] - scan.observation.center[:2]) >= .012
                or abs(observed.rotation[:, 0] @ scan.observation.rotation[:, 0]) <= .93):
            return [], None
        source = observed
    if source is None:
        if scan.oblique:
            return confirm_bolt_from_another_wrist_view(q, obs, state, observed, viewpoint)
        moves = focus(q, scan.expected, oblique=True)
        if (moves and observed is not None
                and np.linalg.norm(wrist_camera(moves[-1].q).origin - viewpoint) < .060):
            wider = arm.centered_survey(q, scan.expected, .266, ([.44, -.53], [.90, -.04]), yaw=.66)
            if wider and np.linalg.norm(wrist_camera(wider[-1].q).origin - viewpoint) >= .060:
                moves = wider
        updated = replace(scan, oblique=True, observation=observed, viewpoint=viewpoint)
        return (moves, replace(state, scan=updated)) if moves else ([], None)
    moves = place(q, scan.fixture, state.bolt_size, source, state.bolt_slot, motion)
    if moves and clear_pickup(q, scan.fixture, moves):
        return moves, None
    park = park_open(q, scan.fixture)
    if not park:
        return [], None
    moves = place(arm.HOME, scan.fixture, state.bolt_size, source, state.bolt_slot, motion)
    return (park + moves, None) if moves else ([], None)
