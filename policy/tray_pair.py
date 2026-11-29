"""Place two explicitly named flat bolts into their RGB-confirmed tray slots."""
from dataclasses import dataclass, replace
from math import pi, sqrt
import re

import numpy as np

from . import fasteners as arm
from .arm import TABLE, z_rotation
from .fixture_vision import SourcePose, fit_part, silhouettes
from .goal_vision import SEATS, coarse_bolt_source, observed_scene, source_masks
from .tray_nut import nut_silhouette_errors as silhouette_errors
from .tray_nut import projected_mask, tray_goal_masks
from .vision import Part, decode, fixture_transform, neutral_foreground, wrist_camera

MODELS = {model.size: model for model in SEATS if model.kind == "bolt"}
SLOTS = ((-.0735, -.0555), (-.0735, .0555))
NEAR_PICKUP_OPENING = .62
BOLT = r"m(?:16(?:\s*[x×]\s*50)?|24(?:\s*[x×]\s*70)?)"
INTENT = re.compile(
    rf"(?:put|place|move|set|lay) (?:both )?(?:the )?(?P<first>{BOLT})(?P<lead> bolt)?"
    rf" and (?:the )?(?P<second>{BOLT})(?P<tail> bolts?)?"
    r" (?:flat )?(?:in|into|inside) (?:the )?tray\.?"
)


@dataclass(frozen=True)
class TrayPairScan:
    fixture: np.ndarray
    order: tuple[int, ...]
    first_center: np.ndarray | None
    expected: np.ndarray | None = None
    oblique: bool = False
    observation: SourcePose | None = None
    viewpoint: np.ndarray | None = None
    retargeted: bool = False


def requested_pair(instruction):
    match = INTENT.fullmatch(" ".join(instruction.lower().split()))
    return bool(match and (match["lead"] or match["tail"])
                and {match["first"][1:3], match["second"][1:3]} == {"16", "24"})


def tray_slot_scores(fixture, views, slot, *, half_extent=.045):
    colors = tray_goal_masks(fixture, views, slot, half_extent=half_extent)
    yaw = z_rotation(fixture[2] + pi / 2)
    scores = {}
    for size, model in MODELS.items():
        height = model.geometry.heights["flat_bolt"]
        center = fixture_transform(np.r_[slot, TABLE + .004 + height], fixture)
        vertices = model.geometry.vertices @ yaw.T + center
        votes = []
        for camera, foreground, visible in colors:
            prediction = projected_mask(camera, vertices, foreground.shape) & visible
            if np.count_nonzero(prediction) >= 22:
                shared = np.count_nonzero(prediction & foreground)
                total = np.count_nonzero(prediction | foreground)
                votes.append(shared / max(1, total))
        scores[size] = float(np.mean(sorted(votes)[-2:])) if len(votes) >= 2 else 0.
    return scores


def goal_order(fixture, views):
    ratings = [tray_slot_scores(fixture, views, slot) for slot in SLOTS]
    order = tuple(max(scores, key=scores.get) for scores in ratings)
    if set(order) == {16, 24} and all(scores[size] >= .48 for size, scores in zip(order, ratings)):
        return order
    return None


def fit_near(model, masks, fixture, expected, tolerance):
    nearby = []
    height = TABLE + model.geometry.heights["flat_bolt"]
    for camera, shapes in masks:
        if not shapes:
            continue
        centers = camera.on_plane(np.array([shape.center for shape in shapes]), height)
        nearby.append((camera, [shape for shape, center in zip(shapes, centers)
                                if np.linalg.norm(center[:2] - expected[:2]) < tolerance]))
    return fit_part("bolt", nearby, fixture, staged=(expected[:2], None), geometry=model.geometry)


def competing_size_error(size, masks, fixture, source, tolerance, distance):
    fits = [fit_near(model, masks, fixture, source.center, tolerance)
            for other, model in MODELS.items() if other != size]
    return min((fit.error for fit in fits if fit is not None
                and np.linalg.norm(fit.center[:2] - source.center[:2]) < distance), default=float("inf"))


def first_source(masks, fixture):
    model = MODELS[16]
    source = fit_part("bolt", masks, fixture, geometry=model.geometry)
    if (source is None or source.mode != "flat_bolt" or source.error > 4.3
            or arm.fixture_clearance(fixture, source.center[:2]) < .085):
        return None, False
    errors = silhouette_errors(source, model, masks)
    competing = competing_size_error(16, masks, fixture, source, .046, .040)
    return source, len(errors) >= 2 and errors[1] <= 4.6 and competing >= source.error + .36


def separate_source(source, claimed):
    return source is not None and (claimed is None or np.linalg.norm(source.center[:2] - claimed[:2]) >= .090)


def aim_second(obs, scan):
    _, views = observed_scene(obs)
    masks = source_masks(views)
    model = MODELS[24]
    source = fit_part("bolt", masks, scan.fixture, geometry=model.geometry, exclude=(scan.first_center,))
    if not separate_source(source, scan.first_center):
        source = coarse_bolt_source(model, masks, scan.fixture, (scan.first_center,))
    if separate_source(source, scan.first_center):
        return source.center
    # When goal subtraction breaks up the outline, use steel color only to aim a fresh survey.
    return aim_from_steel(obs, scan, views, model)


def steel_silhouettes(frame):
    blue, _, red = frame.astype(np.int16).transpose(2, 0, 1)
    steel = (np.mean(frame, axis=2) > 87) & (blue >= red - 5) & (np.ptp(frame, axis=2) < 23)
    return silhouettes(steel)


def aim_from_steel(obs, scan, views, model, *, fixed_only=False):
    if not views:
        return None
    fixed = [(camera, steel_silhouettes(frame)) for camera, frame, _ in views[1:]]
    masks = fixed
    if not fixed_only:
        wrist = wrist_camera(np.asarray(obs["proprio"]["joint_pos"]))
        masks = [(wrist, steel_silhouettes(views[0][1]))] + fixed
    source = fit_part("bolt", masks, scan.fixture, geometry=model.geometry, exclude=(scan.first_center,))
    if (not separate_source(source, scan.first_center) or source.mode != "flat_bolt"
            or source.error > 4.25 or arm.fixture_clearance(scan.fixture, source.center[:2]) < .105):
        return None
    fixed_errors = silhouette_errors(source, model, fixed)
    return source.center if fixed_errors and fixed_errors[0] < 3.25 else None


def retarget_medium(q, obs, scan):
    if scan.first_center is None or scan.retargeted or obs["step"] >= 650:
        return [], None
    _, views = observed_scene(obs)
    expected = aim_from_steel(obs, scan, views, MODELS[24], fixed_only=True)
    if expected is None or not .026 < np.linalg.norm(expected[:2] - scan.expected[:2]) < .085:
        return [], None
    moves = focus(q, expected)
    # Confirm the new anchor from fresh views without carrying over the previous wrist fit.
    updated = replace(scan, expected=expected, retargeted=True, oblique=False, observation=None, viewpoint=None)
    return (moves, updated) if moves else ([], None)


def close_confirmation(obs, size, scan):
    camera = wrist_camera(np.asarray(obs["proprio"]["joint_pos"]))
    frame = decode(obs["images"]["wrist"])
    gray = np.mean(frame, axis=2)
    blue, _, red = frame.astype(np.int16).transpose(2, 0, 1)
    chroma = np.ptp(frame, axis=2)
    neutral = neutral_foreground(frame)
    masks = (neutral & (gray > 112),
             (gray > 90) & (blue >= red - 4) & (chroma < 19),
             (gray > 82) & (blue >= red - 5) & (chroma < 22))
    _, views = observed_scene(obs)
    fixed = source_masks(views[1:])
    model = MODELS[size]
    wrist_views = [[(camera, silhouettes(mask))] for mask in masks]
    larger = []
    if size in (16, 24):
        # A fragment in one mask can fit a smaller bolt while another mask shows the whole part.
        larger_model = MODELS[24 if size == 16 else 30]
        larger_views = wrist_views
        if size == 16:
            # The lower contrast threshold preserves the far end of some M24 shafts.
            larger_views = wrist_views + [[(camera, silhouettes(neutral & (gray > 91)))]]
        larger = [fit_near(larger_model, wrist, scan.fixture, scan.expected, .093) for wrist in larger_views]
        larger = [fit for fit in larger if fit is not None and fit.error < 3.25]
    wrist_fits, confirmed = [], []
    distinct_view = scan.viewpoint is not None and np.linalg.norm(camera.origin - scan.viewpoint) >= .055
    for wrist in wrist_views:
        source = fit_near(model, wrist, scan.fixture, scan.expected, .093)
        if (not separate_source(source, scan.first_center) or source.error >= 3.9
                or np.linalg.norm(source.center[:2] - scan.expected[:2]) >= .075
                or arm.fixture_clearance(scan.fixture, source.center[:2]) < .105):
            continue
        competing = competing_size_error(size, wrist, scan.fixture, source, .041, .037)
        if competing < source.error + .58:
            continue
        if any(fit.error + .30 < source.error and np.linalg.norm(fit.center[:2] - source.center[:2]) < .024
               and abs(fit.rotation[:, 0] @ source.rotation[:, 0]) > .90 for fit in larger):
            continue
        errors = silhouette_errors(source, model, fixed)
        if errors and errors[0] < 4.8:
            confirmed.append(source)
        if source.error < 3.25 and competing >= source.error + .70:
            wrist_fits.append(source)
            # Axial heading is sufficient for this flat tray transfer.
            prior = scan.observation
            if (distinct_view and prior is not None and np.linalg.norm(source.center[:2] - prior.center[:2]) < .012
                    and abs(source.rotation[:, 0] @ prior.rotation[:, 0]) > .93):
                confirmed.append(source)
    return (min(confirmed, key=lambda source: source.error, default=None),
            min(wrist_fits, key=lambda source: source.error, default=None), camera.origin)


def clear_small_pickup(q, fixture, moves):
    # The first waypoint closes the empty jaws in place. Check the full opening
    # there and the narrowed envelope through descent and the first high lift.
    if arm.pickup_crosses_fixture(q, moves[0].q, 1., fixture, check_home=True):
        return False
    previous = moves[0].q
    closed = False
    for move in moves[1:]:
        if arm.pickup_crosses_fixture(previous, move.q, NEAR_PICKUP_OPENING + .05, fixture, check_home=True):
            return False
        closed |= move.gripper == 0.
        if closed and arm.frames(move.q)[4][2] >= .150:
            return True
        previous = move.q
    return False


def place(q, fixture, size, source, slot, motion):
    model = MODELS[size]
    geometry = model.geometry.vertices
    heights = (geometry @ source.rotation.T)[:, 2] + source.center[2]
    part = Part(source.center, source.rotation[:, 0], model.radius * sqrt(3),
                np.ptp(geometry[:, 0]), heights.min(), heights.max(), 1.)
    near_fixture = size == 16 and arm.fixture_clearance(fixture, source.center[:2]) < .105
    if near_fixture:
        local = (source.center[:2] - fixture[:2]) @ z_rotation(fixture[2])[:2, :2]
        if local[0] <= .125:
            return []
    try:
        moves = arm.build_skill(q, fixture, ("bolt", "bolt_to_tray", part, slot), motion,
                                approach_open=NEAR_PICKUP_OPENING if near_fixture else 1.)
    except ValueError:
        return []
    return moves if not near_fixture or clear_small_pickup(q, fixture, moves) else []


def focus(q, expected, oblique=False):
    return arm.centered_survey(q, expected, .266 if oblique else .254,
                               ([.44, -.53], [.90, -.04]), yaw=.49 if oblique else 0.)


def begin(q, obs, motion):
    fixture, views = observed_scene(obs)
    if fixture is None:
        return [], None
    order = goal_order(fixture, views)
    if order is None:
        return [], None
    source, confirmed = first_source(source_masks(views), fixture)
    if source is None:
        return [], None
    if not confirmed:
        if arm.fixture_clearance(fixture, source.center[:2]) < .105:
            return [], None
        moves = focus(q, source.center)
        return (moves, TrayPairScan(fixture, order, None, expected=source.center)) if moves else ([], None)
    moves = place(q, fixture, 16, source, SLOTS[order.index(16)], motion)
    return (moves, TrayPairScan(fixture, order, source.center)) if moves else ([], None)


def finish(q, obs, scan, motion):
    if obs["step"] >= 850:
        return [], None
    if scan.expected is None:
        expected = aim_second(obs, scan)
        moves = focus(q, expected) if expected is not None else []
        return (moves, replace(scan, expected=expected)) if moves else ([], None)
    size = 16 if scan.first_center is None else 24
    source, observed, viewpoint = close_confirmation(obs, size, scan)
    if source is None:
        if scan.oblique:
            return retarget_medium(q, obs, scan)
        moves = focus(q, scan.expected, oblique=True)
        updated = replace(scan, oblique=True, observation=observed, viewpoint=viewpoint)
        return (moves, updated) if moves else ([], None)
    if arm.pickup_crosses_fixture(q, arm.HOME, 1., scan.fixture):
        return [], None
    builder = arm.PathBuilder(q)
    try:
        builder.target(arm.HOME, 1., 6, .21)
    except ValueError:
        return [], None
    moves = place(arm.HOME, scan.fixture, size, source, SLOTS[scan.order.index(size)], motion)
    if not moves:
        return [], None
    next_scan = TrayPairScan(scan.fixture, scan.order, source.center) if size == 16 else None
    return builder.moves + moves, next_scan
