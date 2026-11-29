"""Find matching fixture seats from the goal images and the public part dimensions."""
from dataclasses import dataclass
from math import pi, sqrt
import re

import cv2
import numpy as np

from .arm import HOME, TABLE, z_rotation
from .fixture_vision import DIRECTIONS, PartGeometry, SourcePose, fit_part, left_camera, prism, ring, silhouettes
from .vision import calibrate, changed_pixels, cyan, decode, fixture_transform, mask_at, neutral_foreground, wrist_camera


@dataclass(frozen=True)
class SeatModel:
    kind: str
    size: int
    center: tuple[float, float]
    visible_height: float
    radius: float
    length: float
    geometry: PartGeometry


def bore(size, xy, length, head, flats, resting_height):
    total = length + head
    vertices = np.vstack((prism(ring(size / 2000, 12), -total / 2, total / 2 - head),
                          prism(ring(flats / sqrt(3), 6, pi / 6), total / 2 - head, total / 2)))
    geometry = PartGeometry(vertices[:, [2, 0, 1]], {"flat_bolt": resting_height})
    return SeatModel("bolt", size, xy, .119, flats / sqrt(3), length, geometry)


def pocket(size, xy, flats, thickness, floor):
    radius = flats / sqrt(3)
    geometry = PartGeometry(prism(ring(radius, 6, pi / 6), -thickness / 2, thickness / 2),
                            {"flat_nut": thickness / 2, "edge_nut": flats / 2})
    return SeatModel("nut", size, xy, floor + thickness, radius, thickness, geometry)


M16_BORE_MODEL = bore(16, (.0072, .0035), .050, .010, .024, .010)
M30_POCKET_MODEL = pocket(30, (.07735, .07750), .046, .0256, .102)
SEATS = (
    M16_BORE_MODEL,
    bore(24, (.0072, .086), .070, .015, .036, .015),
    bore(30, (.0072, -.0825), .100, .0187, .046, .0196),
    pocket(24, (.07735, -.0825), .036, .0215, .105),
    M30_POCKET_MODEL,
    pocket(36, (.07735, -.005), .055, .031, .100),
)
WASHER_GEOMETRY = PartGeometry(prism(ring(.030, 20), -.0025, .0025), {"flat_washer": .0025})
WASHER_SEATS = tuple(SeatModel("washer", seat.size, seat.center, .120, .030, .005, WASHER_GEOMETRY)
                     for seat in SEATS if seat.kind == "bolt")


def seat_evidence(model, fixture, views):
    center = fixture_transform(np.array([*model.center, TABLE + model.visible_height]), fixture)
    ring_points = center + np.column_stack((ring(.80 * model.radius, 12), np.zeros(12)))
    votes = []
    for camera, current, goal in views:
        path = np.rint(camera.project(ring_points)).astype(np.int32)
        mask = np.zeros(goal.shape[:2], dtype=np.uint8)
        cv2.fillConvexPoly(mask, path, 1)
        in_seat = mask.astype(bool)
        if np.count_nonzero(in_seat) < 15:
            continue
        changed = np.mean(np.abs(current.astype(np.int16) - goal.astype(np.int16)), axis=2) > 17
        light = np.mean(goal, axis=2) > 48
        material = ~cyan(goal) & light
        votes.append(float(np.mean((changed & material)[in_seat])))
    return float(np.mean(votes)) if votes else 0.


def observed_scene(obs):
    goals = {name: decode(obs["goal"][name]) for name in ("left", "right", "wrist")}
    calibration = calibrate(goals["wrist"], goals["right"])
    if calibration is None:
        return None, []
    fixture, wrist, right = calibration
    left = left_camera(right.focal, fixture, goals["left"])
    views = [(camera, decode(obs["images"][name]), goals[name])
             for name, camera in (("wrist", wrist), ("left", left), ("right", right))]
    return fixture, views


def matches_unordered_fixture_pair(obs):
    """Use the two confirmed goal seats to select the M16 and M30 fixture planner."""
    instruction = obs["instruction"].lower()
    parts = re.findall(r"\b(?:bolts?|nuts?|washers?)\b", instruction)
    other_requirements = (r"\b(?:first|then|before|after|last|followed|order|"
                          r"tray|stack|leave|keep|avoid|without|remove|empty|loose|do not|don't)\b")
    if (sorted(parts) != ["bolt", "nut"] or re.search(other_requirements, instruction)
            or re.search(r"\bm\s*\d+\b", instruction) or " and " not in instruction
            or "pocket" not in instruction or not any(term in instruction for term in ("hole", "bore"))):
        return False

    return confirmed_fixture_pair_views(obs) is not None


def confirmed_fixture_pair_views(obs):
    fixture, views = observed_scene(obs)
    if fixture is None or len(views) != 3:
        return None
    for target in (M16_BORE_MODEL, M30_POCKET_MODEL):
        support = seat_evidence(target, fixture, views)
        if support < .50:
            return None
        competing = max(seat_evidence(seat, fixture, views) for seat in SEATS
                        if seat.kind == target.kind and seat is not target)
        if support - competing < .20:
            return None
    return fixture, views


def ordered_fixture_reference(instruction):
    first, separator, second = instruction.lower().partition(", then ")
    if not separator or not re.match(r"(?:put|place|insert|seat)\b", first):
        return None
    if (not re.search(r"\b(?:hole|bore)\b", first) or not re.search(r"\bnut\b", second)
            or not re.search(r"\bpocket\b", second)
            or re.search(r"\b(?:first|before|after|last|keep|avoid|without|remove|leave|washers?)\b", instruction.lower())
            or re.search(r"\b(?:bolts?|tray|then)\b", second)
            or re.search(r"\b(?:nuts?|pocket)\b", first)):
        return None
    if re.search(r"\b(?:smaller|shorter)(?: of the two)? bolts?\b", first):
        return "smaller"
    if re.search(r"\bbolt nearer the tray\b", first):
        return "nearer_tray"
    return None


def bolt_is_nearer_tray(fixture, views, bolt, nut, tray_center):
    # The unused bolt remains visible in the goal, so the source difference
    # masks would erase the very part needed to check the relative instruction.
    masks = [(camera, silhouettes(neutral_foreground(current))) for camera, current, _ in views]
    tray = fixture_transform(np.r_[tray_center, TABLE + .01], fixture)[:2]
    target_distance = np.linalg.norm(bolt.center[:2] - tray)
    distances = []
    for model in SEATS:
        if model.kind != "bolt" or model is M16_BORE_MODEL:
            continue
        other = fit_part("bolt", masks, fixture, geometry=model.geometry, exclude=(bolt.center, nut.center))
        if (other is not None and other.error < 4.3 and bolt_fit_view_count(other, model, masks) >= 2
                and np.linalg.norm(other.center[:2] - bolt.center[:2]) >= .068):
            distances.append(np.linalg.norm(other.center[:2] - tray))
    return bool(distances and min(distances) - target_distance >= .055)


def visually_seated_m16(obs, fixture, initial_views):
    center = fixture_transform(np.r_[M16_BORE_MODEL.center, TABLE + M16_BORE_MODEL.visible_height], fixture)
    rim = center + np.column_stack((ring(.8 * M16_BORE_MODEL.radius, 24), np.zeros(24)))
    votes = 0
    for name, (camera, before, goal) in zip(("wrist", "left", "right"), initial_views):
        if name == "wrist" and np.max(np.abs(np.asarray(obs["proprio"]["joint_pos"]) - HOME)) >= .015:
            continue
        mask = np.zeros(goal.shape[:2], dtype=np.uint8)
        cv2.fillConvexPoly(mask, np.rint(camera.project(rim)).astype(np.int32), 1)
        before, reference = before.astype(np.int16), goal.astype(np.int16)
        required = mask.astype(bool) & ~cyan(goal) & (goal.mean(axis=2) > 62.)
        required &= np.mean(np.abs(before - reference), axis=2) > 18.
        if np.count_nonzero(required) < 12:
            continue
        live = decode(obs["images"][name]).astype(np.int16)
        visible = ~cyan(live) & (live.mean(axis=2) > 63.) & (np.ptp(live, axis=2) < 47)
        close_to_goal = np.mean(np.abs(live - reference), axis=2) < 42.
        changed = np.mean(np.abs(live - before), axis=2) > 14.
        votes += np.mean((visible & close_to_goal & changed)[required]) >= .55
    return votes >= 2


def source_masks(views):
    return [(camera, silhouettes(changed_pixels(current, goal, 0))) for camera, current, goal in views]


def bolt_fit_view_count(source, model, masks, *, residual_limit=4.2):
    vertices = model.geometry.vertices @ source.rotation.T + source.center
    votes = 0
    for camera, shapes in masks:
        pixels = camera.project(vertices)
        support = (pixels @ DIRECTIONS.T).max(axis=0)
        center = (pixels.min(axis=0) + pixels.max(axis=0)) * .5
        votes += any(np.linalg.norm(shape.center - center) < 13.
                     and np.mean(np.abs(shape.support - support)) < residual_limit for shape in shapes)
    return votes


def separated_bolt_survey_angles(obs, fixture, items):
    (small, first), (medium, second) = items
    # The opposing camera yaws below are for a far first site and a near second site.
    if (first.center[1] + .075 > second.center[1]
            or first.mode != "flat_bolt" or second.mode != "flat_bolt" or second.error < 2.8
            or np.linalg.norm(first.center[:2] - second.center[:2]) < .090):
        return None
    _, views = observed_scene(obs)
    masks = source_masks(views)
    if not masks or bolt_fit_view_count(second, medium, masks) != 1:
        return None
    alternate_small = fit_part("bolt", masks, fixture, geometry=small.geometry, exclude=(first.center,))
    if alternate_small is None:
        return None
    small_shift = np.linalg.norm(alternate_small.center[:2] - second.center[:2])
    small_votes = bolt_fit_view_count(alternate_small, small, masks)
    if alternate_small.error < 3.4 and small_shift < .040 and small_votes >= 2:
        return (-60, -80, 60, 40)
    if alternate_small.error >= 4.25 or small_shift >= .055 or small_votes < 1:
        return None
    alternate_medium = fit_part("bolt", masks, fixture, geometry=medium.geometry, exclude=(second.center,))
    # A weak small-bolt fit needs independent support for the larger bolt at the other site.
    if (alternate_medium is not None and alternate_medium.error < 4.7
            and np.linalg.norm(alternate_medium.center[:2] - first.center[:2]) < .025
            and bolt_fit_view_count(alternate_medium, medium, masks, residual_limit=4.85) >= 2):
        return (-95, -110, 60, 80)
    return None


def clear_nut_setdowns(obs, centers):
    _, views = observed_scene(obs)
    box = np.array([(x, y, z) for x in (-.038, .038) for y in (-.038, .038)
                    for z in (TABLE, TABLE + .034)])
    fixed_views = [(camera, neutral_foreground(current)) for camera, current, _ in views[1:]]
    clear = []
    for xy in centers:
        coverage = []
        for camera, foreground in fixed_views:
            points = np.rint(camera.project(box + [*xy, 0.])).astype(np.int32)
            if np.any(points < 0) or np.any(points >= [640, 360]):
                continue
            window = np.zeros(foreground.shape, dtype=np.uint8)
            cv2.fillConvexPoly(window, cv2.convexHull(points), 1)
            coverage.append(np.mean(foreground[window.astype(bool)]))
        if coverage and max(coverage) <= .10:
            clear.append(xy)
    return clear


def alternate_bolt_setdowns(obs, staged, centers, *, protect_regrasp=False):
    _, views = observed_scene(obs)
    if len(views) != 3:
        return None
    masks = [(camera, neutral_foreground(current)) for camera, current, _ in views]
    xy, heading = staged
    # Allow for displacement as the M16 settles on the table.
    if protect_regrasp:
        # Account for the space beside the shaft taken by the open pads on the second grasp.
        axes = (np.arange(-.058, .059, .008), np.arange(-.079, .080, .008),
                np.arange(TABLE + .004, TABLE + .042, .008))
    else:
        axes = (np.arange(-.042, .043, .004), np.arange(-.022, .023, .004),
                np.arange(TABLE + .004, TABLE + .034, .004))
    samples = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)
    samples = samples.reshape(-1, 3)
    samples[:, :2] = samples[:, :2] @ z_rotation(np.radians(heading))[:2, :2].T

    def votes_at(center):
        world = samples + [*center, 0.]
        votes = np.zeros(len(samples), dtype=np.uint8)
        for camera, mask in masks:
            pixels = camera.project(world)
            height, width = mask.shape
            if np.any(pixels < [2, 2]) or np.any(pixels > [width - 3, height - 3]):
                return None
            votes += mask_at(mask, pixels)
        return votes

    original = votes_at(xy)
    # Look for foreground at the same table location in all three views.
    minimum_votes = 48 if protect_regrasp else 64
    if original is None or np.count_nonzero(original == 3) < minimum_votes:
        return None
    alternatives = []
    for center in centers:
        votes = votes_at(center)
        if votes is not None and np.count_nonzero(votes >= 2) <= 12:
            alternatives.append(center)
    return alternatives


def locate_staged_part(obs, model, expected, *, exclude=()):
    fixture, views = observed_scene(obs)
    if fixture is None:
        return None
    return fit_part(model.kind, source_masks(views), fixture, staged=expected,
                    geometry=model.geometry, exclude=exclude)


def surveyed_bolt_view(obs):
    camera = wrist_camera(np.asarray(obs["proprio"]["joint_pos"]))
    frame = decode(obs["images"]["wrist"])
    # Dark shadows near the bolt can join its silhouette in a relative mask.
    steel = neutral_foreground(frame) & (np.mean(frame, axis=2) > 118)
    return camera, silhouettes(steel)


def locate_surveyed_bolt(obs, fixture, model, expected):
    view = surveyed_bolt_view(obs)
    source = fit_part("bolt", [view], fixture, staged=(expected[:2], None),
                      survey_camera=view[0], geometry=model.geometry)
    return source if source is not None and np.linalg.norm(source.center[:2] - expected[:2]) <= .055 else None


def opposite_bolt_fit(obs, fixture, model, source):
    view = surveyed_bolt_view(obs)
    axis = source.rotation[:, 0]
    heading = np.rad2deg(np.arctan2(axis[1], axis[0]))
    forward, reverse = [
        fit_part("bolt", [view], fixture, staged=(source.center[:2], angle),
                 survey_camera=view[0], geometry=model.geometry)
        for angle in (heading, heading + 180.)
    ]
    if (forward is not None and reverse is not None and reverse.error < 3.6
            and reverse.error + .70 < forward.error
            and np.linalg.norm(reverse.center[:2] - source.center[:2]) < .040
            and axis @ reverse.rotation[:, 0] < -.85):
        return reverse
    return None


def locate_surveyed_nut(obs, fixture, model, expected, *, coarse=False):
    frame = decode(obs["images"]["wrist"])
    camera = wrist_camera(np.asarray(obs["proprio"]["joint_pos"]))
    gray = np.mean(frame, axis=2)
    masks = [neutral_foreground(frame) & (gray > 100)]
    radius = .14
    if coarse:
        blue, _, red = frame.astype(np.int16).transpose(2, 0, 1)
        # The gray nut stays distinct from the warmer table in the arm's shadow.
        masks.insert(0, (gray > 85) & (blue >= red - 3) & (np.ptp(frame, axis=2) < 17))
        radius = .055
    for steel in masks:
        shapes = silhouettes(steel)
        if not shapes:
            continue
        # A reliable centroid gives a tighter search area for the closer view.
        centers = camera.on_plane(np.array([shape.center for shape in shapes]), expected[2])
        near = [shape for shape, center in zip(shapes, centers)
                if np.linalg.norm(center[:2] - expected[:2]) <= radius]
        source = fit_part("nut", [(camera, near)], fixture, geometry=model.geometry)
        if source is not None and (not coarse or np.linalg.norm(source.center[:2] - expected[:2]) <= radius):
            return source
    return None


def coarse_nut_source(model, masks, fixture):
    # A two-camera position is enough to aim the wrist for a closer image.
    height = TABLE + model.geometry.heights["edge_nut"]
    estimates = []
    local_rotation = z_rotation(fixture[2])[:2, :2]
    footprint = np.column_stack((ring(model.radius, 12), np.zeros(12)))
    for i, (camera, shapes) in enumerate(masks):
        for shape in shapes:
            point = camera.on_plane(shape.center[None, :], height)[0]
            x, y = point[:2]
            if not (.40 < x < .96 and -.57 < y < .035):
                continue
            relative = (point[:2] - fixture[:2]) @ local_rotation
            if abs(relative[0]) < .13 and abs(relative[1]) < .12:
                continue
            radius = np.linalg.norm(np.ptp(camera.project(point + footprint), axis=0)) / 2
            if .45 * radius < shape.radius < 1.5 * radius:
                estimates.append((i, point))
    pairs = [(np.linalg.norm(p - q), (p + q) / 2)
             for i, p in estimates for j, q in estimates if j > i]
    if pairs:
        distance, center = min(pairs, key=lambda pair: pair[0])
        if distance < .026:
            return SourcePose(center, np.eye(3), "survey_only", 8.)
    return None


def coarse_bolt_source(model, masks, fixture, claimed):
    # A bolt can split into highlights in one camera but still have a
    # corroborated center. Use this estimate only to aim the wrist.
    height = TABLE + model.geometry.heights["flat_bolt"]
    local_rotation = z_rotation(fixture[2])[:2, :2]
    templates = [model.geometry.vertices @ z_rotation(angle).T
                 for angle in np.arange(8) * pi / 4]
    estimates = []
    for i, (camera, shapes) in enumerate(masks):
        for shape in shapes:
            point = camera.on_plane(shape.center[None, :], height)[0]
            x, y = point[:2]
            if not (.40 < x < .96 and -.57 < y < .035):
                continue
            if any(np.linalg.norm(point[:2] - other[:2]) < .07 for other in claimed):
                continue
            relative = (point[:2] - fixture[:2]) @ local_rotation
            if abs(relative[0]) < .13 and abs(relative[1]) < .12:
                continue
            radii = [np.linalg.norm(np.ptp(camera.project(template + point), axis=0)) / 2
                     for template in templates]
            if .37 * min(radii) < shape.radius < 1.4 * max(radii):
                estimates.append((i, point, shape.radius >= .66 * min(radii)))
    pairs = [(np.linalg.norm(p - q), (p + q) / 2)
             for i, p, full_p in estimates for j, q, full_q in estimates if j > i and (full_p or full_q)]
    if pairs:
        distance, center = min(pairs, key=lambda pair: pair[0])
        if distance < .036:
            return SourcePose(center, np.eye(3), "survey_only", 8.)
    return None


def paired_long_bolt_survey_point(obs, fixture, items):
    if len(items) != 2 or {(seat.kind, seat.size) for seat, _ in items} != {("bolt", 24), ("bolt", 30)}:
        return None
    (medium, other), (long, source) = sorted(items, key=lambda item: item[0].size)
    if other.mode != "flat_bolt" or other.error >= 3.8:
        return None
    _, views = observed_scene(obs)
    masks = source_masks(views)
    if bolt_fit_view_count(other, medium, masks) < 2:
        return None
    if source.mode == "survey_only":
        point = source.center
    else:
        if bolt_fit_view_count(source, long, masks) > 1:
            return None
        alternate = coarse_bolt_source(long, masks, fixture, (other.center,))
        if alternate is None or np.linalg.norm(alternate.center[:2] - source.center[:2]) < .055:
            return None
        point = alternate.center
    return point if point[1] < -.44 and point[1] + .105 < other.center[1] else None


def locate_matching_seats(obs):
    instruction = obs["instruction"].lower()
    kinds = re.findall(r"\b(bolt|nut|washer)s?\b", instruction)
    if not kinds:
        return None, []
    if not any(term in instruction for term in ("hole", "bore", "pocket", "hex")):
        return None, []
    fixture, views = observed_scene(obs)
    if fixture is None:
        return None, []
    named_sizes = {int(size) for size in re.findall(r"\bm(16|24|30|33|36)\b", instruction)}
    named_sizes.discard(33)
    supports = [(seat_evidence(model, fixture, views), model) for model in (*SEATS, *WASHER_SEATS)
                if model.kind in kinds and (not named_sizes or model.size in named_sizes)]
    supports.sort(key=lambda item: item[0], reverse=True)
    if not supports or supports[0][0] < .16:
        return fixture, []
    multiple = ((" and " in instruction or " then " in instruction) and len(kinds) > 1) or any(
        f"{kind}s" in instruction for kind in ("bolt", "nut", "washer")
    )
    count = 2 if multiple else 1
    unordered_pair = (count == 2 and set(kinds) == {"bolt"}
                      and not re.search(r"\b(?:first|then|before|after|last)\b", instruction))
    masks = source_masks(views)
    if count > 1 and len(set(kinds)) > 1:
        candidates = [next((item for item in supports if item[1].kind == kind), None)
                      for kind in dict.fromkeys(kinds)]
        supports = [item for item in candidates if item is not None]
    candidates = []
    for evidence, model in supports:
        if evidence < .16:
            continue
        source = fit_part(model.kind, masks, fixture, geometry=model.geometry)
        if (model.kind == "nut" and model.size == 36 and evidence >= .55
                and (source is None or source.error >= 4.75)):
            source = coarse_nut_source(model, masks, fixture) or source
        confirm_long_bolt = model.kind == "bolt" and model.size == 30 and evidence >= .55
        confirm_medium_bolt = unordered_pair and model.size == 24 and evidence >= .55
        if source is not None or confirm_long_bolt or confirm_medium_bolt:
            candidates.append((evidence, model, source, confirm_long_bolt, confirm_medium_bolt))
    if count > 1:
        candidates.sort(key=lambda item: item[2].error if item[2] is not None else float("inf"))
    actions = []
    for evidence, model, source, confirm_long_bolt, confirm_medium_bolt in candidates:
        if len(actions) == count:
            break
        claimed = [previous.center for _, previous in actions]
        if source is not None and any(np.linalg.norm(source.center[:2] - other[:2]) < .039 for other in claimed):
            source = fit_part(model.kind, masks, fixture, geometry=model.geometry, exclude=claimed)
        fit_limit = 4.75 if evidence >= .55 else 3.6
        if confirm_long_bolt and (source is None or source.error >= 3.2):
            rough = coarse_bolt_source(model, masks, fixture, claimed)
            if rough is not None and (source is None or source.error >= fit_limit
                                      or np.linalg.norm(source.center[:2] - rough.center[:2]) > .055):
                source = rough
        if (confirm_medium_bolt and len(actions) == 1 and actions[0][0].size == 16
                and (source is None or source.error >= fit_limit)):
            # Use the parked overlap only to aim a close view after the M16 placement.
            source = coarse_bolt_source(model, masks, fixture, claimed)
        if source is not None and (source.mode == "survey_only" or source.error < fit_limit):
            actions.append((model, source))
    # The goal ranks candidate seats by visual evidence. Preserve an explicit
    # part order in the instruction when it identifies distinct kinds.
    actions.sort(key=lambda item: kinds.index(item[0].kind))
    return fixture, actions
