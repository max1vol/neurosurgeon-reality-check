"""Recognize and confirm a loose nut requested in the tray."""
from dataclasses import dataclass, replace
import re

import cv2
import numpy as np
from scipy.optimize import least_squares

from .arm import TABLE, z_rotation
from .fixture_vision import PartGeometry, DIRECTIONS, Silhouette, SourcePose, fit_part, silhouettes
from .goal_vision import (M30_POCKET_MODEL, SEATS, WASHER_GEOMETRY, SeatModel, coarse_nut_source,
                          locate_surveyed_nut, observed_scene, source_masks)
from .vision import (IMAGE_RECT, Camera, cyan, decode, fixture_transform, neutral_foreground,
                     projected_support, wrist_camera)

NUT_MODELS = tuple(model for model in SEATS if model.kind == "nut")
M36_MODEL = next(model for model in NUT_MODELS if model.size == 36)
MASK_KERNEL = np.ones((3, 3), dtype=np.uint8)
FRAME_DIRECTIONS = [0, 4, 8, 12]
FRAME_SUPPORT = (IMAGE_RECT @ DIRECTIONS[FRAME_DIRECTIONS].T).max(axis=0)


@dataclass(frozen=True)
class TrayNutSearch:
    fixture: np.ndarray
    model: SeatModel
    center: np.ndarray
    flattened: bool = False
    require_fixed: bool = False
    close_view: bool = False
    confirm_size: bool = False
    clipped_views: tuple[tuple[Camera, Silhouette], ...] = ()
    two_wrist: bool = False
    first_viewpoint: np.ndarray | None = None


@dataclass(frozen=True)
class ClippedNutSource(SourcePose):
    views: tuple[tuple[Camera, Silhouette], ...]


def requested_tray_nut(instruction):
    text = instruction.lower()
    if re.findall(r"\b(?:bolt|washer|nut)s?\b", text) != ["nut"]:
        return None
    if not re.search(r"\bnut\b[^.,;]*\b(?:in(?:to|side)?|on(?:to)?)\s+(?:the\s+|a\s+)?tray\b", text):
        return None
    if re.search(r"\b(?:hole|bore|pocket|stand|standing|upright|stack|empty|not|leave)\b", text):
        return None
    named = re.search(r"\bm(24|30|36)\b", text)
    return int(named[1]) if named else 0


def projected_mask(camera, points, shape):
    mask = np.zeros(shape, dtype=np.uint8)
    pixels = np.rint(camera.project(points)).astype(np.int32)
    cv2.fillConvexPoly(mask, cv2.convexHull(pixels), 1)
    return mask.astype(bool)


def tray_goal_masks(fixture, views, tray, *, half_extent=.045):
    center = fixture_transform(np.r_[tray, TABLE], fixture)
    volume = center + np.array([(x, y, z) for x in (-half_extent, half_extent) for y in (-half_extent, half_extent)
                                for z in (.002, .050)])
    masks = []
    for camera, current, goal in views:
        visible = projected_mask(camera, volume, goal.shape[:2]) & cyan(current)
        delta = np.mean(np.abs(current.astype(np.int16) - goal), axis=2)
        material = ~cyan(goal) & (np.mean(goal, axis=2) > 45) & (np.ptp(goal, axis=2) < 28)
        observed = cv2.morphologyEx((visible & material & (delta > 17)).astype(np.uint8),
                                    cv2.MORPH_CLOSE, MASK_KERNEL)
        contours, _ = cv2.findContours(observed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        observed.fill(0)
        if contours:
            cv2.drawContours(observed, contours, -1, 1, thickness=cv2.FILLED)
        masks.append((camera, observed.astype(bool), visible))
    return masks


def tray_goal_size(fixture, views, tray):
    masks = tray_goal_masks(fixture, views, tray)
    candidates = [(model.size, model.geometry, model.geometry.heights["flat_nut"]) for model in NUT_MODELS]
    candidates.append((0, WASHER_GEOMETRY, .0025))
    fits = []
    for size, geometry, height in candidates:
        center = fixture_transform(np.r_[tray, TABLE + .004 + height], fixture)
        alternatives = []
        for yaw in (fixture[2], fixture[2] + np.pi / 6):
            vertices = geometry.vertices @ z_rotation(yaw).T + center
            votes = []
            for camera, observed, visible in masks:
                expected = projected_mask(camera, vertices, observed.shape) & visible
                votes.append(np.count_nonzero(expected & observed) / max(1, np.count_nonzero(expected | observed)))
            alternatives.append(np.mean(sorted(votes)[-2:]))
        fits.append((max(alternatives), size))
    (score, size), (second, _) = sorted(fits, reverse=True)[:2]
    return size if size and score >= .39 and score - second >= .028 else None


def nut_silhouette_errors(source, model, masks):
    vertices = model.geometry.vertices @ source.rotation.T + source.center
    errors = []
    for camera, shapes in masks:
        pixels = camera.project(vertices)
        support = (pixels @ DIRECTIONS.T).max(axis=0)
        center = (pixels.min(axis=0) + pixels.max(axis=0)) * .5
        nearby = [shape for shape in shapes if np.linalg.norm(shape.center - center) <= 13.]
        if nearby:
            errors.append(min(np.mean(np.abs(shape.support - support)) for shape in nearby))
    return sorted(errors)


def confirm_flat_nut_from_fixed_views(obs, fixture, model, center):
    _, views = observed_scene(obs)
    masks = source_masks(views[1:])
    source = fit_part("nut", masks, fixture, staged=(center, None), geometry=model.geometry)
    if source is None or source.error >= 3.8 or np.linalg.norm(source.center[:2] - center) >= .043:
        return None
    errors = nut_silhouette_errors(source, model, masks)
    return source if len(errors) >= 2 and errors[1] < 4.3 else None


def confirm_edge_nut_after_tip(obs, fixture, model, center):
    _, views = observed_scene(obs)
    fixed = source_masks(views[1:])
    if len(fixed) != 2:
        return None
    flat, edge = (
        fit_part("nut", fixed, fixture, staged=(center, None),
                 geometry=PartGeometry(model.geometry.vertices, {mode: model.geometry.heights[mode]}))
        for mode in ("flat_nut", "edge_nut")
    )
    if (flat is None or edge is None or edge.error > 2.5 or edge.error + .65 > flat.error
            or np.linalg.norm(edge.center[:2] - center) > .025):
        return None
    errors = nut_silhouette_errors(edge, model, fixed)
    return edge if len(errors) == 2 and errors[-1] < 2.3 else None


def confirm_staged_flat_nut(obs, fixture, model, center, prior_error):
    predicted = np.r_[center, TABLE + model.geometry.heights["flat_nut"]]
    source = locate_surveyed_nut(obs, fixture, model, predicted, coarse=True)
    if (source is None or source.mode != "flat_nut" or source.error >= 3.60
            or source.error + .35 >= prior_error or np.linalg.norm(source.center[:2] - center) >= .040):
        return None
    _, views = observed_scene(obs)
    errors = nut_silhouette_errors(source, model, source_masks(views[1:]))
    return source if errors and errors[0] < 4.3 else None


def identify_tray_nut(obs, requested_size, tray):
    fixture, views = observed_scene(obs)
    if fixture is None:
        return None
    size = tray_goal_size(fixture, views, tray)
    if size is None or (requested_size and requested_size != size):
        return None
    model = next(model for model in NUT_MODELS if model.size == size)
    masks = source_masks(views)
    source = fit_part("nut", masks, fixture, geometry=model.geometry)
    errors = nut_silhouette_errors(source, model, masks) if source is not None else []
    if source is not None and source.error <= 4.2 and len(errors) >= 2 and errors[1] < 4.0:
        if source.mode == "flat_nut":
            if size == 24 and plausible_m30_nut(source, fixture, masks, views):
                return fixture, model, replace(source, mode="survey_size"), True
            if size == 30:
                ambiguous = clipped_m36_rival(source, masks[1:])
                if ambiguous is not None:
                    return fixture, model, ambiguous, True
                if parked_m36_rival(source, fixture, masks, views):
                    return fixture, model, replace(source, mode="survey_size"), True
        return fixture, model, source, False
    rough = coarse_nut_source(model, masks, fixture)
    if rough is not None:
        return fixture, model, rough, False
    if (source is not None and source.error < 4.5
            and len(errors) >= 2 and errors[0] < 2.1 and errors[1] < 7.5):
        return fixture, model, replace(source, mode="survey_only"), True
    if model.size == 36 and source is not None and source.mode == "edge_nut" and source.error < 3.8:
        fixed = nut_silhouette_errors(source, model, masks[1:])
        if fixed and fixed[0] < 2.2:
            return fixture, model, replace(source, mode="survey_edge"), True
    if size == 30:
        clipped = clipped_nut_source(model, masks[1:], views[-1])
        if clipped is not None:
            return fixture, model, clipped, True
        aimed = one_fixed_m30(fixture, model, masks[1:])
        if aimed is not None:
            return fixture, model, aimed, True
    return None


def darker_nut_masks(views):
    masks = []
    for camera, frame, _ in views:
        blue, _, red = frame.astype(np.int16).transpose(2, 0, 1)
        steel = (np.mean(frame, axis=2) > 80) & (blue >= red - 7) & (np.ptp(frame, axis=2) < 26)
        masks.append((camera, silhouettes(steel)))
    return masks


def plausible_m30_nut(source, fixture, masks, views):
    # A bright face can mask the outer edges of an M30 nut in the goal delta.
    model = M30_POCKET_MODEL
    expected = source.center[:2]
    return (parked_nut_fit(model, fixture, expected, masks) is not None
            or parked_nut_fit(model, fixture, expected, darker_nut_masks(views)) is not None)


def parked_m36_rival(source, fixture, masks, views):
    x, y = expected = source.center[:2]
    if not (.50 < x < .799 and -.532 < y < -.310):
        return False
    if competing_m36_in_mask(fixture, expected, masks):
        return True
    if (competing_m36_in_mask(fixture, expected, darker_nut_masks(views))
            and not clear_m30_in_steel_masks(fixture, expected, views)):
        return True
    neutral, bright = [], []
    for camera, frame, _ in views:
        contrast = neutral_foreground(frame)
        gray = np.mean(frame, axis=2)
        neutral.append((camera, silhouettes(contrast & (gray > 88))))
        bright.append((camera, silhouettes(contrast & (gray > 102))))
    if competing_m36_in_mask(fixture, expected, neutral) or competing_m36_in_mask(fixture, expected, bright):
        return True
    return clipped_m36_at(source, clipped_nut_views(masks[1:]))


def clear_m30_in_steel_masks(fixture, expected, views):
    steel_masks = []
    for camera, frame, _ in views:
        blue, _, red = frame.astype(np.int16).transpose(2, 0, 1)
        tight_steel = (np.mean(frame, axis=2) > 87) & (blue >= red - 5) & (np.ptp(frame, axis=2) < 22)
        steel_masks.append((camera, silhouettes(tight_steel)))
    target = parked_nut_fit(M30_POCKET_MODEL, fixture, expected, steel_masks)
    if target is None or target.error >= 1.7 or np.linalg.norm(target.center[:2] - expected) >= .015:
        return False
    errors = nut_silhouette_errors(target, M30_POCKET_MODEL, steel_masks)
    if len(errors) != 3 or errors[-1] >= 2.15:
        return False
    rival = parked_nut_fit(M36_MODEL, fixture, expected, steel_masks)
    return rival is None or rival.error > target.error + .85


def competing_m36_in_mask(fixture, expected, masks):
    rival = parked_nut_fit(M36_MODEL, fixture, expected, masks)
    if rival is None:
        return False
    requested = parked_nut_fit(M30_POCKET_MODEL, fixture, expected, masks)
    return requested is None or rival.error <= requested.error + .85


def parked_nut_fit(model, fixture, expected, masks):
    height = TABLE + model.geometry.heights["flat_nut"]
    local = [(camera, nearby_nut_silhouettes(camera, shapes, height, expected, .062))
             for camera, shapes in masks]
    alternate = fit_part("nut", local, fixture, staged=(expected, None), geometry=model.geometry)
    if (alternate is None or alternate.error >= 2.85
            or np.linalg.norm(alternate.center[:2] - expected) >= .028):
        return None
    errors = nut_silhouette_errors(alternate, model, local)
    return alternate if len(errors) >= 2 and errors[1] < 3.25 else None


def nearby_nut_silhouettes(camera, shapes, height, expected, radius):
    if not shapes:
        return []
    centers = camera.on_plane(np.array([shape.center for shape in shapes]), height)
    return [shape for shape, center in zip(shapes, centers)
            if np.linalg.norm(center[:2] - expected) < radius]


def nut_wrist_candidates(obs, search, models):
    camera = wrist_camera(np.asarray(obs["proprio"]["joint_pos"]))
    frame = decode(obs["images"]["wrist"])
    gray = np.mean(frame, axis=2)
    blue, _, red = frame.astype(np.int16).transpose(2, 0, 1)
    chroma = np.ptp(frame, axis=2)
    neutral = neutral_foreground(frame)
    masks = (neutral & (gray > 85), (gray > 86) & (blue >= red - 5) & (chroma < 22),
             (gray > 78) & (blue >= red - 7) & (chroma < 28), neutral & (gray > 102))
    expected = search.center[:2]
    for mask in masks:
        shapes = silhouettes(mask)
        if not shapes:
            continue
        for model in models:
            height = TABLE + model.geometry.heights["flat_nut"]
            nearby = nearby_nut_silhouettes(camera, shapes, height, expected, .070)
            source = fit_part("nut", [(camera, nearby)], search.fixture, staged=(expected, None),
                              geometry=model.geometry)
            if source is not None and np.linalg.norm(source.center[:2] - expected) < .032:
                yield model, source


def confirm_tray_nut_size(obs, search, fixed):
    rival = M30_POCKET_MODEL if search.model.size == 24 else M36_MODEL
    accepted, larger = [], []
    for model, source in nut_wrist_candidates(obs, search, (search.model, rival)):
        if model.size == rival.size:
            if source.error < 3.45:
                larger.append(source)
        elif source.error < 3.60:
            errors = nut_silhouette_errors(source, model, fixed)
            if errors and errors[0] < 4.15:
                accepted.append(source)
    clear = [source for source in accepted if not any(
        alternate.error < source.error + .55
        and np.linalg.norm(alternate.center[:2] - source.center[:2]) < .026 for alternate in larger)]
    return min(clear, key=lambda source: source.error, default=None)


def clipped_nut_views(masks):
    # The border cut shifts each visible silhouette's centroid in a different direction.
    if len(masks) != 2 or any(len(shapes) != 1 for _, shapes in masks):
        return ()
    fixed = tuple((camera, shapes[0]) for camera, shapes in masks)
    if not any(np.any(shape.support[FRAME_DIRECTIONS] >= FRAME_SUPPORT - .5)
               for _, shape in fixed):
        return ()
    return fixed


def clipped_nut_errors(center, rotation, model, views):
    vertices = model.geometry.vertices @ rotation.T + center
    return np.array([projected_support(camera, vertices)[::2] - shape.support for camera, shape in views])


def fit_clipped_nut(model, views, anchor):
    height = TABLE + model.geometry.heights["flat_nut"]

    def residual(params):
        center = np.r_[params[:2], height]
        return clipped_nut_errors(center, z_rotation(params[2]), model, views).ravel()

    fitted = []
    for yaw in (.13, .42, .69, .94):
        fit = least_squares(residual, np.r_[anchor, yaw], jac="3-point", diff_step=.002,
                            bounds=(np.r_[anchor - .065, -.5], np.r_[anchor + .065, 1.6]),
                            max_nfev=35)
        error = np.mean(np.abs(fit.fun))
        fitted.append(SourcePose(np.r_[fit.x[:2], height], z_rotation(fit.x[2]), "survey_clipped", error))
    return min(fitted, key=lambda source: source.error)


def right_nut_survey_bounds(center):
    return .799 < center[0] < .896 and -.375 < center[1] < -.228


def bottom_border_silhouette(view):
    camera, frame, goal = view
    diff = frame.astype(np.int16) - goal.astype(np.int16)
    positive = (np.mean(diff[-12:], axis=2) > 18) & (np.max(np.abs(diff[-12:]), axis=2) > 26)
    positive &= ~cyan(frame[-12:]) & ~cyan(goal[-12:])
    mask = cv2.morphologyEx(positive.astype(np.uint8), cv2.MORPH_CLOSE, MASK_KERNEL)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    shapes = []
    for contour in contours:
        _, y, width, height = cv2.boundingRect(contour)
        if y + height != len(positive) or not 12 <= width <= 48 or not 3 <= height <= 10:
            continue
        if cv2.contourArea(contour) < 14:
            continue
        points = cv2.convexHull(contour)[:, 0] + [0, len(frame) - len(positive)]
        lo, hi = points.min(axis=0), points.max(axis=0)
        shapes.append(Silhouette((lo + hi) / 2, (points @ DIRECTIONS.T).max(axis=0),
                                 np.linalg.norm(hi - lo) / 2))
    return camera, shapes


def clipped_m36_at(source, views):
    if not views:
        return False
    # Compare the visible silhouette at the frame boundary.
    rival = fit_clipped_nut(M36_MODEL, views, source.center[:2])
    return rival.error < 2.70 and np.linalg.norm(rival.center[:2] - source.center[:2]) < .020


def clipped_m36_rival(source, masks):
    if not right_nut_survey_bounds(source.center):
        return None
    views = clipped_nut_views(masks)
    if not clipped_m36_at(source, views):
        return None
    return ClippedNutSource(source.center, source.rotation, "survey_clipped", source.error, views)


def clipped_nut_source(model, masks, right_view):
    if len(masks[0][1]) == 1 and not masks[1][1]:
        masks = [masks[0], bottom_border_silhouette(right_view)]
    views = clipped_nut_views(masks)
    if not views:
        return None
    height = TABLE + model.geometry.heights["flat_nut"]
    points = [camera.on_plane(shape.center[None, :], height)[0, :2] for camera, shape in views]
    anchor = np.mean(points, axis=0)
    if not right_nut_survey_bounds(anchor) or np.linalg.norm(points[0] - points[1]) >= .090:
        return None
    source = fit_clipped_nut(model, views, anchor)
    if not right_nut_survey_bounds(source.center) or source.error >= 3.65:
        return None
    # Clipped silhouettes only aim the open wrist. The actual wrist must resolve size.
    rivals = [fit_clipped_nut(rival, views, anchor) for rival in NUT_MODELS if rival.size != model.size]
    if source.error > min(rival.error for rival in rivals) + .90:
        return None
    return ClippedNutSource(source.center, source.rotation, source.mode, source.error, views)


def one_fixed_m30(fixture, model, masks):
    # The left silhouette can aim a survey when the right projection is mostly below the image.
    if [len(shapes) for _, shapes in masks] != [1, 0]:
        return None
    source = fit_part("nut", masks[:1], fixture, geometry=model.geometry)
    if (source is None or source.mode != "flat_nut" or source.error >= 4.25
            or not right_nut_survey_bounds(source.center)):
        return None
    vertices = model.geometry.vertices @ source.rotation.T + source.center
    rows = masks[1][0].project(vertices)[:, 1]
    if rows.min() < IMAGE_RECT[:, 1].max() - 8 or rows.max() < IMAGE_RECT[:, 1].max() + 21:
        return None
    return replace(source, mode="survey_two_wrist")


def confirm_two_wrist_nut(obs, search):
    observations = list(nut_wrist_candidates(obs, search, NUT_MODELS))
    accepted = []
    for model, source in observations:
        if (model.size != search.model.size or source.error >= 3.30
                or np.linalg.norm(source.center[:2] - search.center[:2]) >= .024):
            continue
        if any(rival.size != model.size and alternate.error < source.error + .48
               and np.linalg.norm(alternate.center[:2] - source.center[:2]) < .025
               for rival, alternate in observations):
            continue
        accepted.append(source)
    return min(accepted, key=lambda source: source.error, default=None)


def confirm_clipped_nut(obs, search):
    observations = list(nut_wrist_candidates(obs, search, NUT_MODELS))
    accepted = []
    for model, source in observations:
        if (model.size != search.model.size or source.error >= 3.60
                or not right_nut_survey_bounds(source.center)
                or np.linalg.norm(source.center[:2] - search.center[:2]) > .026):
            continue
        residuals = clipped_nut_errors(source.center, source.rotation, model, search.clipped_views)
        errors = np.mean(np.abs(residuals), axis=1)
        if max(errors) > 6.10 or min(errors) > 3.90:
            continue
        if any(rival.size != model.size and alternate.error < source.error + .50
               and np.linalg.norm(alternate.center[:2] - source.center[:2]) < .026
               for rival, alternate in observations):
            continue
        accepted.append(source)
    return min(accepted, key=lambda source: source.error, default=None)


def fit_m36_wrist_nut(obs, search, fixed):
    camera = wrist_camera(np.asarray(obs["proprio"]["joint_pos"]))
    frame = decode(obs["images"]["wrist"])
    gray = np.mean(frame, axis=2)
    blue, _, red = frame.astype(np.int16).transpose(2, 0, 1)
    chroma = np.ptp(frame, axis=2)
    masks = (
        neutral_foreground(frame) & (gray > 100),
        (gray > 85) & (blue >= red - 3) & (chroma < 17),
        (gray > 81) & (blue >= red - 5) & (chroma < 22),
    )
    expected = search.center
    mode = "flat_nut" if search.flattened else "edge_nut"
    staged = (expected[:2], None) if search.flattened else None
    radius = .032 if search.flattened else .044
    candidates = []
    for mask in masks:
        shapes = silhouettes(mask)
        if not shapes:
            continue
        centers = camera.on_plane(np.array([shape.center for shape in shapes]), expected[2])
        nearby = [shape for shape, center in zip(shapes, centers)
                  if np.linalg.norm(center[:2] - expected[:2]) < .057]
        if not nearby:
            continue
        wrist = [(camera, nearby)]
        for views in (wrist, wrist + fixed):
            source = fit_part("nut", views, search.fixture, staged=staged, geometry=search.model.geometry)
            if (source is None or source.mode != mode or source.error >= 4.25
                    or np.linalg.norm(source.center[:2] - expected[:2]) >= radius):
                continue
            wrist_errors = nut_silhouette_errors(source, search.model, wrist)
            fixed_errors = nut_silhouette_errors(source, search.model, fixed)
            if wrist_errors and wrist_errors[0] < 3.45 and fixed_errors and fixed_errors[0] < 4.5:
                candidates.append(source)
    return min(candidates, key=lambda source: source.error, default=None)


def confirm_tray_nut(obs, search):
    if search.two_wrist:
        return confirm_two_wrist_nut(obs, search)
    if search.clipped_views:
        return confirm_clipped_nut(obs, search)
    fixture, views = observed_scene(obs)
    if fixture is None:
        return None
    if search.confirm_size:
        return confirm_tray_nut_size(obs, search, source_masks(views[1:]))
    if search.close_view:
        return fit_m36_wrist_nut(obs, search, source_masks(views[1:]))
    if search.flattened:
        source = fit_part("nut", source_masks(views), search.fixture, staged=(search.center, None),
                          geometry=search.model.geometry)
        if (source is not None and source.error < 4.2
                and np.linalg.norm(source.center[:2] - search.center) < .050):
            return source
    else:
        fixed = source_masks(views[1:])
        source = locate_surveyed_nut(obs, search.fixture, search.model, search.center, coarse=True)
        if (source is not None and source.error < 3.75
                and np.linalg.norm(source.center[:2] - search.center[:2]) < .035):
            if not search.require_fixed:
                return source
            errors = nut_silhouette_errors(source, search.model, fixed)
            if errors and errors[0] < 4.5:
                return source
        if search.model.size == 36:
            return fit_m36_wrist_nut(obs, search, fixed)
    return None
