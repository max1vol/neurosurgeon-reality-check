"""Calibrated source proposals and visual feedback for the skill planner."""
from dataclasses import dataclass, replace

import cv2
import numpy as np
from PIL import Image

from .arm import TABLE
from .fasteners import TRAY
from .fixture_vision import PartGeometry, SourcePose, fit_part, prism, ring, silhouettes
from .goal_vision import (SEATS, WASHER_SEATS, SeatModel, coarse_nut_source, seat_evidence,
                          source_masks)
from .skill_planner import Placement
from .vision import cyan, fixture_transform, neutral_foreground
from .washer_stack import DOWN_SIDE, standing_model


DESTINATIONS = {"tray": None, **{
    f"{'bore' if model.kind == 'bolt' else 'hex'}_m{model.size}": model for model in SEATS
}}
WASHER_33 = replace(WASHER_SEATS[0], size=33)
WASHER_20 = replace(WASHER_33, size=20, radius=.0185, length=.003,
                    geometry=PartGeometry(prism(ring(.0185, 20), -.0015, .0015), {"flat_washer": .0015}))
MODELS = (*SEATS, WASHER_33, WASHER_20)
STANDING = {model.size: standing_model(model) for model in SEATS if model.kind == "bolt"}
COLORS = ((30, 220, 255), (210, 110, 255), (220, 255, 70), (100, 150, 255), (255, 215, 115))


@dataclass(frozen=True)
class Candidate:
    model: SeatModel
    source: SourcePose
    source_changes_in_goal: bool

    def description(self, tray):
        return {
            "kind": self.model.kind, "size": f"M{self.model.size}",
            "pose": self.source.mode,
            "tray_distance_cm": round(100. * np.linalg.norm(self.source.center[:2] - tray[:2]), 1),
            "robot_distance_cm": round(100. * np.linalg.norm(self.source.center[:2]), 1),
            "absent_at_source_in_goal": self.source_changes_in_goal,
        }


def fit_source(model, fixture, masks, *, expected=None, exclude=()):
    if expected is not None:
        masks = [(camera, [shape for shape in shapes
                           if np.linalg.norm(shape.center - camera.project(expected)) < 35.])
                 for camera, shapes in masks]
    fit = fit_part(model.kind, masks, fixture, geometry=model.geometry, exclude=exclude)
    if model.kind != "bolt":
        return fit
    upright = fit_part("bolt", masks, fixture, geometry=STANDING[model.size].geometry, exclude=exclude)
    if upright is not None and (fit is None or upright.error + .38 < fit.error):
        return replace(upright, mode="standing_bolt", rotation=upright.rotation @ DOWN_SIDE)
    return fit


def propose(fixture, masks, *, exclude=(), changes=False):
    candidates = []
    for model in MODELS:
        source = fit_source(model, fixture, masks, exclude=exclude)
        if source is not None and source.error < (4.75 if changes else 3.0):
            candidates.append(Candidate(model, source, changes))
    return sorted(candidates, key=lambda item: item.source.error)


def scene_objects(fixture, views):
    changed = source_masks(views)
    live = current_masks(views)
    primary = propose(fixture, changed, changes=True)
    current = propose(fixture, live)

    def near(left, right):
        return np.linalg.norm(left.source.center[:2] - right.source.center[:2]) < .057

    def changed_at(candidate):
        return any(near(candidate, item) for item in primary)

    nut_support = {model.size: seat_evidence(model, fixture, views) for model in SEATS if model.kind == "nut"}

    def rank(item):
        support = nut_support.get(item.model.size, 0.) if item.model.kind == "nut" else 0.
        return item.source.error - min(.9, 1.1 * support) + (.85 if not item.source_changes_in_goal else 0.)

    options = primary + [replace(item, source_changes_in_goal=changed_at(item)) for item in current]
    selected = []
    for candidate in sorted(options, key=rank):
        if any(near(candidate, item) for item in selected):
            continue
        selected.append(candidate)
        if len(selected) == 5:
            break
    for index, item in enumerate(selected):
        if item.model.kind != "nut" or nut_support[item.model.size] < .45:
            continue
        coarse = coarse_nut_source(item.model, changed, fixture)
        if coarse is None or item.source.error < 2.9:
            continue
        distance = np.linalg.norm(coarse.center[:2] - item.source.center[:2])
        if .028 < distance < .07 and not any(i != index and near(replace(item, source=coarse), other)
                                             for i, other in enumerate(selected)):
            selected[index] = replace(item, source=coarse)
    occupied_seats = [model for model in SEATS if seat_evidence(model, fixture, views) >= .60]
    for model in occupied_seats:
        if model.kind != "nut" or any(item.model is model and item.source_changes_in_goal for item in selected):
            continue
        uncertain = [(index, item) for index, item in enumerate(selected) if item.source_changes_in_goal
                     and item.source.error >= 2.3 and not any(item.model is seat for seat in occupied_seats)]
        if not uncertain:
            continue
        index, item = max(uncertain, key=lambda pair: pair[1].source.error)
        expected = item.source.center.copy()
        expected[2] = TABLE + model.geometry.heights["flat_nut"]
        fits = [fit_source(model, fixture, masks, expected=expected) for masks in (changed, live)]
        fits = [pose for pose in fits if pose is not None and np.linalg.norm(pose.center[:2] - expected[:2]) < .045]
        source = (min(fits, key=lambda pose: pose.error) if fits
                  else SourcePose(expected, np.eye(3), "survey_only", item.source.error))
        selected[index] = Candidate(model, source, True)
    selected.sort(key=lambda item: tuple(np.round(item.source.center[:2], 2)))
    return {f"p{index}": item for index, item in enumerate(selected, 1)}


def current_masks(views):
    return [(camera, silhouettes(neutral_foreground(current))) for camera, current, _ in views]


def refresh_source(candidate, fixture, views):
    expected = candidate.source.center
    fits = [fit_source(candidate.model, fixture, masks, expected=expected)
            for masks in (source_masks(views), current_masks(views))]
    fits = [source for source in fits if source is not None and np.linalg.norm(source.center[:2] - expected[:2]) < .05]
    return replace(candidate, source=min(fits, key=lambda source: source.error)) if fits else None


def describe_scene(fixture, views, objects):
    tray = fixture_transform(np.r_[TRAY, TABLE], fixture)
    descriptions = [dict(id=name, **candidate.description(tray)) for name, candidate in objects.items()]
    seats = {name: {"kind": "tray"} if model is None else {
        "kind": "round bore" if model.kind == "bolt" else "hex pocket",
        "size": f"M{model.size}",
        "goal_image_change": round(seat_evidence(model, fixture, views), 2),
    } for name, model in DESTINATIONS.items()}
    return descriptions, seats


def tray_goal_evidence(fixture, views, occupied_seats):
    points = destination_region(Placement("", "tray"), fixture, views, {})
    seats = [destination_region(Placement("", seat), fixture, views, {}) for seat in occupied_seats]
    counts = []
    for camera, current, goal in views:
        region = project_region(camera, points, goal.shape[:2])
        for other in seats:
            region &= ~project_region(camera, other, goal.shape[:2])
        difference = np.mean(np.abs(current.astype(np.int16) - goal.astype(np.int16)), axis=2)
        target = region & (difference > 24.) & ~cyan(goal) & (goal.mean(axis=2) > 55.)
        counts.append(int(np.count_nonzero(target)))
    return sorted(counts)[1]


def image_sheet(views, objects):
    rows = [[], []]
    for name, (camera, current, goal) in zip(("wrist", "left", "right"), views):
        inputs = cv2.resize(current, (400, 225), interpolation=cv2.INTER_AREA)
        for index, (part, candidate) in enumerate(objects.items()):
            u, v = np.rint(.625 * camera.project(candidate.source.center)).astype(int)
            if 7 <= u < 393 and 7 <= v < 218:
                color = COLORS[index % len(COLORS)]
                cv2.circle(inputs, (u, v), 6, color, 2)
                cv2.putText(inputs, part, (u + 8, v - 5), cv2.FONT_HERSHEY_SIMPLEX, .62, (0, 0, 0), 4)
                cv2.putText(inputs, part, (u + 8, v - 5), cv2.FONT_HERSHEY_SIMPLEX, .62, color, 2)
        outputs = cv2.resize(goal, (400, 225), interpolation=cv2.INTER_AREA)
        for row, image, label in zip(rows, (inputs, outputs), (f"Live {name}", f"Goal {name}")):
            image = cv2.copyMakeBorder(image, 21, 0, 0, 0, cv2.BORDER_CONSTANT)
            cv2.putText(image, label, (6, 15), cv2.FONT_HERSHEY_SIMPLEX, .48, (255, 255, 255), 1)
            row.append(image)
    bgr = np.vstack([np.hstack(row) for row in rows])
    return Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))


def destination_region(step, fixture, views, objects):
    if step.seat == "tray":
        xy = TRAY
        half = (.047, .105)
        height = (.005, .085 if step.pose else .046)
    elif step.seat:
        seat = DESTINATIONS[step.seat]
        xy = seat.center
        half = (seat.radius + .009,) * 2
        height = (.102, .145)
    else:
        base = objects[step.on]
        return base.source.center + np.array([(x, y, z) for x in (-.03, .03) for y in (-.03, .03)
                                               for z in (-.039, .034)])
    points = [(xy[0] + x, xy[1] + y, TABLE + z) for x in (-half[0], half[0]) for y in (-half[1], half[1])
              for z in height]
    return fixture_transform(np.asarray(points), fixture)


def project_region(camera, points, shape):
    region = np.zeros(shape, dtype=np.uint8)
    hull = cv2.convexHull(np.rint(camera.project(points)).astype(np.int32))
    cv2.fillConvexPoly(region, hull, 1)
    return region.astype(bool)


def placement_observed(step, fixture, before, after, objects):
    points = destination_region(step, fixture, before, objects)
    scores = []
    for (camera, original, goal), (_, current, _) in zip(before, after):
        region = project_region(camera, points, goal.shape[:2])
        target = goal.astype(np.int16)
        initial = np.mean(np.abs(original.astype(np.int16) - target), axis=2)
        final = np.mean(np.abs(current.astype(np.int16) - target), axis=2)
        evidence = region & (initial > 20.) & ~cyan(goal) & (target.mean(axis=2) > 42.)
        if np.count_nonzero(evidence) >= 20:
            scores.append(float(np.mean((initial - final)[evidence]) / np.mean(initial[evidence])))
    return sorted(scores, reverse=True)
