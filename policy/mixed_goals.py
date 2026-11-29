"""Identify a flat tray washer followed by a bolt in its matching bore."""
from dataclasses import dataclass
import re

import cv2
import numpy as np
from scipy import ndimage

from .arm import TABLE
from .fixture_vision import SourcePose, fit_part, ring, silhouettes
from .goal_vision import (SEATS, SeatModel, WASHER_GEOMETRY, bolt_fit_view_count, locate_matching_seats,
                          locate_surveyed_bolt, observed_scene, source_masks)
from .tray_vision import locate_table_washer
from .vision import Part, cyan, decode, fixture_transform, mask_at, neutral_foreground, wrist_camera

TRAY_VOLUME = np.stack(np.meshgrid(np.arange(-.121, -.025, .004), np.arange(-.111, .112, .004),
                                   np.arange(TABLE + .006, TABLE + .055, .004), indexing="ij"), axis=-1)
ADJACENT = np.ones((3, 3, 3), dtype=bool)


@dataclass(frozen=True)
class MixedWasherBore:
    fixture: np.ndarray
    washer: Part
    bolt: SourcePose
    seat: SeatModel
    bore_clause: str
    close_view: bool = False
    initial_view: bool = False
    washer_empty: bool = False
    initial_heading: SourcePose | None = None


def washer_bore_clause(instruction):
    clauses = [clause.strip() for clause in re.split(r"[,;.]|\b(?:and|then)\b", instruction.lower())
               if clause.strip()]
    if len(clauses) != 2:
        return None
    tray, bore = clauses
    washer = re.search(r"\bwasher\b[^.,]*\b(?:in(?:to|side)?|on(?:to)?)\s+(?:the\s+|a\s+)?tray\b", tray)
    if not washer or not re.search(r"\b(?:hole|bore)\b", bore):
        return None
    if re.findall(r"\b(?:washer|bolt|nut)s?\b", tray) != ["washer"]:
        return None
    if re.findall(r"\b(?:washer|bolt|nut)s?\b", bore) != ["bolt"]:
        return None
    if re.search(r"\b(?:stand|standing|upright|stack|head|leave|empty|not|keep|through)\b", tray + " " + bore):
        return None
    return bore


def tray_has_washer(fixture, views):
    return match_tray_washer(fixture, views) or match_tray_washer(fixture, views, bridge_gaps=True)


def match_tray_washer(fixture, views, *, bridge_gaps=False):
    grid = fixture_transform(TRAY_VOLUME, fixture)
    center = fixture_transform(np.array([-.0735, 0., TABLE + .0065]), fixture)
    disc = WASHER_GEOMETRY.vertices + center
    bore = center + np.column_stack((ring(.013, 20), np.zeros(20)))
    visible_rims, open_bore = 0, False
    votes = np.zeros(grid.shape[:-1], dtype=np.uint8)
    kernel = np.ones((3, 3), dtype=np.uint8)
    for camera, current, goal in views:
        difference = np.mean(np.abs(current.astype(np.int16) - goal), axis=2)
        metal = (~cyan(goal)) & (np.mean(goal, axis=2) > 47) & (np.ptp(goal, axis=2) < 26)
        target = (metal & (difference > 19) & cyan(current)).astype(np.uint8)
        if bridge_gaps:
            # Connect small gaps in a patchy ring before removing isolated pixels.
            target = cv2.morphologyEx(target, cv2.MORPH_CLOSE, kernel)
        target = cv2.morphologyEx(target, cv2.MORPH_OPEN, kernel)
        votes += mask_at(target, camera.project(grid))
        body, hole = (np.zeros(target.shape, dtype=np.uint8) for _ in range(2))
        for points, mask in ((disc, body), (bore, hole)):
            pixels = np.rint(camera.project(points)).astype(np.int32)
            cv2.fillConvexPoly(mask, cv2.convexHull(pixels), 1)
        rim = body.astype(bool) & ~hole.astype(bool)
        if np.any(rim) and np.mean(target[rim]) >= .50:
            visible_rims += 1
            if np.any(hole) and np.mean(cyan(goal)[hole.astype(bool)]) >= .80:
                open_bore = True
    if visible_rims < 2 or not open_bore:
        return False
    labels, count = ndimage.label(votes >= 2, structure=ADJACENT)
    if not count:
        return False
    sizes = np.bincount(labels.ravel())
    largest = np.argmax(sizes[1:]) + 1
    if sizes[largest] < 128:
        return False
    if bridge_gaps:
        # A tall nut can also leave a cyan opening. The additional ring evidence
        # must have the compact, low two-view volume of a flat washer.
        height = TRAY_VOLUME[..., 2][labels == largest]
        return sizes[largest] <= 1000 and np.median(height) <= TABLE + .0185
    return True


def corroborated_bolt(source, seat, views, *, minimum=2):
    return bolt_fit_view_count(source, seat, source_masks(views)) >= minimum


def identify_mixed_washer_bore(obs):
    clause = washer_bore_clause(obs["instruction"])
    if clause is None:
        return False, None
    fixture, views = observed_scene(obs)
    if fixture is None or not tray_has_washer(fixture, views):
        return False, None
    _, seats = locate_matching_seats(dict(obs, instruction=clause))
    if len(seats) != 1 or seats[0][0].kind != "bolt":
        return False, None
    seat, bolt = seats[0]
    if seat.size != 16 and not re.search(rf"\bm{seat.size}\b", clause):
        return False, None
    center = locate_table_washer(obs)
    if center is None:
        return True, None
    if (np.linalg.norm(center - bolt.center[:2]) < .075 or not corroborated_bolt(bolt, seat, views)):
        # A cropped washer can resemble a small bolt. Claim the washer before fitting again.
        bolt = fit_part("bolt", source_masks(views), fixture, geometry=seat.geometry,
                        exclude=(np.r_[center, TABLE + .0025],))
    if bolt is None or bolt.error >= 4.5 or np.linalg.norm(center - bolt.center[:2]) < .075:
        return True, None
    initial_view = not corroborated_bolt(bolt, seat, views)
    washer = Part(np.r_[center, TABLE + .003], np.array([0., 1., 0.]), .060, .060,
                  TABLE, TABLE + .006, 0.)
    return True, MixedWasherBore(fixture, washer, bolt, seat, clause, initial_view=initial_view)


def confirm_mixed_bore(obs, plan):
    _, seats = locate_matching_seats(dict(obs, instruction=plan.bore_clause))
    fixture, views = observed_scene(obs)
    if fixture is None:
        return None

    def consistent(source):
        return (source is not None and np.linalg.norm(source.center - plan.bolt.center) < .042
                and (plan.initial_heading is None or source.rotation[:, 0] @ plan.bolt.rotation[:, 0] >= .88)
                and corroborated_bolt(source, plan.seat, views))

    if len(seats) == 1:
        seat, source = seats[0]
        if seat.kind == "bolt" and seat.size == plan.seat.size and consistent(source):
            return source
    source = fit_part("bolt", source_masks(views), fixture, geometry=plan.seat.geometry,
                      exclude=(plan.washer.center,))
    return source if consistent(source) else None


def fit_mixed_bolt_survey(obs, plan):
    frame = decode(obs["images"]["wrist"])
    gray = np.mean(frame, axis=2)
    blue, _, red = frame.astype(np.int16).transpose(2, 0, 1)
    # The neutral steel can remain visible when arm shadows suppress local contrast.
    steel = (gray > 90) & (blue >= red - 4) & (np.ptp(frame, axis=2) < 19)
    masks = (neutral_foreground(frame) & (gray > 118), steel)
    camera = wrist_camera(np.asarray(obs["proprio"]["joint_pos"]))
    fixture, views = observed_scene(obs)
    if fixture is None:
        return None
    good = []
    for mask in masks:
        shapes = silhouettes(mask)
        if not shapes:
            continue
        points = camera.on_plane(np.array([shape.center for shape in shapes]), plan.bolt.center[2])
        nearby = [shape for shape, point in zip(shapes, points)
                  if np.linalg.norm(point[:2] - plan.bolt.center[:2]) < .072]
        source = fit_part("bolt", [(camera, nearby)], fixture, staged=(plan.bolt.center[:2], None),
                          survey_camera=camera, geometry=plan.seat.geometry)
        if source is None:
            continue
        heading = source.rotation[:, 0] @ plan.bolt.rotation[:, 0]
        # Require a fixed view in addition to the close wrist silhouette.
        fixed = corroborated_bolt(source, plan.seat, views[1:], minimum=1)
        distance = np.linalg.norm(source.center[:2] - plan.bolt.center[:2])
        if (source.error < 3.55 and distance < .028 and heading >= .88 and fixed
                and np.linalg.norm(source.center[:2] - plan.washer.center[:2]) >= .075):
            good.append(source)
    return min(good, key=lambda source: source.error, default=None)


def fit_reversed_mixed_bolt(obs, plan):
    if plan.seat.size != 30:
        return None
    source = locate_surveyed_bolt(obs, plan.fixture, plan.seat, plan.bolt.center)
    if (source is None or source.error >= 3.25
            or np.linalg.norm(source.center[:2] - plan.bolt.center[:2]) >= .032
            or np.linalg.norm(source.center[:2] - plan.washer.center[:2]) < .090
            or source.rotation[:, 0] @ plan.bolt.rotation[:, 0] >= -.88):
        return None
    for model in SEATS:
        if model.kind != "bolt" or model.size >= plan.seat.size:
            continue
        alternative = locate_surveyed_bolt(obs, plan.fixture, model, source.center)
        if (alternative is not None and alternative.error < source.error + .60
                and np.linalg.norm(alternative.center[:2] - source.center[:2]) < .040):
            return None
    return source
