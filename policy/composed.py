"""Compose camera-grounded fastener skills from an offline vision-language plan."""
from dataclasses import asdict, replace
from time import monotonic

import numpy as np

from . import fasteners as arm
from . import head_down_tray, tray_pair, washer_stack
from .goal_vision import locate_surveyed_nut, observed_scene
from .skill_planner import (Placement, fits_seat, fits_stack, load_planner, parse_placements,
                            planner_request)
from .skill_scene import (DESTINATIONS, describe_scene, image_sheet, placement_observed,
                          refresh_source, scene_objects, tray_goal_evidence)
from .vision import Part


def possible_placements(fixture, views, objects, seats, tray_evidence):
    targets = [name for name, evidence in seats.items() if evidence.get("goal_image_change", 0.) >= .22]
    if tray_evidence >= 32:
        targets.insert(0, "tray")
    candidates = {name: item for name, item in objects.items() if item.source_changes_in_goal} or objects
    moves = []
    for name, item in candidates.items():
        model = item.model
        for target in targets:
            if not fits_seat(model, DESTINATIONS[target]):
                continue
            if target == "tray" and model.kind == "bolt" and model.size in (16, 24):
                standing = head_down_tray.standing_goal_matches(fixture, views, model)
                moves.append(Placement(name, target, pose="standing" if standing else ""))
            else:
                moves.append(Placement(name, target))
            if target.startswith("bore") and model.kind == "bolt":
                moves.extend(Placement(name, target, on=other) for other, base in candidates.items()
                             if base.model.kind == "washer" and fits_stack(model, base.model)
                             and fits_seat(base.model, DESTINATIONS[target]))
        if model.kind == "washer":
            moves.extend(Placement(name, on=other) for other, base in objects.items()
                         if base.model.kind == "bolt" and base.source.mode == "standing_bolt"
                         and fits_stack(base.model, model))
    return {f"a{index}": move for index, move in enumerate(moves, 1)}


class ComposedFastenerPolicy(arm.FastenerPolicy):
    route_fixture_pairs = False

    def load(self):
        super().load()
        self.complete_plan = load_planner()

    def start(self, obs):
        self.reset_motion(obs["episode_id"])
        self.pending = []
        self.objects = {}
        self.active = None
        self.focused = None
        self.attempt = 0
        self.feedback = []
        self.plan_calls = 0
        self.replanned_after_motion = False
        self.trace = {"plans": [], "events": []}
        if obs["step"] == 0:
            self.request_plan(obs)

    def request_plan(self, obs):
        fixture, views = observed_scene(obs)
        if fixture is None:
            self.trace["events"].append({"status": "fixture_not_localized"})
            return
        started = monotonic()
        self.objects = scene_objects(fixture, views)
        if not self.objects:
            self.trace["events"].append({"status": "no_sources_localized"})
            return
        descriptions, seats = describe_scene(fixture, views, self.objects)
        occupied = [name for name, evidence in seats.items() if evidence.get("goal_image_change", 0.) >= .22]
        tray_evidence = tray_goal_evidence(fixture, views, occupied)
        options = possible_placements(fixture, views, self.objects, seats, tray_evidence)
        if not options:
            self.trace["events"].append({"status": "no_feasible_placement", "objects": descriptions})
            return
        required = sorted({step.seat for step in options.values()
                           if (step.seat == "tray" and tray_evidence >= 45
                               or step.seat in seats and seats[step.seat].get("goal_image_change", 0.) >= .45)})
        self.plan_calls += 1
        request = planner_request(obs["instruction"], descriptions, options, required, self.feedback)
        raw = self.complete_plan(request, image_sheet(views, self.objects))
        record = {"objects": descriptions, "seats": seats, "response": raw,
                  "actions": {name: asdict(step) for name, step in options.items()},
                  "required_seats": required,
                  "seconds": round(monotonic() - started, 3)}
        self.trace["plans"].append(record)
        try:
            placements = parse_placements(raw, options, required)
        except ValueError as exc:
            record["error"] = str(exc)
            self.feedback.append(f"Invalid plan: {exc}")
            return
        self.pending = placements
        record["steps"] = [asdict(step) for step in self.pending]
        record["centers"] = {name: candidate.source.center.tolist() for name, candidate in self.objects.items()}

    def replan(self, obs, message):
        self.pending.clear()
        if self.replanned_after_motion or np.max(np.abs(self.commanded - arm.HOME)) >= .03:
            return
        self.replanned_after_motion = True
        self.feedback.append(message)
        self.request_plan(obs)

    def needs_camera_refresh(self):
        return (super().needs_camera_refresh()
                or self.index >= len(self.moves) and (self.active is not None or self.focused is not None
                                                     or bool(self.pending)))

    def start_placement(self, step, obs, *, staged=False):
        fixture, views = observed_scene(obs)
        candidate = self.objects[step.part]
        if fixture is None:
            return False
        if (obs["step"] > 0 or staged) and candidate.source.mode != "survey_only":
            candidate = refresh_source(candidate, fixture, views)
            if candidate is None:
                self.trace["events"].append({"status": "source_lost", "step": asdict(step)})
                return False
            self.objects[step.part] = candidate
        if candidate.model.kind == "nut" and (candidate.source.mode == "survey_only"
                or self.attempt and candidate.source.error > 2.0):
            moves = arm.centered_survey(self.commanded, candidate.source.center, .265, ([.43, -.53], [.89, -.04]))
            if moves:
                self.focused = (step, fixture, views, candidate)
                self.moves, self.index, self.waiting = moves, 0, 0
                return True
            if candidate.source.mode == "survey_only":
                return False
        stage_center = None
        moves = [] if candidate.source.mode == "standing_bolt" and step.seat.startswith("bore") else (
            self.build_motion(fixture, step, candidate)
        )
        if not moves and not staged and candidate.model.kind == "bolt" and step.seat.startswith("bore"):
            # Move to a reachable regrasp and measure the new pose before insertion.
            rest_height = candidate.model.geometry.heights["flat_bolt"]
            moves, expected = arm.lay_bolt_flat(self.commanded, candidate.source, self.motion, rest_height)
            if moves:
                stage_center = np.r_[expected[0], arm.TABLE + rest_height]
        if not moves:
            self.trace["events"].append({"status": "no_feasible_path", "step": asdict(step)})
            return False
        self.moves, self.index, self.waiting = moves, 0, 0
        self.active = (step, fixture, views, stage_center)
        return True

    def build_motion(self, fixture, step, candidate):
        q, motion = self.commanded, self.motion
        source, model = candidate.source, candidate.model
        if not step.seat:
            base = self.objects[step.on]
            shaft_height = float(np.ptp(base.model.geometry.vertices[:, 0]))
            return washer_stack.transfer(q, fixture, source.center[:2], base.source.center,
                                         motion["bolt_to_tray"], shaft_height=shaft_height,
                                         thickness=model.length, diameter=2 * model.radius)
        if step.pose == "standing":
            if model.size in (16, 24) and source.mode == "flat_bolt":
                return head_down_tray._rotate_and_place(q, fixture, source, model, motion)
            return []
        if step.seat == "tray":
            if model.kind == "bolt" and source.mode == "flat_bolt":
                return tray_pair.place(q, fixture, model.size, source, arm.TRAY, motion)
            if model.kind == "nut":
                return self.move_tray_nut(fixture, model, source)
            heights = (model.geometry.vertices @ source.rotation.T)[:, 2] + source.center[2]
            part = Part(source.center, source.rotation[:, 0], 2 * model.radius,
                        float(np.ptp(model.geometry.vertices[:, 0])), heights.min(), heights.max(), 1.)
            try:
                tilt = .68 if model.kind == "bolt" else 0.
                return arm.build_skill(q, fixture, (model.kind, "bolt_to_tray", part, arm.TRAY), motion, tilt,
                                       align_washer=self.attempt == 0)
            except ValueError:
                return []
        seat = DESTINATIONS[step.seat].center
        if model.kind == "nut":
            return arm.build_nut_path(q, fixture, source, motion["nut_to_fixture"], seat=seat)
        if model.kind == "washer":
            return arm.build_washer_seat(q, fixture, source, seat, motion["bolt_to_tray"],
                                         low_release=self.attempt == 0)
        return arm.build_bore_path(q, fixture, source, motion, seat=seat, shaft_length=model.length,
                                   over_washer=bool(step.on), terminal_yaw=.55 if self.attempt else 0.)

    def next_action(self, obs):
        if self.index < len(self.moves) or self.needs_skill_continuation():
            return super().next_action(obs)
        if self.recovery_target is not None:
            if self.active is not None or self.focused is not None or self.pending:
                self.trace["events"].append({"status": "tracking_stop"})
            self.pending.clear()
            self.active = None
            self.focused = None
            return super().next_action(obs)
        if self.focused is not None:
            step, fixture, before, candidate = self.focused
            self.focused = None
            source = locate_surveyed_nut(obs, fixture, candidate.model, candidate.source.center, coarse=True)
            if source is not None:
                item = replace(candidate, source=source)
                moves = self.build_motion(fixture, step, item)
                if moves:
                    self.objects[step.part] = item
                    self.moves, self.index, self.waiting = moves, 0, 0
                    self.active = (step, fixture, before, None)
                    return super().next_action(obs)
            self.trace["events"].append({"status": "wrist_source_unconfirmed", "step": asdict(step)})
            self.pending.clear()
        if self.active is not None:
            step, fixture, before, stage_center = self.active
            self.active = None
            if stage_center is not None:
                item = self.objects[step.part]
                self.objects[step.part] = replace(item, source=replace(item.source, center=stage_center))
                if self.start_placement(step, obs, staged=True):
                    return super().next_action(obs)
                self.replan(obs, "The rotated bolt could not be localized. Inspect the live views again.")
            else:
                _, after = observed_scene(obs)
                scores = placement_observed(step, fixture, before, after, self.objects)
                verified = (len(scores) >= 2 and scores[0] >= .32 and scores[1] >= .14
                            or bool(scores) and scores[0] >= .72)
                self.trace["events"].append({"status": "verified" if verified else "unconfirmed",
                                             "step": asdict(step), "view_progress": scores})
                model = self.objects[step.part].model
                description = f"M{model.size} {model.kind} to {step.seat or 'its standing support'}"
                if verified:
                    self.feedback.append(f"Completed: {description}.")
                else:
                    if self.attempt == 0:
                        self.attempt += 1
                        if self.start_placement(step, obs):
                            return super().next_action(obs)
                    self.replan(obs, f"Unconfirmed: {description}. Inspect the live views again.")
            self.attempt = 0
        if not self.pending and self.feedback and self.plan_calls == 1 and obs["step"] == 0:
            self.request_plan(obs)
        if self.pending and self.start_placement(self.pending.pop(0), obs):
            return super().next_action(obs)
        self.pending.clear()
        return arm.action(arm.ZERO, self.gripper)

    def needs_skill_continuation(self):
        return self.tray_nut_search is not None
