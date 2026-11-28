"""Reality Check schema-v3 policy with RGB localization and demonstration-fitted motion priors."""
from dataclasses import dataclass
import json
from math import atan2, pi
import os
from pathlib import Path

import numpy as np
from rc_sdk.policy import Policy
from scipy.spatial.transform import Rotation, Slerp

from .arm import HOME, TABLE, down, frames, safe, solve, step_towards, z_rotation
from .vision import fixture_transform, locate

TRAY = (-.0735, 0.)
SMALL_BORE = (.0072, .0035)
NUT_POCKET = (.07735, .07750)
BLOCK_TOP = TABLE + .115
GRASP_OFFSET = .106
FINGERTIP_OFFSET = .138
ZERO = np.zeros(6)


@dataclass(frozen=True)
class Waypoint:
    q: np.ndarray
    gripper: float
    dwell: int
    speed: float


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


def build_skill(q, fixture, item, priors, approach_tilt=0.):
    kind, skill, part, seat = item
    motion = priors[skill]
    speed = float(np.clip(motion["travel_m_s"], .12, .27))
    builder = PathBuilder(q)
    axis = axis_orientation(part, kind)
    initial = frames(q)[5]
    opening = np.array([-axis[1], axis[0], 0.])
    if kind == "bolt" and abs(axis[2]) > .70:
        opening = np.array([-np.sin(fixture[2]), np.cos(fixture[2]), 0.])
    if np.linalg.norm(opening) < .22:
        opening = initial[:, 1].copy()
    grip_rot = yaw_for_opening(opening, initial)
    pick = part.center.copy()
    if kind == "washer":
        pick[2] = TABLE + .134
    elif skill == "bolt_to_fixture":
        pivot = np.cross(axis, [0., 0., 1.])
        pivot /= np.linalg.norm(pivot)
        grip_rot = Rotation.from_rotvec(-approach_tilt * pivot).as_matrix() @ grip_rot
        point = part.center - .007 * axis
        pick = point - grip_rot[:, 2] * .114
    else:
        pick[2] = max(TABLE + FINGERTIP_OFFSET + .004, pick[2] + GRASP_OFFSET)
    above = pick + [0, 0, max(.095, min(.17, motion["lift_m"]))]
    builder.pose(above, grip_rot, 1., speed)
    builder.line(pick, grip_rot, 1., min(speed, .115))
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
            drop_rot = yaw_for_opening(tray_long, grip_rot)
        pick_offset = part.center[2] - pick[2]
        release_z = TABLE + (.035 if kind == "washer" else .022 + .5 * (part.top - part.bottom))
        release = np.array([*zone[:2], max(TABLE + .17, release_z - pick_offset)])
        if kind == "bolt" and abs(axis[2]) > .60 and approach_tilt:
            tray_direction = tray_long if axis @ tray_long >= 0 else -tray_long
            rotation_axis = np.cross(axis, tray_direction)
            rotation_axis /= np.linalg.norm(rotation_axis)
            angle = np.arccos(np.clip(axis @ tray_direction, -1., 1.))
            drop_rot = Rotation.from_rotvec(approach_tilt * angle * rotation_axis).as_matrix() @ grip_rot
            held_offset = drop_rot @ grip_rot.T @ (part.center - pick)
            release = np.array([*zone[:2], TABLE + .059]) - held_offset
            release[2] = max(release[2], TABLE + .030 - FINGERTIP_OFFSET * drop_rot[2, 2])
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

    carried = np.array([*zone[:2], max(.205, release[2] + .085)])
    transit = above.copy()
    transit[2] = carried[2]
    builder.line(transit, grip_rot, 0., speed)
    builder.line(carried, grip_rot, 0., speed)
    builder.line(carried, drop_rot, 0., min(speed, .12))
    builder.line(release, drop_rot, 0., min(speed, .095))
    release_open = 1. if skill == "bolt_to_tray" else .58 if kind == "bolt" else .76
    builder.target(builder.q, release_open, 19, speed)
    builder.line(carried, drop_rot, release_open, min(speed, .16))
    builder.target(HOME, 1., 7, speed)
    return builder.moves


class FastenerPolicy(Policy):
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
        self.episode_id = None

    def plan(self, obs, initial_right=None):
        fixture, targets = locate(obs, initial_right, self.pose_model)
        moves = []
        if fixture is not None:
            for item in requested_skills(obs["instruction"], targets):
                kind, skill, part, _ = item
                if kind == "bolt" and skill == "bolt_to_fixture":
                    relative = (part.center[:2] - fixture[:2]) @ z_rotation(fixture[2])[:2, :2]
                    if relative[0] < .178 and abs(relative[1]) < .13:
                        continue
                    tilts = (.49, .68, .36, .87)
                elif kind == "bolt" and abs(part.axis[2]) > .60:
                    tilts = (.87, .70, 0.)
                else:
                    tilts = (0.,)
                for tilt in tilts:
                    try:
                        path = build_skill(self.commanded if not moves else HOME, fixture, item, self.motion, tilt)
                    except ValueError:
                        continue
                    moves.extend(path)
                    break
        return moves

    def start(self, obs):
        self.episode_id = obs["episode_id"]
        self.commanded = HOME.copy()
        self.moves = []
        self.index = 0
        self.waiting = 0
        self.gripper = 1.
        self.tracking_errors = 0
        self.recovery_target = None
        self.actions = {}
        self.initial_right = None
        if obs["step"] != 0:
            return
        self.moves = self.plan(obs)
        if self.moves:
            return
        builder = PathBuilder(HOME)
        try:
            builder.pose(np.array([.848, -.182, .285]), frames(HOME)[5], 1., .21, 13)
        except ValueError:
            return
        self.initial_right = obs["images"]["right"]
        self.moves = builder.moves

    def act(self, obs):
        step = obs["step"]
        if self.episode_id != obs["episode_id"]:
            self.start(obs)
        if step not in self.actions:
            self.actions[step] = self.next_action(obs)
        return self.actions[step]

    def next_action(self, obs):
        if self.recovery_target is not None:
            delta = step_towards(self.commanded, self.recovery_target, .08)
            self.commanded += delta
            return action(delta, self.gripper)
        if self.index >= len(self.moves) and self.initial_right is not None:
            self.moves = self.plan(obs, self.initial_right)
            self.initial_right = None
            self.index = 0
        if self.index >= len(self.moves):
            return action(ZERO, self.gripper)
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
            return action(delta, self.gripper)
        delta = step_towards(self.commanded, target.q, target.speed)
        self.commanded += delta
        self.gripper = target.gripper
        distance = np.max(np.abs(target.q - measured))
        if np.max(np.abs(self.commanded - target.q)) <= 1e-5 and (distance < .028 or self.waiting > 45):
            if self.waiting >= target.dwell:
                self.index += 1
                self.waiting = 0
            else:
                self.waiting += 1
        elif np.max(np.abs(self.commanded - target.q)) <= 1e-5:
            self.waiting += 1
        return action(delta, self.gripper)
