"""Optional FLUX 3 Action corrections at grasp and release on the UR12e."""

import json
import os
from dataclasses import replace
from pathlib import Path
from time import monotonic

import numpy as np

from .arm import frames, safe, step_towards
from .composed import ComposedFastenerPolicy
from .fasteners import FastenerPolicy, action
from .skill_planner import load_planner
from .vision import decode


CAMERAS = ("wrist", "left", "right")
SKILLS = ("bolt_to_tray", "bolt_to_fixture", "nut_to_fixture")
CONTACT_STEPS = 4
MAX_JOINT_OFFSET = .018
MAX_PALM_OFFSET = .005
MAX_CONTACT_SPEED = .065


def load_controller():
    root = Path(os.environ.get("RC_WEIGHTS_DIR", "/weights"))
    checkpoint = Path(os.environ.get("RC_FLUX_WEIGHTS", root / "flux"))
    encoders = Path(os.environ.get("RC_FLUX_ENCODERS", root / "flux_encoders"))
    for path in (checkpoint / "config.json", checkpoint / "manifest.json", checkpoint / "model.safetensors",
                 checkpoint / "captions.json", encoders / "video_vae.safetensors", encoders / "text_encoder"):
        if not path.exists():
            raise FileNotFoundError(f"missing UR12e FLUX component: {path}")
    captions = json.loads((checkpoint / "captions.json").read_text())
    if set(captions) != set(SKILLS) or not all(isinstance(s, str) and s.strip() for s in captions.values()):
        raise ValueError("captions.json must map the three UR12e skills to their training captions")

    import torch
    from flux_action.config import DROID_INFERENCE_SETTINGS, PolicyConfig
    from flux_action.models.text_encoder import load_text_encoder
    from flux_action.models.video_vae import load_video_vae
    from flux_action.policy import FluxActionPolicy

    if not torch.cuda.is_available():
        raise RuntimeError("the UR12e FLUX controller requires a CUDA runtime")
    config_name = "config.native.json" if (checkpoint / "config.native.json").is_file() else "config.json"
    config = PolicyConfig(**json.loads((checkpoint / config_name).read_text()))
    if (config.action_modality != "action_prediction_ur12e" or config.action_dim != 7 or config.fps != 20
            or config.camera_layout != "droid" or tuple(config.camera_keys) != tuple(f"images.{k}" for k in CAMERAS)
            or config.action_parameterization != "absolute" or config.gripper_flip_dims
            or config.inference_profile != "default" or config.chunk_size < CONTACT_STEPS):
        raise ValueError("expected a FLUX export trained on the 20 Hz, seven-channel Reality Check UR12e")
    vae = load_video_vae(str(encoders / "video_vae.safetensors"))
    text = load_text_encoder(str(encoders / "text_encoder"))
    model = FluxActionPolicy.from_pretrained(checkpoint, video_vae=vae, text_encoder=text, device="cuda")
    for name, value in DROID_INFERENCE_SETTINGS.items():
        if getattr(model.config, name) is None:
            setattr(model.config, name, value)

    def predict(obs, skill):
        state = obs["proprio"]
        batch = {"state": torch.tensor([*state["joint_pos"], state["gripper"]],
                                       device="cuda", dtype=torch.float32)[None],
                 "task": [captions[skill]]}
        for camera in CAMERAS:
            rgb = np.ascontiguousarray(decode(obs["images"][camera])[:, :, ::-1].transpose(2, 0, 1))
            batch[f"images.{camera}"] = torch.from_numpy(rgb)[None].to("cuda")
        return model.predict_action_chunk(batch)[0].float().cpu().numpy()

    return predict


def contact_chunk(prediction, commanded, target, gripper, target_mode="absolute"):
    """Accept a short prefix inside the nominal contact envelope."""
    prediction = np.asarray(prediction, dtype=float)
    if prediction.ndim != 2 or prediction.shape[1] != 7 or len(prediction) < CONTACT_STEPS:
        return [], commanded, gripper, "invalid_shape"
    prediction = prediction[:CONTACT_STEPS]
    if not np.isfinite(prediction).all():
        return [], commanded, gripper, "nonfinite"

    palm = frames(target.q)[4]
    q = commanded.copy()
    opening = gripper
    actions = []
    anchor = prediction[0, :6]
    for command in prediction:
        goal = command[:6]
        if target_mode == "relative":
            offset = goal - anchor
            size = np.max(np.abs(offset))
            if size > MAX_JOINT_OFFSET:
                offset *= .99 * MAX_JOINT_OFFSET / size
            travel = np.linalg.norm(frames(target.q + offset)[4] - palm)
            if travel > MAX_PALM_OFFSET:
                offset *= .95 * MAX_PALM_OFFSET / travel
            goal = target.q + offset
        if (np.max(np.abs(goal - target.q)) > MAX_JOINT_OFFSET or not safe(goal)
                or np.linalg.norm(frames(goal)[4] - palm) > MAX_PALM_OFFSET):
            return [], commanded, gripper, "outside_contact_envelope"
        delta = step_towards(q, goal, MAX_CONTACT_SPEED)
        q += delta
        # Only advance in the direction of the selected grasp or release.
        opening = float(np.clip(command[6], min(opening, target.gripper), max(opening, target.gripper)))
        actions.append(action(delta, opening))
    if np.max(np.abs(q - commanded)) < .0005 and abs(opening - gripper) < .02:
        return [], commanded, gripper, "no_correction"
    return actions, q, opening, "applied"


class FluxFastenerPolicy(ComposedFastenerPolicy):
    def load(self, *, planner=None):
        FastenerPolicy.load(self)
        self.target_mode = os.environ.get("RC_FLUX_TARGET_MODE", "absolute")
        if self.target_mode not in {"absolute", "relative"}:
            raise ValueError("RC_FLUX_TARGET_MODE must be absolute or relative")
        self.predict_contact = load_controller()
        self.complete_plan = load_planner() if planner is None else planner

    def start(self, obs):
        self.contact_phases = set()
        super().start(obs)
        self.trace["controller"] = []

    def start_placement(self, step, obs, *, staged=False):
        started = super().start_placement(step, obs, staged=staged)
        if started:
            self.contact_phases.clear()
        return started

    def contact_phase(self):
        if self.recovery_target is not None or self.active is None or not 0 < self.index < len(self.moves):
            return None
        step, _, _, stage_center = self.active
        if step.on or step.pose or stage_center is not None:
            return None
        kind = self.objects[step.part].model.kind
        if kind == "bolt" and step.seat == "tray":
            skill = "bolt_to_tray"
        elif kind == "bolt" and step.seat.startswith("bore"):
            skill = "bolt_to_fixture"
        elif kind == "nut" and step.seat.startswith("hex"):
            skill = "nut_to_fixture"
        else:
            return None

        move, previous = self.moves[self.index], self.moves[self.index - 1]
        if (move.dwell < CONTACT_STEPS or not np.array_equal(move.q, previous.q)
                or np.max(np.abs(move.q - self.commanded)) > .0001
                or move.nut_release is not None or move.m16_centering_limit or move.bolt_pickup is not None
                or move.late_retry_pickup is not None):
            return None
        if move.gripper == 0. and self.gripper > .25:
            phase = "grasp"
        elif previous.gripper == 0. and self.gripper == 0. and move.gripper >= .25:
            phase = "seat"
        else:
            return None
        return None if phase in self.contact_phases else (phase, skill)

    def needs_camera_refresh(self):
        return self.contact_phase() is not None or super().needs_camera_refresh()

    def next_action(self, obs):
        contact = self.contact_phase()
        if contact is not None and obs["step"] <= 1200 - CONTACT_STEPS:
            phase, skill = contact
            self.contact_phases.add(phase)
            started = monotonic()
            move = self.moves[self.index]
            if np.max(np.abs(np.asarray(obs["proprio"]["joint_pos"]) - self.commanded)) > .028:
                actions, status = [], "tracking_error"
            else:
                prediction = self.predict_contact(obs, skill)
                actions, q, opening, status = contact_chunk(prediction, self.commanded, move, self.gripper,
                                                           self.target_mode)
            self.trace["controller"].append({"step": obs["step"], "phase": phase, "skill": skill,
                                             "status": status, "seconds": round(monotonic() - started, 4),
                                             "actions": len(actions)})
            if actions:
                self.commanded, self.gripper = q, opening
                self.moves[self.index] = replace(move, q=q)
                self.waiting += len(actions)
                return {"type": "action_chunk", "actions": actions}
        return super().next_action(obs)
