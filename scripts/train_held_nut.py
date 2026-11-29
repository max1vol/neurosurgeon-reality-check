"""Collect public simulator labels and fit the wrist-based nut offset model."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from policy.arm import TABLE, frames
from policy.fasteners import FastenerPolicy
from policy.held_nut import HeldNutModel, NOMINAL_DEPTH, held_nut_features
from policy.vision import decode


def capture(engine, policy, seed):
    from rc_engine.schema import JointDelta, _jpeg_b64, encode_obs, encode_proprio

    engine.render = True
    obs = encode_obs(engine.spec, 0, engine.reset(seed), 90)
    obs["episode_id"] = f"held-nut-{seed}"
    engine.render = False
    for step in range(630):
        obs["step"] = step
        if step and policy.index < len(policy.moves):
            release = policy.moves[policy.index].nut_release
            if release is not None:
                if release.depth != .127 or obs["proprio"]["gripper"] <= .24:
                    return None
                q = np.asarray(obs["proprio"]["joint_pos"])
                frame = decode(_jpeg_b64(engine._grab(engine.data, "wrist", (640, 360)), 90))
                features = held_nut_features(frame, q)
                if features is None:
                    return None
                # Use simulator poses only as training labels at the stationary grasp.
                position, _ = engine.part_pose("nut")
                palm, rotation = frames(q)[4:]
                expected = palm + NOMINAL_DEPTH * rotation[:, 2]
                offset = (position + [0., 0., TABLE] - expected) @ rotation[:, :2]
                return {"seed": seed, "features": features.tolist(), "offset_mm": (1000. * offset).tolist()}
        if step and policy.needs_camera_refresh():
            for camera in obs["images"]:
                obs["images"][camera] = _jpeg_b64(engine._grab(engine.data, camera, (640, 360)), 90)
        action = policy.act(obs)
        result = engine.step(JointDelta(tuple(action["values"]), action["gripper"]))
        obs["proprio"] = encode_proprio(result.obs)
        if result.done:
            return None
    return None


def collect(args):
    from rc_engine.tasks.tabletop import TabletopEnv

    policy = FastenerPolicy()
    policy.load()
    policy.held_nut_model = None
    engine = TabletopEnv("bolt_and_nut_to_fixture")
    try:
        with args.output.open("w") as output:
            for seed in args.seeds:
                example = capture(engine, policy, seed)
                if example is not None:
                    print(json.dumps(example), file=output, flush=True)
                print(f"Seed {seed} {'visible' if example is not None else 'skipped'}", flush=True)
    finally:
        engine.close()


def load_examples(paths):
    rows = [json.loads(line) for path in paths for line in path.read_text().splitlines()]
    return (set(row["seed"] for row in rows), np.array([row["features"] for row in rows]),
            np.array([row["offset_mm"] for row in rows]))


def fit(args):
    train_seeds, features, offsets = load_examples(args.train)
    validation_seeds, val_features, val_offsets = load_examples(args.validation)
    if train_seeds & validation_seeds or len(train_seeds) < 16 or not validation_seeds:
        raise ValueError("provide at least 16 training starts and a separate validation set")
    center = features.mean(axis=0)
    scale = np.maximum(features.std(axis=0), .1)
    design = np.column_stack((np.ones(len(features)), (features - center) / scale))
    penalty = np.eye(design.shape[1]) * .12 * len(features)
    penalty[0, 0] = 0.
    coeff = np.linalg.solve(design.T @ design + penalty, design.T @ offsets)
    checkpoint = {"version": 1, "mean": center.tolist(), "scale": scale.tolist(),
                  "coefficients": coeff.tolist(), "training_scenes": len(train_seeds)}
    model = HeldNutModel(checkpoint)
    errors = val_offsets - np.array([model.predict_mm(row) for row in val_features])
    checkpoint["validation"] = {"scenes": len(validation_seeds),
                                "without_model_mae_mm": float(np.linalg.norm(val_offsets, axis=1).mean()),
                                "model_mae_mm": float(np.linalg.norm(errors, axis=1).mean())}
    args.output.write_text(json.dumps(checkpoint, indent=2) + "\n")
    print(json.dumps(checkpoint["validation"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    collection = commands.add_parser("collect")
    collection.add_argument("--seeds", nargs="+", type=int, required=True)
    collection.add_argument("--output", type=Path, required=True)
    collection.set_defaults(run=collect)
    training = commands.add_parser("fit")
    training.add_argument("--train", nargs="+", type=Path, required=True)
    training.add_argument("--validation", nargs="+", type=Path, required=True)
    training.add_argument("--output", type=Path, required=True)
    training.set_defaults(run=fit)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
