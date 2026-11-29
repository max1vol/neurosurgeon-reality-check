"""Train a nut release policy on counterfactual public fixture rollouts."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from policy.fasteners import FastenerPolicy
from policy.release_model import RELEASE_ADJUSTMENTS, ReleaseModel, release_features
from scripts.score_fixture import run_episode


class ReleaseTrial(FastenerPolicy):
    def __init__(self, choice):
        self.choice = choice
        self.features = None

    def nut_release_action(self, q, release, aperture):
        self.features = release_features(q, release.destination, release.seat_yaw, release.depth, aperture)
        return self.choice


def collect(args):
    from rc_engine.arm_limits import SAFETY_LIMITS
    from rc_engine.tasks.tabletop import TabletopEnv

    policy = ReleaseTrial(args.action)
    policy.load()
    engine = TabletopEnv("bolt_and_nut_to_fixture")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    try:
        with args.output.open("w") as stream:
            for seed in args.seeds:
                policy.features = None
                result = run_episode(engine, policy, seed, 1200)
                limits = result["limits"]
                safe = (not limits.get("protective_stop") and not any(result["clamps"].values())
                        and all(limits["safety_peaks"][name] <= limit for name, limit in SAFETY_LIMITS.items()))
                row = {"seed": seed, "action": args.action, "score": result["score"],
                       "completed": result["success"], "safe": bool(safe),
                       "features": None if policy.features is None else policy.features.tolist()}
                stream.write(json.dumps(row) + "\n")
                stream.flush()
                print(f"Seed {seed}  release {args.action}  {row['score']:.2f}", flush=True)
    finally:
        engine.close()


def read_pairs(paths):
    by_seed = {}
    for path in paths:
        for line in path.read_text().splitlines():
            row = json.loads(line)
            by_seed.setdefault(row["seed"], {})[row["action"]] = row
    seeds, features, scores, completions, safety = [], [], [], [], []
    for seed, trial in by_seed.items():
        baseline = trial.get(0)
        if len(trial) != len(RELEASE_ADJUSTMENTS) or baseline is None or baseline["features"] is None:
            continue
        rows = [trial[i] for i in range(len(RELEASE_ADJUSTMENTS))]
        seeds.append(seed)
        features.append(baseline["features"])
        scores.append([row["score"] for row in rows])
        completions.append([row["completed"] for row in rows])
        safety.append([row["safe"] for row in rows])
    return seeds, np.asarray(features), np.asarray(scores), np.asarray(completions), np.asarray(safety)


def fit(args):
    seeds, features, scores, completed, safe = read_pairs(args.train)
    if len(features) < 16:
        raise ValueError("at least 16 complete sets of counterfactual rollouts are required")
    mean = features.mean(axis=0)
    scale = np.maximum(features.std(axis=0), .001)
    design = np.column_stack((np.ones(len(features)), (features - mean) / scale))
    # Train on improvement relative to the existing controller. An unsafe
    # candidate receives a penalty even if the simulator recorded success.
    rewards = np.where(safe, scores, -20.)
    advantage = rewards[:, 1:] - rewards[:, :1]
    regularization = np.eye(design.shape[1]) * args.ridge * len(design)
    regularization[0, 0] = 0.
    coefficients = np.linalg.solve(design.T @ design + regularization, design.T @ advantage)
    checkpoint = {"version": 1, "mean": mean.tolist(), "scale": scale.tolist(),
                  "coefficients": coefficients.tolist(), "minimum_gain": args.minimum_gain,
                  "adjustments_m": RELEASE_ADJUSTMENTS, "training_scenes": len(features)}
    model = ReleaseModel(checkpoint)

    def evaluate(name, x, points, complete, safe_actions):
        choices = np.array([model.select(row) for row in x])
        idx = np.arange(len(x))
        result = {"scenes": len(x), "chosen_mean": float(points[idx, choices].mean()),
                  "baseline_mean": float(points[:, 0].mean()),
                  "chosen_completed": int(complete[idx, choices].sum()),
                  "baseline_completed": int(complete[:, 0].sum()),
                  "chosen_unsafe": int((~safe_actions[idx, choices]).sum()),
                  "baseline_unsafe": int((~safe_actions[:, 0]).sum()),
                  "chosen_actions": np.bincount(choices, minlength=len(RELEASE_ADJUSTMENTS)).tolist(),
                  "safe_oracle_mean": float(np.max(np.where(safe_actions, points, 0.), axis=1).mean()),
                  "fixed_action_means": points.mean(axis=0).tolist()}
        print(f"{name} {json.dumps(result)}")
        return result

    checkpoint["training"] = evaluate("Training", features, scores, completed, safe)
    if args.validation:
        val_seeds, *validation = read_pairs(args.validation)
        if not val_seeds:
            raise ValueError("validation data has no paired rollouts")
        if set(seeds).intersection(val_seeds):
            raise ValueError("training and validation must use different simulator starts")
        checkpoint["validation"] = evaluate("Validation", *validation)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(checkpoint, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(required=True)
    trials = subparsers.add_parser("collect")
    trials.add_argument("--action", required=True, type=int, choices=range(len(RELEASE_ADJUSTMENTS)))
    trials.add_argument("--seeds", required=True, nargs="+", type=int)
    trials.add_argument("--output", required=True, type=Path)
    trials.set_defaults(run=collect)
    training = subparsers.add_parser("fit")
    training.add_argument("--train", required=True, nargs="+", type=Path)
    training.add_argument("--validation", nargs="+", type=Path)
    training.add_argument("--ridge", type=float, default=.5)
    training.add_argument("--minimum-gain", type=float, default=.35)
    training.add_argument("--output", required=True, type=Path)
    training.set_defaults(run=fit)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
