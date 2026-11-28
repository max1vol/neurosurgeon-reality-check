"""Fit a standing/lying bolt classifier using rendered public simulator scenes."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from policy.vision import locate


def collect(engine, start, count):
    from rc_engine.schema import encode_obs

    inputs, labels = [], []
    for seed in range(start, start + 2 * count, 2):
        raw = engine.reset(seed)
        upright = abs(engine.bolt_points("bolt")["axis"][2]) > .65

        def record(features):
            inputs.append(features)
            labels.append(upright)
            return False

        locate(encode_obs(engine.spec, 0, raw, 90), pose_model=record)
    return np.asarray(inputs), np.asarray(labels, dtype=float)


def fit(inputs, labels):
    mean, scale = inputs.mean(axis=0), np.maximum(inputs.std(axis=0), 1e-5)
    normalized = (inputs - mean) / scale
    design = np.column_stack((normalized, np.ones(len(inputs))))

    def objective(beta):
        logits = design @ beta
        loss = np.mean(np.logaddexp(0., logits) - labels * logits) + .035 * (beta[:-1] @ beta[:-1])
        penalty = .07 * np.r_[beta[:-1], 0.]
        gradient = design.T @ (expit(logits) - labels) / len(labels) + penalty
        return loss, gradient

    result = minimize(objective, np.zeros(design.shape[1]), method="BFGS", jac=True)
    if not result.success:
        raise RuntimeError(result.message)
    return mean, scale, result.x


def main():
    from rc_engine.tasks.tabletop import TabletopEnv

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("--examples", type=int, default=40)
    parser.add_argument("--validation", type=int, default=16)
    args = parser.parse_args()
    engine = TabletopEnv("bolt_to_tray")
    try:
        train, labels = collect(engine, 1000, args.examples)
        val, val_labels = collect(engine, 3000, args.validation)
    finally:
        engine.close()
    if len(train) < 15 or len(np.unique(labels)) != 2 or not len(val):
        raise ValueError("insufficient visible examples with both bolt poses")
    mean, scale, beta = fit(train, labels)
    preds = (((val - mean) / scale) @ beta[:-1] + beta[-1]) >= 0
    heuristic = ~((val[:, 0] >= .083) & (val[:, 1] < val[:, 0] * .64))
    result = {
        "version": 1, "mean": mean.tolist(), "scale": scale.tolist(), "beta": beta.tolist(),
        "training_visible": len(train), "training_total": args.examples,
        "validation_visible": len(val), "validation_total": args.validation,
        "validation_correct": int(np.count_nonzero(preds == val_labels)),
        "heuristic_correct": int(np.count_nonzero(heuristic == val_labels)),
    }
    args.weights.mkdir(parents=True, exist_ok=True)
    (args.weights / "bolt_pose.json").write_text(json.dumps(result, indent=2) + "\n")
    print(f"Validation {result['validation_correct']}/{len(val)} visible poses. "
          f"Geometric baseline {result['heuristic_correct']}/{len(val)}.")


if __name__ == "__main__":
    main()
