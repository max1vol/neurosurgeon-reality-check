"""Fit the M16 bore calibration using labeled resets from the public simulator."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from policy.m16_rim import M16RimCalibration, visible_bore_center


def visible_residuals(engine, seeds):
    from rc_engine.schema import encode_obs

    residuals = []
    for seed in seeds:
        center = visible_bore_center(encode_obs(engine.spec, 0, engine.reset(seed), 90))
        if center is not None:
            residuals.append(1000. * (np.asarray(engine.seats["bore_m16"].xy) - center[:2]))
    return np.asarray(residuals)


def main():
    from rc_engine.tasks.tabletop import TabletopEnv

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", nargs="+", required=True, type=int)
    parser.add_argument("--validation", nargs="+", type=int, default=[])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if set(args.train).intersection(args.validation):
        parser.error("training and validation starts must be disjoint")

    engine = TabletopEnv("bolt_and_nut_to_fixture")
    try:
        train = visible_residuals(engine, args.train)
        validation = visible_residuals(engine, args.validation)
    finally:
        engine.close()
    if len(train) < 16:
        parser.error("at least 16 training scenes must expose the bore rim in both views")

    checkpoint = {"version": 1, "training_scenes": len(train),
                  "mean_residual_mm": np.mean(train, axis=0).tolist()}
    model = M16RimCalibration(checkpoint)
    if len(validation):
        before = np.linalg.norm(validation, axis=1).mean()
        after = np.linalg.norm(validation - 1000. * model.offset, axis=1).mean()
        print(f"Visible validation scenes {len(validation)}/{len(args.validation)}, mean error {before:.3f} to {after:.3f} mm")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(checkpoint, indent=2) + "\n")
    print(f"Fitted from {len(train)} scenes and saved to {args.output}")


if __name__ == "__main__":
    main()
