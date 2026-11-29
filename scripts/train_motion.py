"""Fit per-skill motion priors using Reality Check LeRobot v3.0 parquet data."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from policy.arm import frames

SKILLS = ("bolt_to_tray", "nut_to_fixture", "bolt_to_fixture")
DATASET = "w3joe/reality-check-dataset"


def fit(data_dir):
    trials = defaultdict(list)
    episodes = defaultdict(list)
    sources = sorted(data_dir.glob("samples-*.parquet"))
    if not sources:
        raise ValueError("no samples-*.parquet files in the dataset directory")
    for src in sources:
        table = pq.read_table(src, columns=["episode_index", "task_index", "frame_index", "action"])
        for episode, task, step, action in zip(*(table[k].to_pylist() for k in table.column_names)):
            episodes[episode].append((step, task, action))
    for data in episodes.values():
        data.sort()
        actions = np.array([row[2] for row in data], dtype=float)
        if actions.shape[1] != 7 or not np.isfinite(actions).all():
            continue
        closed = actions[:, 6] < .45
        transitions = np.diff(closed.astype(int), prepend=0)
        starts, releases = (np.flatnonzero(transitions == v) for v in (1, -1))
        task = SKILLS[data[0][1]]
        for start in starts:
            ends = releases[releases > start]
            if not len(ends) or ends[0] - start < 12:
                continue
            end = int(ends[0])
            cartesian = np.array([frames(q[:6])[4] for q in actions[start:end + 1]])
            lift = float(cartesian[:, 2].max() - cartesian[0, 2])
            travel = float(np.linalg.norm(cartesian[-1, :2] - cartesian[0, :2]))
            if lift < .045 or travel < .035:
                continue
            speed = np.linalg.norm(np.diff(cartesian, axis=0), axis=1) / .05
            moving = speed[speed > .025]
            first_motion = np.flatnonzero(np.linalg.norm(cartesian - cartesian[0], axis=1) > .012)
            trials[task].append((lift, np.quantile(moving, .80), first_motion[0]))
    priors = {}
    for skill in SKILLS:
        data = np.asarray(trials[skill])
        if len(data) < 10:
            raise ValueError(f"insufficient pick-and-place demonstrations for {skill}")
        priors[skill] = {
            "examples": len(data),
            "lift_m": round(float(np.quantile(data[:, 0], .45)), 5),
            "travel_m_s": round(float(np.quantile(data[:, 1], .65)), 5),
            "close_steps": int(np.clip(np.median(data[:, 2]), 8, 20)),
        }
    return {"version": 1, "dataset": DATASET, "revision": "v3.0", "episodes": len(episodes), "skills": priors}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("weights", type=Path)
    args = parser.parse_args()
    priors = fit(args.data)
    args.weights.mkdir(parents=True, exist_ok=True)
    (args.weights / "motion.json").write_text(json.dumps(priors, indent=2) + "\n")
    print(json.dumps(priors, indent=2))


if __name__ == "__main__":
    main()
