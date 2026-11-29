"""Run the public fixture task in-process with per-placement diagnostics."""
import argparse
import json
from pathlib import Path
import sys
from time import monotonic

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from policy.fasteners import FastenerPolicy
from policy.release_model import ReleaseModel


def run_episode(engine, policy, seed, cap):
    from rc_engine.schema import JointDelta, _jpeg_b64, encode_obs, encode_proprio

    engine.render = True
    raw = engine.reset(seed)
    obs = encode_obs(engine.spec, 0, raw, 90)
    obs["episode_id"] = f"fixture-probe-{seed}"
    engine.render = False
    scores = {}
    calls_seconds = 0.
    for step in range(cap):
        if step and policy.needs_camera_refresh():
            for name in obs["images"]:
                frame = engine._grab(engine.data, name, (640, 360))
                obs["images"][name] = _jpeg_b64(frame, 90)
        started = monotonic()
        response = policy.act(obs)
        calls_seconds += monotonic() - started
        result = engine.step(JointDelta(tuple(response["values"]), response["gripper"]))
        for name, count in result.limits["speed_scaled"].items():
            scores[name] = scores.get(name, 0) + count
        if result.done:
            break
        obs["step"] = step + 1
        obs["proprio"] = encode_proprio(result.obs)
    goals = {}
    for goal in engine.task.goals:
        measures = engine.goal_measures(goal)
        goals[goal.part] = [
            {"label": m.label, "error": m.err, "tolerance": m.tol}
            for m in measures or ()
        ]
    return {
        "seed": seed, "success": result.success, "score": result.score, "steps": step + 1,
        "limits": result.limits, "clamps": scores, "act_seconds": calls_seconds, "goals": goals,
    }


def main():
    from rc_engine.tasks.tabletop import TabletopEnv

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, required=True)
    parser.add_argument("--cap", type=int, default=1200, choices=range(1, 1201), metavar="1..1200")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--release-model", type=Path, help="evaluate an alternative nut release checkpoint")
    args = parser.parse_args()
    policy = FastenerPolicy()
    policy.load()
    if args.release_model is not None:
        policy.release_model = ReleaseModel.load(args.release_model)
    engine = TabletopEnv("bolt_and_nut_to_fixture")
    results = []
    try:
        for seed in args.seeds:
            result = run_episode(engine, policy, seed, args.cap)
            results.append(result)
            outcome = "complete" if result["success"] else "incomplete"
            print(f"Seed {seed}  {result['score']:.2f}  {outcome}  {result['steps']} steps", flush=True)
    finally:
        engine.close()
    completed = sum(result["success"] for result in results)
    mean = sum(result["score"] for result in results) / len(results)
    print(f"{completed}/{len(results)} completed with a {mean:.2f} fixture mean")
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps({"mean": mean, "completed": completed, "results": results}, indent=2))


if __name__ == "__main__":
    main()
