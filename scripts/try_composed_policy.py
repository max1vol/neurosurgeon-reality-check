"""Exercise the schema-v3 policies on native MuJoCo scenes."""
import argparse
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import monotonic

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from policy.composed import ComposedFastenerPolicy
from policy.fasteners import FastenerPolicy
from scripts.composition_cases import FAMILIES


CONTROLS = ("bolt_to_tray", "bolt_and_nut_to_fixture")


def matched_plan(trace, initial_centers, goals, ordered):
    plans = [plan for plan in trace["plans"] if "steps" in plan]
    if not plans:
        return False
    plan = plans[0]

    def identify(mark):
        if not mark:
            return ""
        center = np.asarray(plan["centers"][mark])
        distance, name = min((np.linalg.norm(center[:2] - xy), name) for name, xy in initial_centers.items())
        return name if distance < .060 else "unmatched"

    predicted = [(identify(step["part"]), step["seat"], identify(step["on"]), step["pose"]) for step in plan["steps"]]
    intended = [(goal.part, goal.seat, goal.on, goal.pose) for goal in goals]
    return predicted == intended if ordered else sorted(predicted) == sorted(intended)


def play(engine, policy, seed, profile, max_steps, anon_id, act_budget=90.):
    from rc_engine.schema import JointDelta, _jpeg_b64, encode_obs, encode_proprio

    engine.render = True
    raw = engine.reset(seed, {"profile": profile})
    obs = encode_obs(engine.spec, 0, raw, 90)
    obs["episode_id"] = f"{engine.task.task_id}-{seed}-{profile}"
    if anon_id:
        obs["task_id"] = "1"
    initial = {part.name: engine.part_pose(part.name)[0][:2] for part in engine.task.parts}
    unchanged = set(initial) - {goal.part for goal in engine.task.goals}
    state_hash = engine.state_hash()
    goal_hash = sha256("".join(obs["goal"].values()).encode()).hexdigest()

    engine.render = False
    policy_seconds = 0.
    budget_exceeded = False
    clamps = {"tcp_speed": 0, "elbow_speed": 0, "joint_clamp": 0}
    for step in range(max_steps):
        if step and policy.needs_camera_refresh():
            for name in obs["images"]:
                obs["images"][name] = _jpeg_b64(engine._grab(engine.data, name, (640, 360)), 90)
        started = monotonic()
        action = policy.act(obs)
        policy_seconds += monotonic() - started
        if act_budget and policy_seconds > act_budget:
            budget_exceeded = True
            result = engine._result(raw, False, engine.evaluate())
            result.limits = {}
            break
        result = engine.step(JointDelta(tuple(action["values"]), action["gripper"]))
        for name, count in result.limits["speed_scaled"].items():
            clamps[name] += count
        if result.done:
            break
        obs["step"] = step + 1
        obs["proprio"] = encode_proprio(result.obs)

    evaluation = engine.evaluate()
    row = {"task": engine.task.task_id, "instruction": obs["instruction"], "seed": seed, "profile": profile,
           "initial_state": state_hash, "goal_images": goal_hash, "steps": engine.step_count,
           "success": result.success, "score": result.score, "policy_seconds": round(policy_seconds, 3),
           "budget_exceeded": budget_exceeded, "within_90s": policy_seconds <= 90.,
           "protective_stop": result.limits.get("protective_stop"), "clamps": clamps,
           "goal_order_met": evaluation.order_ok, "goals_met": evaluation.goals_met,
           "goal_count": len(engine.task.goals),
           "first_met_steps": list(engine._first_met),
           "targets": [asdict(goal) for goal in engine.task.goals],
           "measurements": {goal.part: [asdict(m) for m in engine.goal_measures(goal) or ()]
                            for goal in engine.task.goals},
           "other_part_drift_mm": {name: round(1000 * np.linalg.norm(engine.part_pose(name)[0][:2] - initial[name]), 1)
                                   for name in sorted(unchanged)}}
    if isinstance(policy, ComposedFastenerPolicy):
        row["correct_plan"] = matched_plan(policy.trace, initial, engine.task.goals, engine.task.ordered)
        row["planner"] = policy.trace
    return row


def main():
    from rc_engine.tasks.tabletop import TableTask, TabletopEnv

    entries = {entry["task_id"]: (family, entry) for family, make in FAMILIES.items() for entry in make()}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", nargs="+", choices=("composed", "current"), default=["composed"])
    parser.add_argument("--tasks", nargs="+", choices=(*CONTROLS, *FAMILIES, *entries, "all"), default=["all"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[902])
    parser.add_argument("--profiles", nargs="+", choices=("nominal", "public"), default=["public"])
    parser.add_argument("--max-steps", type=int, choices=range(1, 1201), default=1200, metavar="1..1200")
    parser.add_argument("--act-budget", type=float, default=90., help="policy seconds per episode, 0 for untimed diagnostics")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not np.isfinite(args.act_budget) or args.act_budget < 0.:
        parser.error("--act-budget must be finite and nonnegative")

    selected = [name for name, (family, _) in entries.items()
                if "all" in args.tasks or family in args.tasks or name in args.tasks]
    tasks = {name: TableTask.from_json(entries[name][1]) for name in selected}
    tasks.update({name: name for name in CONTROLS if name in args.tasks})
    classes = {"current": FastenerPolicy, "composed": ComposedFastenerPolicy}
    policies = {name: classes[name]() for name in args.policy}
    for policy in policies.values():
        policy.load()
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)

    for name, task in tasks.items():
        engine = TabletopEnv(task)
        try:
            for profile in args.profiles:
                for seed in args.seeds:
                    for label, policy in policies.items():
                        row = play(engine, policy, seed, profile, args.max_steps, name not in CONTROLS, args.act_budget)
                        row["policy"] = label
                        row["family"] = entries[name][0] if name in entries else "public_control"
                        if args.output:
                            with args.output.open("a") as output:
                                print(json.dumps(row), file=output)
                        print(f"{name:<24} {profile:<7} {seed:>4} {label:<8} "
                              f"{row['goals_met']}/{row['goal_count']} goals, "
                              f"{row['score']:.2f} points, plan={row.get('correct_plan', '-')}, "
                              f"{row['steps']} steps, {row['policy_seconds']:.1f}s policy", flush=True)
        finally:
            engine.close()


if __name__ == "__main__":
    main()
