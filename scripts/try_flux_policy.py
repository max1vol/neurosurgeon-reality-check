"""Compare the composed motion skills and the UR12e FLUX controller on matched MuJoCo episodes."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import monotonic

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.composition_cases import FAMILIES


ACT_BUDGET = 90.0
CONTROLS = ("bolt_to_tray", "bolt_and_nut_to_fixture")


class PlannerReplay:
    """Replay a measured VLM answer only when both passes give it identical inputs."""

    def __init__(self, planner):
        self.planner = planner
        self.answers = {}
        self.replayed_calls = 0
        self.replayed_seconds = 0.0

    @staticmethod
    def key(request, image):
        return request, image.mode, image.size, sha256(image.tobytes()).digest()

    def record(self, request, image):
        key = self.key(request, image)
        started = monotonic()
        answer = self.planner(request, image)
        self.answers[key] = (answer, monotonic() - started)
        return answer

    def replay(self, request, image):
        answer = self.answers.get(self.key(request, image))
        if answer is None:
            return self.planner(request, image)
        response, seconds = answer
        self.replayed_calls += 1
        self.replayed_seconds += seconds
        return response


def digest_views(images):
    return sha256(json.dumps(images, sort_keys=True).encode()).hexdigest()


def grounded_plans(trace):
    plans = []
    for plan in trace.get("plans", ()):
        centers = plan.get("centers", {})
        steps = []
        for step in plan.get("steps", ()):
            part = tuple(round(value, 3) for value in centers[step["part"]])
            support = tuple(round(value, 3) for value in centers.get(step["on"], ()))
            steps.append((part, step["seat"], support, step["pose"]))
        if steps:
            plans.append(tuple(steps))
    return plans


def play(engine, policy, seed, profile, max_steps, anonymous, replay=None):
    from rc_engine.schema import GOAL_HEIGHT, GOAL_WIDTH, JointDelta, _jpeg_b64, encode_obs, encode_proprio
    from rc_runner.motion import MotionViolation, add_clamps, add_speed_scaled, clamp_action, hold_action
    from scripts.try_composed_policy import matched_plan

    engine.render = True
    raw = engine.reset(seed, {"profile": profile})
    obs = encode_obs(engine.spec, 0, raw, 90)
    episode_key = repr((engine.task.task_id, seed, profile)).encode()
    obs["episode_id"] = sha256(episode_key).hexdigest()[:24]
    if anonymous:
        obs["task_id"] = "1"
    initial = {part.name: engine.part_pose(part.name)[0] for part in engine.task.parts}
    peak_target_rise = dict.fromkeys((goal.part for goal in engine.task.goals), 0.0)
    start = {
        "initial_state": engine.state_hash(),
        "initial_images": digest_views(obs["images"]),
        "goal_images": digest_views(obs["goal"]),
        "instruction": obs["instruction"],
    }

    engine.render = False
    actual_times = []
    charged_times = []
    charged_seconds = 0.0
    gripper = 1.0
    clamps = {}
    held = Counter()
    controller_steps = 0
    result = None
    end_reason = "step_limit"
    policy_error = None
    while engine.step_count < max_steps:
        step = engine.step_count
        if step and policy.needs_camera_refresh():
            images = {name: _jpeg_b64(engine._grab(engine.data, name, (GOAL_WIDTH, GOAL_HEIGHT)), 90)
                      for name in obs["images"]}
            obs = {**obs, "images": images}
        replayed_before = 0.0 if replay is None else replay.replayed_seconds
        previous_decisions = len(getattr(policy, "trace", {}).get("controller", ())) if step else 0
        started = monotonic()
        try:
            response = policy.act(obs)
        except Exception as exc:
            policy_error = f"{type(exc).__name__}: {exc}"
        actual_times.append(monotonic() - started)
        replayed_after = 0.0 if replay is None else replay.replayed_seconds
        charged_times.append(actual_times[-1] + replayed_after - replayed_before)
        charged_seconds += charged_times[-1]
        if charged_seconds >= ACT_BUDGET:
            end_reason = "act_budget_exceeded"
            break
        if policy_error is not None:
            end_reason = "policy_error"
            break

        decisions = getattr(policy, "trace", {}).get("controller", ())[previous_decisions:]
        used_controller = any(decision["status"] == "applied" for decision in decisions)
        hits = []
        try:
            safe, _, _ = clamp_action(response, engine.target.tolist(), hits=hits)
        except MotionViolation as exc:
            held[exc.reason] += 1
            safe, hits = hold_action(gripper), [[]]
            used_controller = False
        actions = safe["actions"] if safe["type"] == "action_chunk" else [safe]
        remaining = max_steps - step
        for action, action_hits in zip(actions[:remaining], hits):
            gripper = action["gripper"]
            result = engine.step(JointDelta(tuple(action["values"]), gripper))
            controller_steps += used_controller
            for part in peak_target_rise:
                rise = engine.part_pose(part)[0][2] - initial[part][2]
                peak_target_rise[part] = max(peak_target_rise[part], rise)
            add_clamps(clamps, action_hits)
            add_speed_scaled(clamps, result.limits)
            if result.done:
                break
        if result.done:
            if result.limits.get("protective_stop"):
                end_reason = "protective_stop"
            elif result.success:
                end_reason = "success"
            break
        obs = {**obs, "step": engine.step_count, "proprio": encode_proprio(result.obs)}

    evaluation = engine.evaluate()
    if result is None:
        result = engine._result(raw, False, evaluation)
    unchanged = set(initial) - {goal.part for goal in engine.task.goals}
    p50, p95 = np.percentile(charged_times, [50, 95])
    trace = getattr(policy, "trace", {"plans": []})
    controller = trace.get("controller", ())
    return {
        "task": engine.task.task_id, "seed": seed, "profile": profile, **start,
        "steps": engine.step_count, "success": result.success, "score": result.score,
        "end_reason": end_reason, "quality": result.quality, "quality_limit": result.quality_limit,
        "goals_met": evaluation.goals_met, "goal_count": len(engine.task.goals),
        "goal_order_met": evaluation.order_ok, "decoys_clear": evaluation.decoys_clear,
        "first_met_steps": list(engine._first_met),
        "peak_target_rise_mm": {name: round(1000 * rise, 1) for name, rise in peak_target_rise.items()},
        "other_part_drift_mm": {name: round(1000 * np.linalg.norm(engine.part_pose(name)[0][:2] - initial[name][:2]), 1)
                                for name in sorted(unchanged)},
        "correct_plan": matched_plan(trace, {name: position[:2] for name, position in initial.items()},
                                     engine.task.goals, engine.task.ordered),
        "trace": trace, "policy_error": policy_error,
        "controller_calls": sum(item["status"] != "tracking_error" for item in controller),
        "controller_steps": controller_steps,
        "controller_seconds": round(sum(decision["seconds"] for decision in controller), 3),
        "clamps": clamps, "held_steps": dict(held),
        "protective_stop": engine.protective_stop, "safety_peaks": dict(engine.safety_peaks),
        "policy_calls": len(actual_times), "in_process_policy_seconds": round(sum(actual_times), 3),
        "charged_policy_seconds": round(charged_seconds, 3),
        "charged_policy_p50_ms": round(1000 * p50, 1), "charged_policy_p95_ms": round(1000 * p95, 1),
        "planner_replayed_calls": 0 if replay is None else replay.replayed_calls,
        "planner_replayed_seconds": 0.0 if replay is None else round(replay.replayed_seconds, 3),
    }


def run_pairs(policies, tasks, entries, profiles, seeds, max_steps, replay_plans, output):
    from rc_engine.tasks.tabletop import TabletopEnv

    originals = {name: policy.complete_plan for name, policy in policies.items()}
    results = {name: [] for name in policies}
    for name, task in tasks.items():
        engine = TabletopEnv(task)
        try:
            for profile in profiles:
                for seed in seeds:
                    replay = PlannerReplay(originals["composed"]) if replay_plans else None
                    rows = []
                    for label, policy in policies.items():
                        uses_replay = replay is not None and label == "flux"
                        if replay is not None:
                            policy.complete_plan = replay.replay if uses_replay else replay.record
                        try:
                            row = play(engine, policy, seed, profile, max_steps, name not in CONTROLS,
                                       replay if uses_replay else None)
                        finally:
                            policy.complete_plan = originals[label]
                        row["policy"] = label
                        row["family"] = entries[name][0] if name in entries else "public_control"
                        rows.append(row)
                    for key in ("initial_state", "initial_images", "goal_images", "instruction"):
                        if len({row[key] for row in rows}) != 1:
                            raise RuntimeError(f"{name}, {profile}, seed {seed}: unmatched {key}")
                    if len(rows) == 2:
                        first, second = (grounded_plans(row["trace"]) for row in rows)
                        for row in rows:
                            row["same_grounded_plan"] = bool(first) and first == second
                    for row in rows:
                        label = row["policy"]
                        results[label].append(row)
                        if output is not None:
                            print(json.dumps(row), file=output, flush=True)
                        print(f"{name:<24} {profile:<7} {seed:>4} {label:<8} "
                              f"{row['goals_met']}/{row['goal_count']} goals, {row['score']:.2f} points, "
                              f"{row['charged_policy_seconds']:.2f}s policy, {row['end_reason']}"
                              + (f", {row['controller_steps']} FLUX steps" if label == "flux" else ""), flush=True)
                        if row["policy_error"]:
                            print(row["policy_error"], file=sys.stderr, flush=True)
        finally:
            engine.close()

    means = {label: float(np.mean([row["score"] for row in rows])) for label, rows in results.items()}
    for label, rows in results.items():
        print(f"{label}: {sum(row['success'] for row in rows)}/{len(rows)} completed, "
              f"{means[label]:.2f} mean points", flush=True)
    if len(results) == 2:
        print(f"Paired mean difference (FLUX minus composed): {means['flux'] - means['composed']:+.2f} points",
              flush=True)
        matched = [b["score"] - a["score"] for a, b in zip(results["composed"], results["flux"], strict=True)
                   if b["same_grounded_plan"]]
        if matched:
            print(f"Same grounded plans: {len(matched)} pairs, {np.mean(matched):+.2f} mean points", flush=True)
        else:
            print("No pairs shared a nonempty grounded plan", flush=True)
    if "flux" in results:
        used = sum(row["controller_steps"] > 0 for row in results["flux"])
        print(f"FLUX commands applied in {used}/{len(results['flux'])} episodes", flush=True)


def main():
    entries = {entry["task_id"]: (family, entry) for family, make in FAMILIES.items() for entry in make()}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", nargs="+", choices=("composed", "flux"), default=["composed", "flux"])
    parser.add_argument("--tasks", nargs="+", choices=(*CONTROLS, *FAMILIES, *entries, "all"), default=["all"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[902])
    parser.add_argument("--profiles", nargs="+", choices=("nominal", "public"), default=["public"])
    parser.add_argument("--max-steps", type=int, choices=range(1, 1201), default=1200, metavar="1..1200")
    parser.add_argument("--output", type=Path, help="write a JSONL row per evaluated episode")
    parser.add_argument("--replay-plans", action="store_true",
                        help="reuse real baseline VLM replies for exact matched inputs and charge their recorded time")
    args = parser.parse_args()
    if args.replay_plans and set(args.policy) != {"composed", "flux"}:
        parser.error("--replay-plans requires both composed and flux policies")

    from rc_engine.tasks.tabletop import TableTask

    tasks = {name: TableTask.from_json(entry) for name, (family, entry) in entries.items()
             if "all" in args.tasks or family in args.tasks or name in args.tasks}
    tasks.update({name: name for name in CONTROLS if name in args.tasks})
    policies = {}
    planner = None
    if "composed" in args.policy:
        from policy.composed import ComposedFastenerPolicy

        policies["composed"] = ComposedFastenerPolicy()
        policies["composed"].load()
        planner = policies["composed"].complete_plan
    if "flux" in args.policy:
        from policy.flux_fasteners import FluxFastenerPolicy

        policies["flux"] = FluxFastenerPolicy()
        policies["flux"].load(planner=planner)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x") as output:
            run_pairs(policies, tasks, entries, args.profiles, args.seeds, args.max_steps, args.replay_plans, output)
    else:
        run_pairs(policies, tasks, entries, args.profiles, args.seeds, args.max_steps, args.replay_plans, None)


if __name__ == "__main__":
    main()
