"""Export paired start and settled goal images from the Reality Check simulator."""

import argparse
from base64 import b64decode
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

SEEDS = {
    "train": range(1400, 1406),
    "validation": range(2400, 2404),
    "test": range(3400, 3405),
}
VALIDATION_TASKS = {
    "lang_short_only", "lang_long_only", "lang_cover_narrow", "lang_cover_wide",
    "bore_before_tray", "tray_before_bore",
}
PROFILE = "public"
JPEG_QUALITY = 90


def select_tasks(requested=""):
    from scripts.composition_cases import FAMILIES
    from scripts.goal_dataset_cases import EXTRA_CASES

    tasks = [
        ("validation" if spec["task_id"] in VALIDATION_TASKS else "train", family, spec)
        for family, cases in FAMILIES.items() for spec in cases()
    ] + list(EXTRA_CASES)
    ids = {spec["task_id"] for _, _, spec in tasks}
    if len(ids) != len(tasks):
        raise ValueError("duplicate task ID")
    if requested:
        selected = set(requested.split(","))
        if not selected <= ids:
            raise ValueError(f"unknown task IDs: {sorted(selected - ids)}")
        tasks = [item for item in tasks if item[2]["task_id"] in selected]
    return tasks


def part_labels(env, data):
    return {
        part.name: {
            "kit_id": part.part.part_id,
            "xyz_m": data.xpos[env.part_body[part.name]].tolist(),
            "quaternion_wxyz": data.xquat[env.part_body[part.name]].tolist(),
        }
        for part in env.task.parts
    }


def inspect_goal(env):
    initial = env.evaluate()
    if initial.goals_met or not initial.decoys_clear:
        raise ValueError(f"unexpected start state: {initial.goals_met} goals met, {initial.violations}")
    live = env.data
    try:
        env.data = env._goal_data
        final = env.evaluate()
    finally:
        env.data = live
    if final.goals_met != len(env.task.goals) or not final.decoys_clear:
        goals = [asdict(goal) for goal in final.goals if not goal.met]
        raise ValueError(f"invalid settled goal: {goals}, {final.violations}")
    return {"start_goals_met": initial.goals_met, "goal_goals_met": final.goals_met,
            "goal_decoys_clear": final.decoys_clear}


def render_example(env, task_id, split, family, seed):
    from PIL import Image
    from rc_engine.schema import encode_obs

    raw = env.reset(seed, {"profile": PROFILE})
    row_id = f"{task_id}-{seed}"
    verification = inspect_goal(env)
    obs = encode_obs(env.spec, 0, raw, JPEG_QUALITY)
    frames = {}
    images = {}
    for stage, source in (("start", obs["images"]), ("goal", obs["goal"])):
        images[stage] = {}
        for camera, encoded in source.items():
            path = f"images/{row_id}/{stage}-{camera}.jpg"
            frames[path] = b64decode(encoded)
            images[stage][camera] = path

    # The inspection views use the same camera pose in both scenes and stay outside the policy inputs.
    env.set_orbit(290, 77)
    env._free_cam.lookat[:] = [.65, -.15, .03]
    env._free_cam.distance = .80
    inspection = {}
    for stage, data in (("start", env.data), ("goal", env._goal_data)):
        path = f"images/{row_id}/{stage}-overview.jpg"
        jpeg = io.BytesIO()
        Image.fromarray(env._grab(data, "orbit")).save(jpeg, "JPEG", quality=JPEG_QUALITY)
        frames[path] = jpeg.getvalue()
        inspection[stage] = path

    goal_metadata = env.spec.episode_goal.metadata(JPEG_QUALITY)
    row = {
        "id": row_id, "task_id": task_id, "split": split, "family": family,
        "seed": seed, "profile": PROFILE, "instruction": obs["instruction"],
        "observation_schema_version": obs["schema_version"], "proprio": obs["proprio"],
        "images": images, "inspection": inspection,
        "initial_state_sha256": env.state_hash(), "goal_capture": goal_metadata,
        "room": env._room_switch.shown, "clutter_count": len(env.active_clutter),
        "oracle": {
            "placements": [asdict(goal) for goal in env.task.goals], "ordered": env.task.ordered,
            "decoys": [asdict(decoy) for decoy in env.task.decoys],
            "start_parts": part_labels(env, env.data), "goal_parts": part_labels(env, env._goal_data),
            "verification": verification,
        },
    }
    return row, frames


def render_task(task, seed_limit=None):
    from rc_engine.tasks.tabletop import TableTask, TabletopEnv

    split, family, spec = task
    task_id = spec["task_id"]
    env = TabletopEnv(TableTask.from_json(spec))
    try:
        results = []
        for seed in SEEDS[split][:seed_limit]:
            try:
                results.append(render_example(env, task_id, split, family, seed))
            except Exception as exc:
                raise RuntimeError(f"{task_id}, {split} seed {seed}: {exc}") from exc
        return results
    finally:
        env.close()


def write_dataset(destination, tasks, batches, *, renderer, mujoco_version, seed_limit=None):
    destination = destination.resolve()
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent, prefix=".rendering-") as temp:
        stage = Path(temp) / "dataset"
        stage.mkdir()
        rows = []
        for batch in batches:
            for row, frames in batch:
                for name, contents in frames.items():
                    path = stage / name
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(contents)
                rows.append(row)
            print(f"Saved {len(rows)} examples to staging", flush=True)

        ordered_tasks = {spec["task_id"]: index for index, (_, _, spec) in enumerate(tasks)}
        rows.sort(key=lambda row: (ordered_tasks[row["task_id"]], row["seed"]))
        expected = [(spec["task_id"], seed) for split, _, spec in tasks for seed in SEEDS[split][:seed_limit]]
        if [(row["task_id"], row["seed"]) for row in rows] != expected:
            raise ValueError("rendered examples differ from requested task and seed pairs")
        with (stage / "dataset.jsonl").open("w", encoding="utf-8") as out:
            for row in rows:
                print(json.dumps(row, ensure_ascii=False), file=out)
        task_specs = [{"split": split, "family": family, "spec": spec} for split, family, spec in tasks]
        (stage / "tasks.json").write_text(json.dumps(task_specs, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        provenance = (ROOT / "reality-check-practice" / "PUBLISHED_FROM").read_text().strip()
        metadata = {
            "format_version": 1,
            "engine_source_revision": provenance, "mujoco_version": mujoco_version,
            "renderer": renderer, "profile": PROFILE, "jpeg_quality": JPEG_QUALITY,
            "goal_source": "settled_same_episode_simulator_reference", "trajectory_labels": False,
            "task_count": len(tasks), "example_count": len(rows),
            "tasks_by_split": dict(Counter(split for split, _, _ in tasks)),
            "examples_by_split": dict(Counter(row["split"] for row in rows)),
            "seeds_by_split": {split: sorted({row["seed"] for row in rows if row["split"] == split})
                               for split in SEEDS},
            "dataset_jsonl_sha256": sha256((stage / "dataset.jsonl").read_bytes()).hexdigest(),
            "tasks_json_sha256": sha256((stage / "tasks.json").read_bytes()).hexdigest(),
        }
        (stage / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        stage.rename(destination)
    print(f"Wrote {len(rows)} examples for {len(tasks)} tasks to {destination}", flush=True)


def main():
    import os

    import mujoco

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tasks", default="", help="Comma-separated task IDs. Default is every task.")
    parser.add_argument("--seed-limit", type=int, choices=range(1, 7), help="Limit seeds per task for a smoke test.")
    args = parser.parse_args()
    tasks = select_tasks(args.tasks)
    batches = (render_task(task, args.seed_limit) for task in tasks)
    write_dataset(args.output, tasks, batches, renderer=os.environ.get("MUJOCO_GL", "platform default"),
                  mujoco_version=mujoco.__version__, seed_limit=args.seed_limit)


if __name__ == "__main__":
    main()
