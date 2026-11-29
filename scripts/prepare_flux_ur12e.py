"""Index the Reality Check human demos and configure a fresh FLUX UR12e head.

Run in the pinned FLUX Action environment with its data dependencies. Fetch the
public dataset at DATASET_REVISION with `hf download --repo-type dataset`, using
`--include 'meta/*' 'data/*' 'videos/*' conversion_provenance.json`. The raw
recordings are unnecessary. Keep the dataset root unchanged during training.
"""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path


DATASET = "w3joe/reality-check-dataset"
DATASET_REVISION = "39a058fa0a71ab0ae60dbdc14a83bab9e4964551"
FLUX_REVISION = "aea7863fbbbda1e282fa7bde2054e290bf09b3f8"
CAMERAS = {name: f"observation.images.{name}" for name in ("wrist", "left", "right")}
CHANNELS = [
    "shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint", "wrist_1_joint",
    "wrist_2_joint", "wrist_3_joint", "gripper_opening",
]
SKILLS = {"bolt_to_tray", "nut_to_fixture", "bolt_to_fixture"}
CHUNK_SIZE = 32
FPS = 20


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, values):
    path.write_text(json.dumps(values, indent=2) + "\n")


def select_demonstrations(source, manifest, indexer, seed):
    if (
        manifest["robot_type"] != "ur12e_robotiq_2f140"
        or manifest["codebase_version"] != "v3.0"
        or manifest["fps"] != FPS
        or manifest["state_names"] != CHANNELS
        or manifest["action_names"] != CHANNELS
        or any(hw != [360, 640] for hw in manifest["camera_hw"].values())
    ):
        raise ValueError("Expected Reality Check v3.0 UR12e states, actions and three 20 Hz cameras")

    task_ids = read_json(source / "meta/task_ids.json")
    task_captions = indexer.load_tasks(source, 3)
    captions = {skill: task_captions[int(index)] for index, skill in task_ids.items()}
    if captions.keys() != SKILLS or len(set(captions.values())) != len(SKILLS):
        raise ValueError("Expected three distinct public fastener skill captions")

    provenance = read_json(source / "conversion_provenance.json")
    by_id = {int(row["episode_index"]): row for row in provenance}
    if len(by_id) != len(provenance) or len(by_id) != manifest["counts"]["listed"]:
        raise ValueError("Episode provenance does not match the dataset")
    # The dataset publisher's loader example identifies human demonstrations by
    # `source_kind == "json"`. Other entries are policy rollouts.
    human = {idx: row for idx, row in by_id.items() if row["source_kind"] == "json"}
    by_skill = defaultdict(list)
    for episode in manifest["episodes"]:
        demo = human.get(episode["episode_index"])
        if demo is None:
            continue
        skill = demo["task_id"]
        if episode["caption"] != captions[skill] or episode["n_frames"] != demo["frames"]:
            raise ValueError(f"{episode['episode_id']} does not match its published provenance")
        by_skill[skill].append(episode)

    selected = []
    for skill in sorted(SKILLS):
        episodes = sorted(by_skill[skill], key=lambda row: hashlib.sha256(
            f"{seed}:{skill}:{row['episode_index']}".encode()
        ).digest())
        if len(episodes) < 2:
            raise ValueError(f"Need at least two eligible human demonstrations for {skill}")
        for idx, episode in enumerate(episodes):
            episode["split"] = "val" if idx < max(1, round(len(episodes) / 5)) else "train"
        selected.extend(episodes)

    manifest["episodes"] = sorted(selected, key=lambda episode: episode["episode_index"])
    files = {
        name
        for episode in selected
        for name in (episode["data_file"], *(view["file"] for view in episode["videos"].values()))
    }
    manifest["files"] = {name: manifest["files"][name] for name in sorted(files)}
    manifest["counts"]["human_demos"] = len(human)
    return captions


def make_config(source, output, base, steps, seed):
    return {
        "source_root": str(source),
        "index_dir": str(output / "index"),
        "output_dir": str(output / "run"),
        "policy": {
            "action_modality": "action_prediction_ur12e",
            "action_dim": len(CHANNELS),
            "action_parameterization": "absolute",
            "gripper_flip_dims": [],
            "camera_layout": "droid",
            "camera_keys": [f"images.{camera}" for camera in CAMERAS],
            "chunk_size": CHUNK_SIZE,
            "n_action_steps": 16,
            "fps": FPS,
            "trunk_weights": str(base / "flux-3-action-base.safetensors"),
            "video_vae_id": str(base / "video_vae.safetensors"),
            "text_encoder_id": str(base / "text_encoder"),
            "vae_batch_windows": 1,
            "optimizer_lr": 5e-5,
            "sampler": "cosmos_unipc",
            "num_inference_steps": 4,
            "sampler_shift": 5.0,
            "guidance_scale": 4.0,
            "guidance_scale_action": 1.0,
        },
        "steps": steps,
        "frozen_steps": max(1, steps // 15),
        "trunk_warmup_steps": max(1, steps // 5),
        "heads_warmup_steps": max(1, steps // 15),
        "cooldown_start": steps * 8 // 10,
        "cooldown_steps": steps - steps * 8 // 10,
        "seed": seed,
        "reseed_on_resume": False,
        "visits_per_epoch": 4,
        "windows_per_rank": 1,
        "num_workers": 1,
        "decoder": "ffmpeg",
        "checkpoint_every": max(1, steps // 3),
        "keep_checkpoints": 1,
    }


def prepare(source, output, base, steps, seed):
    from flux_action.data.lerobot import index as indexer

    manifest = indexer.build_manifest(
        source, CAMERAS, chunk_size=CHUNK_SIZE, dataset_id=DATASET, revision=DATASET_REVISION,
    )
    captions = select_demonstrations(source, manifest, indexer, seed)
    missing = [name for name, metadata in manifest["files"].items() if not metadata["bytes"]]
    if missing:
        raise ValueError(f"Missing dataset shards: {', '.join(missing)}")

    destination = output / "index"
    rows_path = destination / indexer.ROWS_FILENAME
    rows_result = indexer.build_rows(source, manifest, rows_path)
    if rows_result["rejected"]:
        raise ValueError(f"Invalid demonstration rows: {rows_result['rejected']}")
    train = [episode for episode in manifest["episodes"] if episode["split"] == "train"]
    rows = indexer.open_rows(rows_path, manifest["total_frames"], manifest["rows"]["width"])
    statistics = indexer.build_statistics({**manifest, "episodes": train}, rows, action_parameterization="absolute")
    indexer.write_statistics(statistics, destination / indexer.STATISTICS_FILENAME)
    indexer.write_manifest(manifest, destination / "manifest.json")
    write_json(output / "captions.json", captions)
    write_json(output / "train.json", make_config(source, output, base, steps, seed))
    return manifest["counts"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help=f"Local {DATASET} snapshot at {DATASET_REVISION}")
    parser.add_argument("output", type=Path, help="Directory for the FLUX training index and configuration")
    parser.add_argument("--base", required=True, type=Path, help="Local FLUX 3 Action base and encoder directory")
    parser.add_argument("--steps", default=3000, type=int)
    parser.add_argument("--seed", default=42, type=int)
    args = parser.parse_args()
    if args.steps < 10:
        parser.error("--steps must be at least 10")
    try:
        counts = prepare(args.dataset.resolve(), args.output.resolve(), args.base.resolve(), args.steps, args.seed)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    print(json.dumps(counts, indent=2))


if __name__ == "__main__":
    main()
