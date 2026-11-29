"""Run the camera-grounded policy and its baseline on parallel Modal workers."""
from pathlib import Path
import sys

import modal


ROOT = Path(__file__).resolve().parents[1]
REMOTE = "/root/reality-check"
CACHE = "/model-cache"
PLANNER = "Qwen/Qwen3-VL-4B-Instruct"
PLANNER_REVISION = "ebb281ec70b05090aa6165b016eac8ec08e71b17"
MOTION = "max1vol/neurosurgeon-reality-check-a117e07"
MOTION_REVISION = "4babf38f3afc9b2dfe67e5facfe590764a37f76f"
CONTROLS = ("bolt_to_tray", "bolt_and_nut_to_fixture")

app = modal.App("reality-check-composed-policy")
volume = modal.Volume.from_name("reality-check-composed-model-cache", create_if_missing=True)
download_image = (
    modal.Image.from_registry("debian:bookworm-slim", add_python="3.12").pip_install("huggingface-hub<2")
)
torch_image = download_image.pip_install(
    "torch==2.10.0", "torchvision==0.25.0", index_url="https://download.pytorch.org/whl/cu128"
)
image = (
    torch_image.apt_install("libosmesa6", "libgl1", "libegl1", "libgomp1")
    .pip_install("mujoco==4.0.1", "numpy>=2,<2.3", "scipy", "Pillow", "PyOpenGL",
                 "opencv-python-headless==4.12.0.88", "transformers==5.16.1")
    .add_local_dir(ROOT / "policy", f"{REMOTE}/policy", ignore=["**/__pycache__/**", "flux_fasteners.py"])
    .add_local_dir(ROOT / "rc_sdk" / "rc_sdk", f"{REMOTE}/rc_sdk", ignore=["**/__pycache__/**"])
    .add_local_dir(ROOT / "reality-check-practice" / "engine" / "rc_engine", f"{REMOTE}/rc_engine",
                   ignore=["**/__pycache__/**"])
    .add_local_file(ROOT / "scripts" / "try_composed_policy.py", f"{REMOTE}/scripts/try_composed_policy.py")
    .add_local_file(ROOT / "scripts" / "composition_cases.py", f"{REMOTE}/scripts/composition_cases.py")
)


@app.function(image=download_image.apt_install("ca-certificates"), volumes={CACHE: volume}, timeout=600)
def prepare_models():
    import os

    os.environ["SSL_CERT_FILE"] = "/etc/ssl/certs/ca-certificates.crt"
    from huggingface_hub import snapshot_download

    planner = snapshot_download(PLANNER, revision=PLANNER_REVISION, cache_dir=CACHE, token=False,
                                allow_patterns=["*.json", "*.safetensors", "*.jinja", "merges.txt"])
    motion = snapshot_download(MOTION, revision=MOTION_REVISION, cache_dir=CACHE, token=False,
                               allow_patterns=["*.json"])
    volume.commit()
    return planner, motion


def run_shard(tasks, policies, seeds, profiles, models, max_steps, act_budget, threads):
    import json
    import os
    import subprocess
    from tempfile import TemporaryDirectory

    volume.reload()
    planner, motion = models
    env = dict(os.environ, PYTHONPATH=REMOTE, PYTHONUNBUFFERED="1", MUJOCO_GL="osmesa",
               PYOPENGL_PLATFORM="osmesa", LP_NUM_THREADS="2", OMP_NUM_THREADS=str(threads),
               HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", RC_PLANNER_BACKEND="transformers",
               RC_PLANNER_WEIGHTS=planner, RC_WEIGHTS_DIR=motion)
    with TemporaryDirectory(prefix="composed-policy-") as tmp:
        output = Path(tmp) / "results.jsonl"
        subprocess.run([sys.executable, f"{REMOTE}/scripts/try_composed_policy.py",
                        "--tasks", *tasks, "--policy", *policies, "--seeds", *seeds,
                        "--profiles", *profiles, "--max-steps", str(max_steps), "--act-budget", str(act_budget),
                        "--output", str(output)],
                       cwd=REMOTE, env=env, check=True)
        rows = [json.loads(line) for line in output.read_text().splitlines()]
    for row in rows:
        row["motion_revision"] = Path(motion).name
        if row["policy"] == "composed":
            row["planner_model"] = PLANNER
            row["planner_revision"] = Path(planner).name
    return rows


@app.function(image=image, volumes={CACHE: volume}, gpu=["A10G", "L40S", "A100", "L4"], cpu=4,
              memory=16384, timeout=900, max_containers=12)
def evaluate_shard(tasks, policies, seeds, profiles, models, max_steps, act_budget):
    return run_shard(tasks, policies, seeds, profiles, models, max_steps, act_budget, 2)


@app.function(image=image, volumes={CACHE: volume}, cpu=8, memory=16384, timeout=900, max_containers=12)
def evaluate_shard_cpu(tasks, policies, seeds, profiles, models, max_steps, act_budget):
    return run_shard(tasks, policies, seeds, profiles, models, max_steps, act_budget, 8)


@app.local_entrypoint()
def main(tasks: str = "all,bolt_to_tray,bolt_and_nut_to_fixture", policies: str = "current,composed",
         seeds: str = "902,903", profiles: str = "public", workers: int = 8, max_steps: int = 1200,
         output: str = ".practice/composed-modal.jsonl", compute: str = "gpu", act_budget: float = 90.):
    import json

    sys.path.insert(0, str(ROOT))
    from scripts.composition_cases import FAMILIES

    requested = tasks.split(",")
    generated = [entry["task_id"] for family, make in FAMILIES.items() for entry in make()
                 if "all" in requested or family in requested or entry["task_id"] in requested]
    selected = [*generated, *(task for task in CONTROLS if task in requested)]
    if not selected or not 1 <= workers <= 12:
        raise ValueError("provide known tasks and between 1 and 12 workers")
    if compute not in ("gpu", "cpu"):
        raise ValueError("compute must be gpu or cpu")
    destination = Path(output)
    if destination.exists():
        raise FileExistsError(f"choose a new output path for an independent run: {destination}")
    samples, scene_profiles, mode = seeds.split(","), profiles.split(","), policies.split(",")
    models = prepare_models.remote()
    print(f"Model {PLANNER}@{Path(models[0]).name}. Motion checkpoint {Path(models[1]).name}.", flush=True)
    shards = [selected[index::workers] for index in range(workers) if selected[index::workers]]
    arguments = [(shard, mode, samples, scene_profiles, models, max_steps, act_budget) for shard in shards]
    evaluate = evaluate_shard if compute == "gpu" else evaluate_shard_cpu
    print(f"Dispatching {len(shards)} {compute.upper()} shards for {len(selected)} tasks.", flush=True)
    destination.parent.mkdir(parents=True, exist_ok=True)
    failures = []
    with destination.open("x") as handle:
        for result in evaluate.starmap(arguments, order_outputs=False, return_exceptions=True):
            if isinstance(result, Exception):
                failures.append(result)
            else:
                for row in result:
                    print(json.dumps(row), file=handle)
                handle.flush()
    if failures:
        raise RuntimeError(f"{len(failures)} of {len(shards)} workers failed. First error: {failures[0]}")
    print(f"Saved paired results in {destination}")
