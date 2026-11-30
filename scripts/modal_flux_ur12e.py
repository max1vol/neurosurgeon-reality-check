"""Run the Reality Check FLUX experiment on Modal."""

import os
from pathlib import Path

import modal


ROOT = Path(__file__).resolve().parents[1]
WORK = Path("/root/reality-check")
CACHE = Path("/data")
FLUX_REV = "aea7863fbbbda1e282fa7bde2054e290bf09b3f8"
BASE_REV = "d540a6a8034004c43eb81758d2ca6ab645882126"
DEMO_REV = "39a058fa0a71ab0ae60dbdc14a83bab9e4964551"
PLANNER_REV = "ebb281ec70b05090aa6165b016eac8ec08e71b17"
MOTION_REV = "4babf38f3afc9b2dfe67e5facfe590764a37f76f"

app = modal.App("reality-check-flux-ur12e")
data_app = modal.App("reality-check-flux-data")
train_app = modal.App("reality-check-flux-training")
disk = modal.Volume.from_name("reality-check-flux-ur12e", create_if_missing=True)
model_cache = modal.Volume.from_name("reality-check-composed-model-cache", create_if_missing=True)
MODELS = Path("/model-cache")
TRAIN_GPU = os.environ.get("RC_FLUX_TRAIN_GPU", "H100:4")

python_image = (
    modal.Image.from_registry("debian:bookworm-slim", add_python="3.12")
    .pip_install("huggingface-hub<2")
)
torch_image = python_image.pip_install(
    "torch==2.10.0", "torchvision==0.25.0", index_url="https://download.pytorch.org/whl/cu128"
)
sim_image = torch_image.apt_install("libosmesa6", "libgl1", "libegl1", "libgomp1").pip_install(
    "mujoco==4.0.1", "numpy>=2,<2.3", "scipy", "Pillow", "PyOpenGL",
    "opencv-python-headless==4.12.0.88", "transformers==5.16.1"
)
flux_requirement = f"flux-action[encoders,data] @ git+https://github.com/black-forest-labs/flux-action.git@{FLUX_REV}"
data_image = (
    python_image.apt_install("git", "ffmpeg")
    .pip_install("torch==2.10.0", "torchvision==0.25.0", index_url="https://download.pytorch.org/whl/cpu")
    .pip_install(flux_requirement)
)
cuda_flux_image = sim_image.apt_install("git", "ffmpeg", "build-essential").pip_install(flux_requirement).run_commands(
    "pip install 'natten==0.21.6+torch2100cu128' -f https://whl.natten.org/"
)


def with_sources(image, *, simulation):
    for name in ("policy", "scripts", "rc_sdk") if simulation else ("scripts",):
        image = image.add_local_dir(ROOT / name, str(WORK / name), ignore=["__pycache__"])
    if simulation:
        for name in ("engine", "runner"):
            path = f"reality-check-practice/{name}"
            image = image.add_local_dir(ROOT / path, str(WORK / path), ignore=["__pycache__"])
    return image


@app.function(image=python_image.apt_install("ca-certificates"), volumes={str(MODELS): model_cache},
              cpu=2, timeout=900)
def cache_planner():
    import os

    os.environ["SSL_CERT_FILE"] = "/etc/ssl/certs/ca-certificates.crt"
    from huggingface_hub import snapshot_download

    snapshot_download("Qwen/Qwen3-VL-4B-Instruct", revision=PLANNER_REV, cache_dir=MODELS, token=False,
                      allow_patterns=["*.json", "*.safetensors", "*.jinja", "merges.txt"])
    snapshot_download("max1vol/neurosurgeon-reality-check-a117e07", revision=MOTION_REV,
                      cache_dir=MODELS, token=False, allow_patterns="*.json")
    model_cache.commit()


@data_app.function(image=with_sources(data_image, simulation=False), volumes={str(CACHE): disk},
                   cpu=4, memory=8192, timeout=1800)
def prepare():
    import subprocess

    from huggingface_hub import snapshot_download

    snapshot_download("w3joe/reality-check-dataset", repo_type="dataset", revision=DEMO_REV,
                      allow_patterns=["meta/*", "data/*", "videos/*", "conversion_provenance.json"],
                      local_dir=CACHE / "demos")
    subprocess.run(["python", str(WORK / "scripts/prepare_flux_ur12e.py"), str(CACHE / "demos"),
                    str(CACHE / "ur12e"), "--base", str(CACHE / "base")], check=True)
    disk.commit()


@data_app.local_entrypoint()
def prepare_data():
    prepare.remote()


@train_app.function(image=python_image.apt_install("ca-certificates"), volumes={str(CACHE): disk}, cpu=2, timeout=1800,
                    secrets=[modal.Secret.from_name("huggingface-token")])
def cache_base():
    import os

    os.environ["SSL_CERT_FILE"] = "/etc/ssl/certs/ca-certificates.crt"
    from huggingface_hub import snapshot_download

    token_names = ("HF_TOKEN", "HUGGINGFACE_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HF_ACCESS_TOKEN",
                   "HUGGINGFACEHUB_API_TOKEN", "HUGGINGFACE_HUB_TOKEN", "HUGGING_FACE_TOKEN")
    token = next((os.environ[name] for name in token_names if os.environ.get(name)), None)
    if token is None:
        raise RuntimeError("the Modal huggingface-token secret has no Hugging Face read token")
    snapshot_download("black-forest-labs/flux-3-action-base", revision=BASE_REV, token=token,
                      allow_patterns=["flux-3-action-base.safetensors", "video_vae.safetensors", "text_encoder/*"],
                      local_dir=CACHE / "base")
    disk.commit()


@train_app.function(image=with_sources(cuda_flux_image, simulation=False), volumes={str(CACHE): disk},
                    gpu=TRAIN_GPU, cpu=16, memory=65536, timeout=10800)
def train(steps):
    import json
    import shutil
    import subprocess

    import torch

    source = CACHE / "ur12e"
    output = source / f"train-{steps}"
    export = CACHE / ("export" if steps == 3000 else f"export-step-{steps}")
    if (export / "manifest.json").exists():
        raise FileExistsError("the Modal volume already contains an exported FLUX policy")
    output.mkdir(exist_ok=True)
    ranks = torch.cuda.device_count()
    config = json.loads((source / "train.json").read_text())
    config.update(output_dir=str(output / "run"), steps=steps, frozen_steps=max(1, steps // 15),
                  trunk_warmup_steps=max(1, steps // 5), heads_warmup_steps=max(1, steps // 15),
                  cooldown_start=steps * 8 // 10, cooldown_steps=steps - steps * 8 // 10,
                  checkpoint_every=steps if steps <= 300 else steps // 3, shard_size=ranks)
    config_path = output / "train.json"
    config_path.write_text(json.dumps(config, indent=2) + "\n")
    env = dict(os.environ, HF_HUB_OFFLINE="1", OMP_NUM_THREADS="1")
    print(f"training on {ranks} x {torch.cuda.get_device_name(0)}", flush=True)
    subprocess.run(["torchrun", f"--nproc_per_node={ranks}", "-m", "flux_action.cli", "train",
                    "--config", str(config_path)], check=True, env=env)
    subprocess.run(["flux-action", "export-checkpoint", "--checkpoint", str(output / "run" / f"step-{steps}"),
                    "--output", str(export), "--dtype", "bfloat16"], check=True, env=env)
    shutil.copyfile(source / "captions.json", export / "captions.json")
    disk.commit()


@data_app.function(image=data_image, volumes={str(CACHE): disk}, cpu=4, memory=98304, timeout=1200)
def export_checkpoint(total_steps, checkpoint_step):
    import shutil
    import subprocess

    disk.reload()
    source = CACHE / "ur12e"
    checkpoint = source / f"train-{total_steps}" / "run" / f"step-{checkpoint_step}"
    export = CACHE / f"export-step-{checkpoint_step}"
    if not (checkpoint / "COMPLETE").is_file():
        raise FileNotFoundError(f"no complete FLUX checkpoint at step {checkpoint_step}")
    subprocess.run(["flux-action", "export-checkpoint", "--checkpoint", str(checkpoint),
                    "--output", str(export), "--dtype", "bfloat16"], check=True)
    shutil.copyfile(source / "captions.json", export / "captions.json")
    disk.commit()


@data_app.local_entrypoint()
def export_intermediate(checkpoint_step: int, total_steps: int = 3000):
    export_checkpoint.remote(total_steps, checkpoint_step)


@data_app.function(image=data_image, volumes={str(CACHE): disk}, cpu=4, memory=98304, timeout=1200)
def recover_model(total_steps, checkpoint_step, reference_steps):
    import json
    import shutil
    from tempfile import TemporaryDirectory

    import torch
    import torch.distributed.checkpoint as dcp
    from flux_action.config import PolicyConfig
    from flux_action.models.transformer import JointSingleSeqParams
    from flux_action.models.wiring import action_dit_params, build_action_dit, restrict_content_streams
    from flux_action.policy import write_policy_export

    disk.reload()
    source = CACHE / "ur12e"
    target_run = source / f"train-{total_steps}"
    reference_run = source / f"train-{reference_steps}"
    checkpoint = target_run / "run" / f"step-{checkpoint_step}" / "model"
    export = CACHE / f"export-step-{checkpoint_step}"
    reference = CACHE / f"export-step-{reference_steps}"
    if not (checkpoint / ".metadata").is_file() or export.exists():
        raise ValueError("recovery needs a complete model shard index and an unused export path")
    trained, known = (json.loads((run / "train.json").read_text()) for run in (target_run, reference_run))
    common = ("policy", "seed", "index_dir", "source_root", "param_dtype")
    if any(trained.get(key) != known.get(key) for key in common):
        raise ValueError("model and reference runs need identical policy and data configuration")
    config = PolicyConfig(**json.loads((reference / "config.json").read_text()))
    params = action_dit_params(
        restrict_content_streams(JointSingleSeqParams(**config.dit_config), config.content_streams),
        config.action_modality, config.action_dim, attn_mode=config.attn_mode,
        conditioning_channels=config.conditioning_channels,
    )
    dit = build_action_dit(params, None, modality=config.action_modality,
                           dtype=getattr(torch, trained.get("param_dtype", "float32")))
    tensors = {f"dit.{key}": value for key, value in dit.state_dict().items()}
    dcp.load({"model": tensors}, checkpoint_id=str(checkpoint))
    tensors = {key: value.bfloat16() if value.is_floating_point() else value for key, value in tensors.items()}
    with TemporaryDirectory() as staging:
        write_policy_export(staging, config, tensors, weight_profile="model")
        shutil.copyfile(source / "captions.json", Path(staging) / "captions.json")
        Path(staging, "recovery.json").write_text(json.dumps({
            "checkpoint": str(checkpoint), "step": checkpoint_step, "config_from": str(reference),
        }) + "\n")
        shutil.copytree(staging, export)
    disk.commit()


@data_app.local_entrypoint()
def recover_inference_export(checkpoint_step: int, total_steps: int = 3000, reference_steps: int = 250):
    recover_model.remote(total_steps, checkpoint_step, reference_steps)


def evaluate(tasks, seed, paired, checkpoint_step=0, target_mode="absolute"):
    import json
    import os
    import subprocess
    import tempfile

    model_cache.reload()
    engine = WORK / "reality-check-practice"
    planner = MODELS / "models--Qwen--Qwen3-VL-4B-Instruct" / "snapshots" / PLANNER_REV
    motion = MODELS / "models--max1vol--neurosurgeon-reality-check-a117e07" / "snapshots" / MOTION_REV
    export = CACHE / (f"export-step-{checkpoint_step}" if checkpoint_step else "export")
    env = dict(os.environ, HF_HUB_OFFLINE="1", MUJOCO_GL="osmesa", OPENBLAS_NUM_THREADS="1",
               PYOPENGL_PLATFORM="osmesa", LP_NUM_THREADS="2", RC_PLANNER_BACKEND="transformers",
               OMP_NUM_THREADS="1", RC_RENDER_OFFSAMPLES="0", RC_WEIGHTS_DIR=str(motion),
               RC_PLANNER_WEIGHTS=str(planner), RC_FLUX_WEIGHTS=str(export),
               RC_FLUX_ENCODERS=str(CACHE / "base"), RC_FLUX_TARGET_MODE=target_mode,
               PYTHONPATH=":".join(map(str, (WORK / "rc_sdk", engine / "engine", engine / "runner"))))
    with tempfile.TemporaryDirectory() as folder:
        output = Path(folder) / "episodes.jsonl"
        subprocess.run(["python", str(WORK / "scripts/try_flux_policy.py"), "--policy", "composed",
                        *(["flux", "--replay-plans"] if paired else []), "--tasks", *tasks.split(),
                        "--seeds", str(seed), "--output", str(output)], check=True, env=env)
        rows = [json.loads(line) for line in output.read_text().splitlines()]
        for row in rows:
            row.update(planner_revision=PLANNER_REV, motion_revision=MOTION_REV)
            if row["policy"] == "flux":
                row.update(flux_base_revision=BASE_REV, flux_training_updates=checkpoint_step or 3000,
                           flux_target_mode=target_mode)
        return "".join(json.dumps(row) + "\n" for row in rows)


@app.function(image=with_sources(sim_image, simulation=True), volumes={str(MODELS): model_cache},
              gpu="L4", cpu=4, memory=12288, timeout=1800)
def baseline(tasks, seed):
    return evaluate(tasks, seed, False)


@train_app.function(image=with_sources(cuda_flux_image, simulation=True),
                    volumes={str(CACHE): disk, str(MODELS): model_cache},
                    gpu=["H200", "B200", "H100"], cpu=4, memory=49152, timeout=1800)
def comparison(tasks, seed, checkpoint_step, target_mode):
    disk.reload()
    return evaluate(tasks, seed, True, checkpoint_step, target_mode)


def run_batches(job, seed, output, tasks, *parameters):
    import sys

    sys.path.insert(0, str(ROOT))
    from scripts.composition_cases import FAMILIES

    controls = ["bolt_to_tray", "bolt_and_nut_to_fixture"]
    names = [case["task_id"] for family in FAMILIES.values() for case in family()]
    selected = names + controls if tasks == "all" else tasks.split()
    unknown = set(selected) - set(names + controls)
    if not selected or unknown:
        raise ValueError(f"choose named cases or all; unknown cases: {sorted(unknown)}")
    batches = [" ".join(selected[start:start + 3]) for start in range(0, len(selected), 3)]
    results = job.starmap([(batch, seed, *parameters) for batch in batches], order_outputs=False)
    if output:
        with Path(output).open("x") as handle:
            for rows in results:
                handle.write(rows)
                handle.flush()
    else:
        for rows in results:
            print(rows, end="")


@app.local_entrypoint()
def run_baseline(seed: int = 902, output: str = "", tasks: str = "all"):
    cache_planner.remote()
    run_batches(baseline, seed, output, tasks)


@train_app.local_entrypoint()
def run_comparison(seed: int = 902, output: str = "", tasks: str = "all", checkpoint_step: int = 0,
                   target_mode: str = "absolute"):
    if target_mode not in {"absolute", "relative"}:
        raise ValueError("target mode must be absolute or relative")
    run_batches(comparison, seed, output, tasks, checkpoint_step, target_mode)


@train_app.local_entrypoint()
def run_training(steps: int = 3000):
    if steps < 10:
        raise ValueError("steps must be at least 10")
    cache_base.remote()
    train.remote(steps)
