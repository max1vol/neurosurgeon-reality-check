"""Render independent Reality Check tasks on Modal CPU workers."""

from pathlib import Path
import sys

import modal


ROOT = Path(__file__).resolve().parents[1]
REMOTE = "/root/goal-dataset"
MUJOCO_VERSION = "4.0.1"
app = modal.App("reality-check-goal-dataset")
image = (
    modal.Image.from_registry("debian:bookworm-slim", add_python="3.12")
    .apt_install("libosmesa6", "libgl1", "libegl1", "libgomp1")
    .pip_install(f"mujoco=={MUJOCO_VERSION}", "numpy==2.4.6", "Pillow==13.0.0", "PyOpenGL==3.1.10")
    .env({"PYTHONPATH": REMOTE, "MUJOCO_GL": "osmesa", "PYOPENGL_PLATFORM": "osmesa",
          "LP_NUM_THREADS": "2", "OMP_NUM_THREADS": "1"})
    .add_local_dir(ROOT / "reality-check-practice" / "engine" / "rc_engine", f"{REMOTE}/rc_engine",
                   ignore=["**/__pycache__/**"])
    .add_local_file(ROOT / "scripts" / "generate_goal_dataset.py", f"{REMOTE}/scripts/generate_goal_dataset.py")
)


@app.function(image=image, cpu=2, memory=2048, timeout=300, max_containers=10, retries=1)
def render_task(task, seed_limit):
    from scripts.generate_goal_dataset import render_task

    return render_task(task, seed_limit)


@app.local_entrypoint()
def main(output: str = ".practice/goal-dataset-v1", tasks: str = "", seed_limit: int = 0):
    sys.path.insert(0, str(ROOT))
    from scripts.generate_goal_dataset import select_tasks, write_dataset

    if not 0 <= seed_limit <= 6:
        raise ValueError("seed_limit must be 0 for every seed or between 1 and 6")
    limit = seed_limit or None
    selection = select_tasks(tasks)
    batches = render_task.starmap(((task, limit) for task in selection), order_outputs=False)
    write_dataset(Path(output), selection, batches, renderer="Modal Linux OSMesa",
                  mujoco_version=MUJOCO_VERSION, seed_limit=limit)
