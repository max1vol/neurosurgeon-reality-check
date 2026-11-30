# Neurosurgeon Reality Check policy

This schema-v3 policy uses the public UR12e and Robotiq 2F-140 cell. It compares camera images with the supplied goal, fits the visible bolt and nut silhouettes across views, and plans bounded joint deltas. It moves the wrist camera to a survey pose when the parked view lacks enough information.

The fixture controller takes a closer wrist image when an on-edge nut estimate is uncertain. It lays confirmed on-edge nuts flat when there is room beside the fixture, adapting the start of the push to the available clearance. It then takes another camera reading before pickup. The measured gripper opening guides nut alignment before release. When the opening is ambiguous, the policy checks the held nut's wrist-camera silhouette across three contrast levels before adjusting its angle. It aims the wrist camera at uncertain distant bolts before picking them up and narrows the gripper for direct small-bolt pickups near the fixture. The controller can set leaning or distant bolts down for a new approach. After an empty staged grasp late in a run, it lifts and makes one local retry.

For the tray, the controller adjusts bolt release tilt and height using the observed pose. If the bolt rests on the tray lip, it compares fresh images with the starting views and makes one more placement. It picks washers at their release angle and carries them closer to the tray to shorten the descent while clearing the fixture. After a missed washer transfer, it checks for the washer on the table, on the fixture, or caught on its rim. It checks the shape of a washer on the table in multiple views and can move the wrist to bring a cropped washer into view. Beside the fixture it turns the gripper parallel to the nearest wall if the jaws would cross it.

Matching-seat instructions also use the goal photos to identify the receiving hole or pocket. For ordered washer-and-bolt tasks, the policy places the washer in the tray, then verifies the source of the named bolt before placing it in its matching bore. The policy then fits the corresponding public-kit part dimensions to the source images. It can rescan an uncertain second bolt after moving the first. If two views agree on the position of an M36 nut, the wrist can take a closer image to confirm its pose before pickup. For the longest bolts, it tries multiple wrist orientations to approach the hole and releases with the tip inside the entry chamfer. It lowers the release height for a single washer over a hole to reduce bounce. The controller leaves an unconfirmed target alone.

The checkpoint contains motion priors fitted from the organizers’ real-arm demonstrations and a bolt-pose classifier trained on rendered public simulator scenes. The priors control lift clearance, transport speed, and grasp dwell. The policy is designed around the public tray and bolt-and-nut fixture instructions. Unknown instructions and unconfirmed targets result in holding position after a survey. It runs on CPU without a GPT, GR00T, or Modal credential.

## Fit the checkpoint

Download the two parquet files from the [Reality Check LeRobot v3.0 dataset](https://huggingface.co/datasets/w3joe/reality-check-dataset/tree/v3.0/data/chunk-000) into a local data folder and name them `samples-000.parquet` and `samples-001.parquet`. The fitting script requires NumPy and PyArrow.

```sh
python scripts/train_motion.py /path/to/data ./weights
```

The dataset is MIT-licensed. Train the pose classifier with the organizer’s engine on the Python import path and its headless rendering configured.

```sh
python scripts/train_bolt_pose.py ./weights
```

Keep the fitted `motion.json` and `bolt_pose.json` in the weights snapshot. The policy can also run from the motion snapshot alone using the geometric pose estimate.

### Train the nut release policy

The release model learns which small position adjustment to make from the observed seat pose, wrist rotation and measured gripper opening. Generate the same public starts across all four actions, and keep a separate set for validation. The trainer penalizes trajectories that exceed a simulated safety limit.

```sh
for action in 0 1 2 3
do
  python scripts/train_release_policy.py collect --action "$action" \
    --seeds $(seq 400 439) --output ".practice/release-train-$action.jsonl"
  python scripts/train_release_policy.py collect --action "$action" \
    --seeds $(seq 500 515) --output ".practice/release-validation-$action.jsonl"
done
python scripts/train_release_policy.py fit \
  --train .practice/release-train-*.jsonl --validation .practice/release-validation-*.jsonl \
  --output .practice/nut_release.json
python scripts/score_fixture.py --seeds $(seq 550 561) --release-model .practice/nut_release.json
```

The collection and scoring commands use the organizer’s engine on the Python import path and the existing motion weights in `RC_WEIGHTS_DIR`. Run the same scoring command without `--release-model` to compare against the controller in the current snapshot. A snapshot with `nut_release.json` enables the learned adjustments at runtime.

### Train the wrist-camera nut offset model

The wrist model estimates the center offset of a held M30 nut before release. The collector uses public simulator poses as training labels. At runtime the model reads the wrist image and measured joint positions.

```sh
mkdir -p .practice
python scripts/train_held_nut.py collect --seeds $(seq 820 860) --output .practice/held-nut-train.jsonl
python scripts/train_held_nut.py collect --seeds $(seq 880 895) --output .practice/held-nut-validation.jsonl
python scripts/train_held_nut.py fit --train .practice/held-nut-train.jsonl \
  --validation .practice/held-nut-validation.jsonl --output weights/held_nut.json
```

Include `held_nut.json` in the weights snapshot to enable the correction.

### Compare FLUX 3 Action on the UR12e

The FLUX experiment uses the same vision-language planner and approach paths as the composed policy. It takes fresh RGB frames and measured joint and gripper state at selected bolt and nut contacts. It uses up to four learned actions within the nominal contact envelope, then resumes the planned motion. The simulator executes one action every 50 ms.

The Modal jobs use the pinned [BFL training environment](https://github.com/black-forest-labs/flux-action/blob/aea7863fbbbda1e282fa7bde2054e290bf09b3f8/docs/setup.md). In the selected workspace, set `HF_TOKEN` in the `huggingface-token` secret to a credential with read access to the [FLUX 3 Action base](https://huggingface.co/black-forest-labs/flux-3-action-base). Run the data preparation and baseline commands in parallel, then start training once the data index is ready.

```sh
modal run scripts/modal_flux_ur12e.py::prepare_data
modal run scripts/modal_flux_ur12e.py::run_baseline --output .practice/flux-baseline-902.jsonl
modal run --detach scripts/modal_flux_ur12e.py::run_training --steps 3000
```

The index uses the publisher’s human-teleoperation subset and splits whole episodes by skill. The six arm labels are the next measured joint positions, which approximate the commanded targets. The gripper channel is the logged absolute command. The local composition suite uses separate simulator cases.

Training requests four H100s. Modal rejects every GPU request in a workspace that has no payment method. Check which GPU requests the workspace accepts, and set `RC_FLUX_TRAIN_GPU` to train on a different one. The trainer starts one rank per attached GPU.

```sh
python scripts/modal_gpu_probe.py
RC_FLUX_TRAIN_GPU=A100-80GB:2 modal run --detach scripts/modal_flux_ur12e.py::run_training --steps 3000
```

When training has exported a checkpoint to the Modal volume, run the paired comparison.

```sh
modal run scripts/modal_flux_ur12e.py::run_comparison --output .practice/flux-paired-902.jsonl
```

The evaluator uses the same simulator starts and planner for both policies. It records pickup-height proxies, goal completion and order, protective stops, inference time, and how many FLUX commands the simulator applied. Times exclude HTTP transport.

### Generate the instruction and goal-image dataset

The export contains 40 task templates and 220 public-simulator episodes. It splits by task template and seed, with 156 training episodes from 26 tasks, 24 validation episodes from six tasks, and 40 test episodes from eight newly authored tasks. Related before/after and short/long template pairs stay in the same split. The test set measures generalization to new instructions and task combinations within the public simulator.

With the contestant bundle extracted at `reality-check-practice/` and a configured Modal client, render the data on headless Linux. The gallery command requires Pillow. Use an unused output path for each export.

```sh
modal run scripts/modal_goal_dataset.py --output .practice/goal-dataset-v1
python scripts/goal_dataset_gallery.py .practice/goal-dataset-v1
```

`dataset.jsonl` records the exact instruction, initial proprioception, three RGB start views and three matching goal views per episode. `gallery.html` shows both scenes and lets you switch among the views. Its overview images are for inspection. `tasks.json` contains the simulator definitions for replay using each row's seed and profile. `metadata.json` records the bundle revision and the split counts.

For planner evaluation or training, use `instruction` and the start and goal views under `images` as model inputs. Use `oracle.placements` as the supervised target, treating it as a sequence when `oracle.ordered` is true and as a set otherwise. Placement IDs refer to labeled objects. Predictions can reference objects by their location in the start view or as grounded detections, which can be matched to the labels for scoring. Keep `oracle`, task IDs, and the task specification out of model inputs when measuring visual grounding. The goal images show the settled simulator reference state. Ordered execution and low-level action imitation require rollouts with recorded actions.

## Check and practice

The official self-test also needs the bundled SDK’s FastAPI and Uvicorn dependencies. The policy uses NumPy, SciPy, and OpenCV, which the published policy image provides.

```sh
python scripts/selftest.py --weights ./weights
RC_WEIGHTS_DIR="$PWD/weights" PYTHONPATH="$PWD/rc_sdk" python -m rc_sdk
```

With the organizer’s public engine running, use its native practice runner to exercise the HTTP policy. Run from the contestant bundle’s runner directory.

```sh
python -m rc_runner.practice --engine http://127.0.0.1:8090 \
  --policy http://127.0.0.1:8080 --judged --seeds 0-3 \
  --tasks bolt_to_tray,bolt_and_nut_to_fixture
```

Use the contestant bundle’s Docker practice launcher to verify the judged image and record its pinned provenance. Retain the one-hour team slot for a verified revision. See the [official contestant pack](https://w3joe.github.io/reality-check/reality-check-contestant-pack.zip) for the image and packaging rules.

Run the faster fixture probe with the organizer’s engine on the Python import path. The probe uses simulator geometry only to report which final measurements limit the score. The policy gets its normal camera and gripper observations.

```sh
RC_WEIGHTS_DIR="$PWD/weights" PYTHONPATH="$PWD/rc_sdk:/path/to/pack/engine" \
  python scripts/score_fixture.py --seeds 60 61 62 63 64 65 66 67 --output .practice/fixture.json
```

Fixture accuracy is still sensitive to camera occlusion and to how the part settles after release. Use unused public starts to check a revision before attempting the leaderboard.
