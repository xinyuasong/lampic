# lampic

Lampic is a free, open source tool by [Interlap](https://interlap.xinyuasong.com). It checks robot recordings before you
train on them and finds faults such as a frozen camera, a sensor that dropped out or a gripper that reads backwards.

Have a question about a result? [Open an issue](https://github.com/xinyuasong/lampic/issues) or
[write to us](https://interlap.xinyuasong.com/#start). Asking is free.

## Check your recordings

```bash
pip install "lampic[all]"
lampic audit ./my_dataset
```

`my_dataset` is a folder with a LeRobot dataset, `.mcap` or `.hdf5` files, or [another format](#audit-a-whole-dataset-lampic-audit), or the
name of a dataset on Hugging Face. Lampic says which episodes to keep out of training and why, and writes a report with plots
and pictures. Your recordings stay on your computer. ROS 1 bags have to become `.mcap` first, and Lampic prints the commands for that.

## Check your gripper before you train OpenVLA

Does the gripper in this robot dataset fit your training code? Run this inside your
OpenVLA or OpenVLA-OFT checkout:

```bash
pip install lampic
lampic setup-check lerobot/LIBERO_10-Cosmos3
```

It finds your training code, the dataset key and the eval script on its own and prints what it
found. Then it replays the gripper lines it finds in your code on the recording and says OK, or names the line
to change ([what it doesn't see](#what-an-ok-does-not-cover)). No GPU, no TensorFlow, no training run. Exit codes: `0` OK, `1` mismatch, `2` could not tell.

## Try it without installing

- **In your browser, free:** [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/xinyuasong/lampic/blob/main/notebooks/try-lampic.ipynb)
  runs the gripper check and the episode audit on example datasets. Type your own dataset name into the box.
- **With [uv](https://docs.astral.sh/uv/):** `uvx lampic audit lerobot/svla_so100_stacking` runs it without installing anything
  (add `--from "lampic[video]"` after `uvx` for the camera checks).

## Audit a whole dataset (`lampic audit`)

Point `lampic audit` at a LeRobot dataset
(local folder or Hugging Face id), a folder of MCAP teleop recordings, HDF5 episodes
(ALOHA / robomimic style), an RLDS / Open X-Embodiment TFRecord dataset (no TensorFlow needed),
a Zarr replay buffer (Diffusion Policy / UMI), or WebDataset `.tar` shards of video recordings from
people wearing cameras. It checks every episode, exits non-zero if any episode should not
go into training, and writes:

- `quarantine.json`: a verdict per episode plus a `clean_episodes` list a training script can filter on
- `autopsy.html`: a single-file report with the evidence (joint plots, frame thumbnails, lag chart)

```bash
pip install "lampic[all]"                                      # video, MCAP, HDF5 and Zarr readers
lampic audit lerobot/svla_so101_pickplace --out report/
lampic audit ./my_dataset --target openvla                    # check gripper convention against the model you will train
lampic audit ./my_dataset --norm-stats norm_stats.json        # check OpenPI norm stats against the data
lampic audit ./bags/ --action-topic /leader/joint_states      # MCAP, one file per episode
lampic audit ./hdf5_episodes/ --fps 50                        # HDF5, one file per episode
lampic audit gs://gresearch/robotics/droid_100/1.0.0 --max-episodes 20   # RLDS, only the shards needed
lampic audit ./pusht_cchi_v7_replay.zarr --fps 10             # Zarr replay buffer
lampic audit https://real.stanford.edu/umi/data/zarr_datasets/cup_in_the_wild.zarr.zip --max-episodes 8  # 18 GB zip: fetches only the pose arrays it needs
lampic audit ./shards/ --max-episodes 50                      # WebDataset: .tar shards of video + JSON (+ sensor CSV)
lampic audit ORG/NAME/data/shard-00000.tar --no-video         # one shard on Hugging Face: everything but the video bytes
lampic audit lerobot/svla_so100_stacking --detect            # also name what moved in the picture (person, ...)
lampic audit ./my_dataset --no-video --json > result.json     # print the quarantine document for CI scripts
lampic audit lerobot/svla_so101_pickplace ./batch_0412 --out batch/   # several datasets: one folder each + batch/summary.html
lampic export ./my_dataset --out clean_v3/                    # write only the clean episodes as LeRobot v3.0
```

Exit codes: `0` gate passed, `1` gate failed (an episode to keep out, or a check that could not run),
`2` input could not be read or nothing was checked
(for example an `--episodes` range that matches no episode).

With several sources, each dataset gets its own folder under `--out`, and `summary.html` /
`summary.json` list every dataset with kept, held back and not-checked counts. The exit code is
the worst one of the batch. Episodes held back for the same reason are grouped under one heading
in the terminal and in `autopsy.html`. A channel with no gripper name that spans 0..1 (or 0..100)
and snaps between two levels is treated as a gripper (shown as "inferred, not named"), so its
open/close jumps are not reported as joint spikes.

Each finding in `quarantine.json` also says what that kind of fault did to training in a lab test
(`training_cost`), and the terminal puts the same note next to each hold.

| Label | Meaning | Faults |
|---|---|---|
| costs success | lower policy success than clean on every seed | gripper command flipped open and close |
| possible cost | lower on average, but one seed drove most of the gap | 3 s still tail at the end of a take |
| no cost seen | within seed noise of clean | joint spikes, black frames, frozen camera, commands 0.3 s late |
| not measured | not part of the lab test yet | everything else |

The lab test trained ACT on `lerobot/aloha_sim_transfer_cube_human` (50 demos) with one fault in 10 of the 50. Each
score comes from 3 trainings with 100 sim rollouts each. Clean data scored 58.7%. A flipped gripper scored 38.3%,
and leaving those 10 takes out gave 62.0%. We then repeated the test for these three, with 200 rollouts per training,
and got 51.3%, 30.0% and 59.3%. The flipped gripper was lowest both times. Clean data alone moved by 7.4 points between
the two, so we can't say if leaving the 10 takes out beats it. It is one task and one policy, so "no cost seen" means
not seen in that test. The same kind of fault can cost a lot when there is more of it. In another test of the same
task, a camera was black for the whole take in 90% of the takes, and success fell from 56.3% to 13.2%. Lampic holds
back the same recordings whatever this label says. Faults that change what a signal means (a flipped gripper or
command, mixed units or order, swapped cameras) are marked `"meaning": true` and listed first.
`summary.hours` gives total, usable and held-back hours.

`export` never writes into the source dataset or a folder inside it, and refuses a folder that
already has files unless you pass `--overwrite`. That replaces an earlier export or another dataset, once
the new one is complete, and nothing else. Each data row gets the picture nearest to its
time, so a camera that lost a few frames cannot borrow the next episode's pictures.

Speed: with a Hugging Face id, `--episodes` / `--max-episodes` download only those episodes' files,
and `--no-video` never downloads videos. A dataset kept in a subfolder of a bigger repo is named
`ORG/NAME/SUBFOLDER`. Video checks decode an evenly spread sample of 10 episodes
by default (`--video-episodes N` to change it, `--full-video` for every episode; use `--full-video`
before exporting a clean set).

## Check a recording against your own training code (`lampic setup-check`)

A gripper convention is not right or wrong on its own: what matters is whether your loader and your
eval code convert it. `setup-check` reads your checkout of the training code, replays the gripper
lines it finds there on the recording, and says whether the model is taught the gripper the right way round and
whether the robot gets the right command at deploy time. When something is off, it names the file
and line to change. No training run, no GPU, no TensorFlow.

```bash
git clone https://github.com/openvla/openvla.git    # or openvla-oft, or your own fork with your changes
cd openvla
lampic setup-check lerobot/LIBERO_10-Cosmos3
```

```
detected   training code: /home/you/openvla
detected   dataset key: libero_10_no_noops (from the dataset name)
detected   eval env: libero (its eval script is in the checkout)
loaded 20 episodes (lerobot v3.0, 20 fps) in 3.4 s

GRIPPER FLIPPED: the model learns it backwards and the robot opens when the demonstrator closed

fix:
  prismatic/vla/datasets/rlds/oxe/transforms.py:830: the model would learn the gripper backwards (closing taught as 1; OpenVLA's convention is 0 = close). The recording is fine: the transform's own note ('# gripper action is in -1 (open)...1 (close) --> clip to 0...1, flip --> +1 = open, 0 = close') expects the other convention. For this recording, line 830 becomes: `gripper_action = tf.clip_by_value(gripper_action, 0, 1)`. libero_dataset_transform serves other keys too, so if you also train on recordings in the note's convention, make the change in a copy of it registered under a new key
  end to end the robot opens when the demonstrator closed: fix the train transform above

how lampic got there:
  setup      OpenVLA, dataset key 'libero_10_no_noops': prismatic/vla/datasets/rlds/oxe/transforms.py:921 -> libero_dataset_transform (line 827)
  recording  the gripper command 'gripper_0' (dim 9) closes at 0 and opens at 1 (read from 15 grasps where the fingers stop on the object)
  train      line 830: gripper_action = invert_gripper_actions(tf.clip_by_value(gripper_action, 0, 1))
             -> the model is taught 1 while the demonstrator closes, 0 while open
  model      pretrained OpenVLA uses 0 = close, 1 = open (openvla prismatic/vla/datasets/rlds/utils/data_utils.py rel2abs_gripper_actions: '0 = closed; 1 = open')
  deploy     experiments/robot/libero/run_libero_eval.py:220 action = normalize_gripper_action(action, binarize=True); experiments/robot/libero/run_libero_eval.py:225 action = invert_gripper_action(action)
             -> when the demonstrator closed, the robot is sent -1; when open, 1. The libero env closes at 1 (openvla experiments/robot/robot_utils.py invert_gripper_action: '-1 = open, +1 = close')
  frames     the robot gets the demonstrator's open/close on 0% (token head) of 5,444 frames where the demonstrator's gripper is clearly open or closed
```

The same command on `physical-intelligence/libero` (the same LIBERO demonstrations, recorded with
-1 = open, +1 = close) passes. Which way a recording closes is read from the physics: the fingers
stop on the object while the command keeps squeezing.

- What it detects, it prints as `detected`. Override any of it: `--repo PATH` (the checkout), `--key`
  (the dataset name your training config uses, an entry of `OXE_STANDARDIZATION_TRANSFORMS`; when the
  dataset name fits several, it lists them and asks), `--env libero` (also check the eval script's
  deploy lines; picked when that script is in the checkout).
- `--json` prints the result for scripts. Exit codes: `0` OK, `1` mismatch, `2` could not tell.
- Which way the recording closes is read from grasps where the fingers stop on the object. When the
  data can't show it (big objects the fingers never close far on, as in LIBERO-Object), it asks one
  yes/no question (or pass `--closes-at VALUE`, e.g. `1` for LIBERO RLDS), and the output says the
  convention was stated, not measured.
- The recording can be a LeRobot dataset, a local RLDS folder, or RLDS kept on Hugging Face
  (`openvla/modified_libero_rlds`: `--key` picks the dataset folder). Only the first few shards are downloaded.
- If the gripper reaches training outside 0..1, it reads your config's `action_normalization_mask` and
  the action tokenizer's clip, then replays the eval code on every frame. It fails when the model can't
  tell open from closed or the robot gets the wrong command, and says "could not tell" (exit 2) when
  it can't read your normalization settings.
- Supported now: OpenVLA and OpenVLA-OFT (and forks that keep their file layout) for the gripper, and
  LeRobot policies for task text and cameras, plus OpenPI and GR00T (below).
- On OpenVLA-OFT, a gripper that reaches the L1 head outside 0..1 gets "OK, 1 warning" when the eval
  code's open/close threshold sits far from the middle of what the model was taught. `--strict` turns
  warnings into exit 1.
- It replays only plain array code (clip, concat, where, sign, arithmetic and helper functions made of
  those), and never imports or runs your repository. In a line it does replay, anything else, for example
  `tf.py_function`, stops with "could not replay", the file and line, and exit code 2.
- Before it says OK, it reads the code a second time in a simpler way. When only the first look finds the gripper right, the
  answer is CANNOT TELL, and `2nd look` shows what the other one said.

#### What an OK does not cover

An OK means OK as far as Lampic can read your code. It is about the lines it prints under `train` and `deploy`. Please
compare them with your code. When Lampic comes
across code that it can't follow, it says CANNOT TELL and names the line. These places it does not read:

- **What the model itself gives.** Reading starts at the call that gets the action (`get_action`, `get_vla_action`, a
  request to your server). A flip inside that function, in a policy class of your own, or on the server, is not seen.
- **Code around the robot or the simulator.** Reading ends at the call of `step`. A wrapper of your own that changes the
  action inside its `step` is not seen, and neither is a flip in one method that fills a queue for another.
- **A change through a second name.** After `grip = chunk[:, -1]`, the line `grip *= -1` changes `chunk` too. Some of
  these are missed.
- **The arm.** `setup-check` judges the gripper. A sign or a scale that is wrong for the arm is not found, except in an
  OpenPI ALOHA config, where what goes in must come back out for every joint.
- **GR00T, training.** Only the eval wrapper is read.
- **LeRobot:** a checkpoint without `train_config.json` doesn't say what it was trained on. Task text and cameras are then
  "not checked", until you name the training set with `--train-dataset ID`.

### LeRobot policies: task text and cameras

A LeRobot checkpoint can score near 0% in eval while the robot still moves the right way, because
eval sends it inputs it never saw in training. `--stack lerobot` reads the checkpoint (no torch, no GPU)
and the dataset, and checks three things:

```bash
lampic setup-check lerobot/robocasa_target_human_unified --stack lerobot \
    --policy lerobot/smolvla_robocasa --eval-prompt "open the right drawer"
```

- **Task text.** The prompt eval sends (`--eval-prompt TEXT`, or `--eval-dataset ID` for all of a
  dataset's tasks) against the task names the policy was trained on. "open the right drawer" against
  training tasks like `OpenDrawer` gives TASK TEXT MISMATCH and names the closest training task.
- **Cameras.** Which camera feeds which input slot after your `--rename-map` (default: the map stored
  in the checkpoint), compared with training from the video itself (a wrist camera's picture changes
  far more than a fixed one's). A swap gives CAMERAS SWAPPED and a corrected `--rename_map` to paste.
  A `--rename-map` that sends the checkpoint's own cameras to different slots is flagged straight
  away, with no video needed.
  Two fixed cameras (left vs right) are harder to tell apart; when the margin is small it says
  "could not tell".
- **Inputs.** Every input the policy expects is there after renaming, with none missing or doubled, and the state and
  the action have as many numbers as the policy was built for (SIZE MISMATCH). Policies that fill up a shorter state,
  such as SmolVLA and pi0, get "cannot tell" for that.

If the checkpoint doesn't say which dataset it was trained on, add `--train-dataset ID`.

The verdict names only what it checked: without a prompt it says the task text was not checked.

### OpenPI and GR00T

Run it inside your OpenPI or Isaac-GR00T checkout and it picks the stack itself (or pass `--stack`).

```bash
cd openpi
lampic setup-check physical-intelligence/libero --config pi0_libero
lampic setup-check lerobot/aloha_sim_transfer_cube_human --config pi0_aloha_sim --norm-stats norm_stats.json

cd Isaac-GR00T
lampic setup-check lerobot/LIBERO_10-Cosmos3
```

OpenPI: it reads your `TrainConfig` from `src/openpi/training/config.py` without importing JAX,
replays the policy's `Inputs`/`Outputs` and `DeltaActions` on the recording, and for LIBERO also what
`examples/libero/main.py` does to the action before the simulator gets it. With `--norm-stats` it
compares the stats against the actions after those transforms, the way OpenPI computes them.
GR00T: it replays the LIBERO eval wrapper's gripper lines (deploy side). The training side needs
torch and is reported as not checked.

## A report to hand over with a batch (`lampic report`)

After an audit, turn its output folder into one page a buyer or data vendor can read: the verdict
first, which episodes to hold back and why (with camera frames), what to trim, what to fix before
training, and what was not checked.

```bash
lampic audit lerobot/svla_so100_stacking --target openvla --out audit/
lampic report audit/ --out report.html
lampic report audit/ --out report.html --gpu-cost-per-hour 2.14 --run-hours 4   # adds a cost section
```

The page is one file with no outside links and prints on A4. Dollar figures appear only when you
pass both cost flags, and the page says they are estimates from those flags. Pass `--target` to the
audit to have the page say which model's gripper convention the data was checked against. Pointed
at a batch audit folder (one with `summary.json`), it writes one report covering every dataset.

### Verdicts you can send when the data has to stay (`lampic safe-copy`)

```bash
lampic safe-copy audit/ --out safe-to-send.json
```

The file has the verdict per episode, the kind of fault, frame numbers, measured numbers and the time of the run. It has no
pictures, paths or file names, and it says `joint 1` and `camera 2` for what your joints and cameras are called. The command
shows you which is which, and writes that nowhere. Nothing is sent. The file is plain text, so read it before you send it.

## What changed between a good run and a bad one (`lampic diff-runs`)

When a policy that worked suddenly does worse, put the two setups side by side. Each run is a small
JSON file saying what that run used:

```json
{"name": "docs config", "stack": "lerobot", "policy": "lerobot/smolvla_robocasa",
 "dataset": "lerobot/robocasa_target_human_unified",
 "rename_map": {"observation.images.robot0_agentview_left": "observation.images.camera1",
                "observation.images.robot0_eye_in_hand": "observation.images.camera2",
                "observation.images.robot0_agentview_right": "observation.images.camera3"},
 "eval_prompt": "open the right drawer"}
```

```bash
lampic diff-runs good.json bad.json --out diff-report/
```

It reads both setups (the checkpoint and its weights, which camera feeds which input, the task text,
the pre/post-processing steps, normalization stats, the training dataset, and everything else in
`train_config.json` and `config.json`; for `"stack": "openvla"`, `repo`/`key`/`env` and the replayed
transform) and writes `diff-report/report.html`: one file with
no outside links, so you can send it to someone. Every setting that differs comes first, with
the camera frames of both runs side by side and a one-change rerun to try. Settings it could not
read are listed as not compared. It never calls a difference the cause: rerun with that one
setting changed back to confirm. Exit codes: `0` nothing differs, `1` something differs, `2` could
not compare, or nothing differs but half or more of the settings could not be compared.

## Every check, in plain words

**Against your training code** (`lampic setup-check`: OpenVLA, OpenVLA-OFT, openvla-mini)

- **Gripper backwards for your setup.** Replays your dataset transform and your eval script on the
  recording. Catches a model taught to close when it should open, and a robot sent the wrong command
  at deploy time. Prints the file and line, and an edit to paste. [What it doesn't see](#what-an-ok-does-not-cover).
- **Eval sends what training never saw** (`--stack lerobot`). Task text that matches no training task,
  cameras swapped between input slots, inputs missing after renaming.

**On the dataset alone** (`lampic audit`: LeRobot, MCAP, HDF5, RLDS, Zarr)

1. **Gripper direction.** Works out which way each episode closes the gripper from the physics (the
   fingers stop on the object while the command keeps squeezing). Catches episodes recorded the other
   way round and mixed scales. With `--target`, catches a dataset that closes the opposite way to
   OpenVLA, LIBERO, DROID or OpenPI ALOHA, and gives the formula to fix it.
2. **Gripper over-squeezing.** The command keeps squeezing for seconds past a gripper that has
   stopped on an object. A policy copies that and holds the servo at stall.
3. **Normalisation stats that blow up.** Replays the LeRobot and OpenPI formulas on every frame.
   Catches joints whose stats turn normal motion into huge numbers (or past FP16), a constant joint
   that becomes NaN, and stats files that are stale, missing keys or computed on other episodes. Also
   a q01..q99 range at least twice as wide as the data, which squeezes real motion into a small part
   of the scale (LeRobot keeps the widest range of any single episode when it merges them).
   With `--norm-stats`, checks the stats a checkpoint will use against this data.
4. **Camera late vs joints.** How many milliseconds each camera lags the joints, per episode
   (optical flow on the arm against joint speed; flicker and moving backgrounds don't count).
5. **Cameras mislabelled.** A `wrist` camera that is really the fixed view, or the reverse.
6. **Something else moves.** A person's hand does the task or resets the scene, or someone walks
   past, while the robot stands still. `--detect` names what moved (YOLOX-Tiny, COCO classes, 20 MB
   downloaded once) and writes its boxes to `detections.json`.
7. **Bad video.** Black or frozen frames while the robot moves (or while another camera keeps
   changing), timestamp gaps, and frames lost while recording: how far the picture runs ahead of the
   joints by the end, and, when the robot pauses often enough to tell, up to when the two still
   match. Also torn frames: the whole picture jumps away for one to a few frames and straight back.
8. **Robot not moving.** Whole episodes where nothing was demonstrated, long still stretches at the
   start or end, and a dataset that is mostly still. A long episode that mostly waits between short
   moves (a policy thinking, an operator pausing) is flagged for trimming, not thrown out. One joint
   that moves on its own (a lift, a neck) or a base that drives counts as moving.
9. **Stuck sensor.** A joint reading that stays on one value for 1 s or more while its command moves. A hand whose finger
   readings hardly change in whole episodes, while their commands do. An arm whose joint readings all stop changing for
   1 s or more while its command keeps changing, and then jump from one row to the next.
10. **Glitches.** One-to-three-frame spikes, exact-zero dropouts, all-zero frames, NaN or Inf values. Also rows in which every joint
    of an arm reads exactly 0 while its gripper still has a normal reading.
    In hand-tracking data, zeros that a 0/1 column (such as `observation.hands.valid`) marks as "hand
    not found" are not called glitches. You get one line for the dataset instead.
11. **Command and reading disagree.** The command and the measured joint move in opposite directions.
12. **Broken or mislabelled columns.** Missing or mis-shaped columns, frame index or timestamp breaks,
    an action channel that tracks the wrong joint, episodes under 3 rows, "quaternions" that are not
    unit length.
13. **Bookkeeping errors.** Episode lengths or video segments that point at the wrong frames (LeRobot
    then trains on another episode's pictures without an error), data files no episode points to, a
    picture size that differs from the video files, gaps in episode numbering.
14. **Duplicate episodes.** The same take saved twice, even when one copy starts up to 10 frames
    later. It counts double in training and can land in both train and test.
15. **Split risks.** Takes that come in near-identical blocks, or last episodes that look unlike the
    rest, so a random or tail validation split overstates how well the policy generalises.

**On video recordings from people wearing cameras** (`lampic audit`: WebDataset). There is no robot in
them, so the joint, gripper and command checks are marked as not run. Instead:

- **Files.** A shard that is cut off, a recording with no video or an unreadable one, a name used twice,
  the same video file twice, a JSON whose frame count or length doesn't match the video.
- **Labels.** An activity timeline that stops over a minute before the recording does, or runs past its
  end. Clips cut from one long recording are added up: if they are longer than their shared timeline,
  labels are missing.
- **Sensors.** Accelerometer or gyroscope logs that run backwards, have holes, stop before the video or
  repeat one reading, and old readings left over from before the recording.
- **Video against gyroscope.** How many milliseconds the picture lags the gyroscope, and whether the two
  drift apart during a recording. Frozen video is only an error while the gyroscope shows the camera turning.
- **Bad video.** Black, torn and dropped frames. A few dropped frames in minutes of video are not reported.

**On recordings of a person stored row by row** (LeRobot and the other row formats, when `robot_type` names a person, a
glove or a hand-held gripper, or when the data holds hand keypoints):

- **Lost hands.** How much of each episode a hand was not found, and the longest stretch before it was found again,
  from the column that says so. Zeros that no column explains, for 1 s or more, hold the episode. Lampic doesn't look
  for hands in the picture, so video without hand tracking gets nothing here.
- **Frozen gloves, trackers and motion sensors.** One exact reading repeated for 1 s or more. A hand-held gripper can also
  lie still, so that is a warning.
- **One clock.** The picture against the head's turn rate, from its gyroscope or else its pose: a delay that changes
  during the recording, one recording unlike the rest, and timestamps that run at another speed than the pictures. It
  needs a head that moves and about 10 s on both sides of the change, 25 s when it is longer than half a second.
  Changes of more than 4 s are not found. Only cameras that ride with the sensor count.

**Other commands:** `lampic export` writes only the clean episodes as a new LeRobot v3.0 dataset;
`lampic watch` checks each teleop take as it is recorded and offers keep / re-record / discard;
`lampic safe-copy` writes the verdicts of an audit without pictures, paths or names.

Every threshold is relative to that joint's own behaviour across the dataset, so the same
defaults work for degrees, radians or raw ticks. Thresholds live in `src/lampic/config.py` and
can be overridden: `--set lag_error_ms=80`.

Gripper conventions (`--target`) were read from each project's source code:

| Target | Convention |
|--------|------------|
| `openvla` | 0 = closed, 1 = open |
| `libero` | -1 = open, +1 = closed |
| `droid` | 0 = open, 1 = closed |
| `openpi-aloha` | linear, 1 = open |

`openpi-droid` and `openpi-libero` are accepted as names for `droid` and `libero` (OpenPI uses a
different convention per robot, so plain `openpi` asks you to pick one). A convention or range
mismatch does not mean the recording is broken: it means the data needs a transform before that
model trains on it, and the finding gives the formula.

## Limits

- Lag is an estimate. With a good motion match (r >= 0.6) it is usually within about one frame.
  The match r is printed with every value, and a lag error needs at least 8 well-matched episodes.
- HDF5: the frame rate is read from the file's clock or its `fps`. When it has neither, Lampic assumes 30 Hz
  (20 for robomimic files) and says so: pass `--fps`.
- Gripper joints are found by name. Unnamed motors (for example raw ALOHA) need `--gripper 6`.
- MCAP: JSON and ROS 2 (CDR) encodings. Protobuf schemas are not supported yet.
- RLDS: images are decoded from the episode records; the rate is not stored in RLDS, so it is
  guessed for known datasets (DROID 15 Hz, Bridge 5 Hz, ...) and otherwise needs `--fps`.
- Zarr: zarr format 2 only, on Python 3.11 or newer; camera arrays are not decoded yet (video checks
  are skipped). Only plain compressors are decoded (blosc, zstd, lz4, zlib, gzip, bz2, lzma and numeric filters); a store that
  names a codec such as `pickle`, which can run code from the file, is refused.
- WebDataset: plain `.tar` shards with one video per sample; image and text collections are refused. Exact
  copies of a video file are found, a re-encoded copy is not. The camera-to-gyroscope check needs the time of
  the first video frame on the sensor's clock (`video_t_start_s` in the JSON, or a frame-times CSV). On
  Hugging Face, only the samples asked for are downloaded; over 20 GB you have to say how many.
- Lance (`.lance` tables) is not read yet.
- A swap of two fixed cameras in every episode of a dataset cannot be told apart from their names
  being chosen that way; a swap in some episodes is caught when those episodes' video is decoded.
- `--detect` knows the 80 COCO object classes. It has no "hand" class: a hand or arm shows up as
  "person". It can also call the robot arm a person, so a detection only counts where the pixels
  inside its box changed while the arm was still. It runs on the CPU, on every third frame of the
  flagged recordings only. Offline, download the model yourself and set
  `LAMPIC_DETECT_MODEL=/path/to/yolox_tiny.onnx`.
- Once a day Lampic asks pypi.org for its latest version number (1 s timeout, in the background) and
  says so when a newer one is out. Nothing about your data is sent. It is off in CI, when output is
  piped, with `--quiet`, and with `LAMPIC_NO_UPDATE_CHECK=1`.
- A name such as `team/run7` that is no folder here is looked up on Hugging Face. Set `HF_HUB_OFFLINE=1` on a computer
  where even a mistyped folder name should stay private.

## Tests

```bash
git clone https://github.com/xinyuasong/lampic.git && cd lampic
pip install -e ".[dev]"
pytest tests
```

The tests build a synthetic LeRobot dataset with planted faults (one per episode) and checks
that each is found in the right episode and that clean episodes are not quarantined.

## Live supervision (`lampic watch`)

`lampic watch` checks teleop episodes as they are recorded so bad takes (frozen cameras,
stuck encoders, flipped grippers, long idle stretches, or camera-to-joint desync) are caught
on the spot instead of after a shift ends. It needs the live extras: `pip install "lampic[live]"`.

It runs in two modes:

- **LeRobot recorder hook (`--record`)**, the mode to use with `lerobot-record`. Install lampic
  in the same Python environment as lerobot; lampic then runs `lerobot-record` in-process. It
  attaches to the dataset that `LeRobotDataset.create()` / `.resume()` returns, copies each take
  from `add_frame()` (joint rows plus a small thumbnail per camera frame), runs the cheap
  streaming checks while recording, and runs the full single-episode audit (including
  optical-flow lag) from memory as soon as the take ends, before `save_episode()`. Nothing is
  read back from disk, because a LeRobot v3 dataset keeps its data file open and buffers episode
  metadata until it is finalized. Audits take about 0.2 s for a 6 s, 50 fps take on a laptop CPU.
- **Folder mode**: watches a LeRobot dataset directory or a folder of `.mcap` files and audits
  each episode once it is on disk. It suits v2.x datasets and MCAP files. A LeRobot v3 dataset
  that `lerobot-record` is still writing can't be read until the recording ends, so its takes
  are checked after that, and folder mode cannot ask for a re-record.
  On Windows, a recorder of your own that replaces `meta/info.json` or `meta/episodes.jsonl` with a
  new copy can be refused for a few milliseconds while lampic reads the file, so let it try again.
  Recorders that write into the file, as `lerobot-record` does, are not affected.

After each take, a terminal panel prints `PASS`, `WARN`, or `FAIL` with a one-line reason
(for example `top cam froze 2.0 s at 00:02; joint_6.pos command/state sign inverted`),
optionally rings the terminal bell (`--beep`), and prompts `keep / re-record / discard`
(only on WARN/FAIL unless `--prompt-all`; `--no-prompt` keeps passes and discards failures):

- **keep**: the take is saved as usual.
- **re-record**: lampic sets lerobot-record's own `rerecord_episode` flag, so the recorder
  throws the take away and records that episode again. It is never written to the dataset.
- **discard**: the take is saved (nothing is deleted during a shift), listed in the shift report,
  and the report prints the `lerobot-edit-dataset --operation.type delete_episodes ...` command
  that writes a copy without the discarded episodes to a new folder beside the dataset. The dataset
  itself is not changed.

When the shift ends, it writes `shift_report.html` and `shift_report.json` with takes recorded,
kept, re-recorded and discarded, ranked failure causes, and usable minutes vs total minutes.

```bash
lampic watch --record --beep --gripper gripper.pos --out shift-report/ -- \
    --robot.type=so101_follower ... --teleop.type=so101_leader ... --dataset.repo_id=me/towels ...
lampic watch ./v21_dataset --beep --out shift-report/     # folder mode
```

### Trying it without a robot

`tools/lerobot-sim/` holds two small LeRobot plugins (LeRobot imports any installed package
named `lerobot_robot_*` or `lerobot_teleoperator_*`):

- `lerobot_robot_faultysim`: robot type `faulty_sim`, LeRobot's own ALOHA MuJoCo sim plus
  injectable faults. In each take listed in `--robot.fault_takes` (counted from 0, re-recorded
  takes included) the camera repeats one frame for `freeze_camera_s` seconds from
  `freeze_at_s`, and the gripper named in `--robot.flip_gripper` reports its position with the
  sign flipped.
- `lerobot_teleoperator_scripted`: teleop type `scripted_aloha`, a leader arm that sweeps every
  ALOHA joint and opens and closes both grippers, so recording runs unattended.

Checked with Python 3.12, lerobot 0.7.1, gym-aloha 0.1.5 and MuJoCo 3.8.1. From a clone of this
repository:

```bash
python -m venv .venv && source .venv/bin/activate
pip install "lerobot[aloha]==0.7.1"
pip install -e ".[dev]" -e tools/lerobot-sim/lerobot_robot_faultysim \
    -e tools/lerobot-sim/lerobot_teleoperator_scripted

# five 6 s takes at 50 fps; take 1 has a 2 s camera freeze and a flipped left gripper.
# The piped answers keep take 0, re-record take 1, keep take 2, discard take 3, keep the rest.
printf 'k\nr\nk\nd\nk\nk\n' | lampic watch --record --prompt-all \
    --gripper joint_6.pos --gripper joint_13.pos --out runs/shift -- \
    --robot.type=faulty_sim --robot.env.type=aloha --robot.env.episode_length=300 \
    --robot.fault_takes=[1] --robot.flip_gripper=joint_6.pos --teleop.type=scripted_aloha \
    --dataset.repo_id=local/aloha_live --dataset.root=runs/data --dataset.num_episodes=5 \
    --dataset.fps=50 --dataset.single_task=sweep --dataset.episode_time_s=10 \
    --dataset.reset_time_s=0 --dataset.push_to_hub=false --play_sounds=false

lampic audit runs/data --out runs/audit --gripper joint_6.pos --gripper joint_13.pos
```

Expected: take 1 fails with `top cam froze 2.0 s at 00:02; joint_6.pos command/state sign
inverted (+1 more)`, lerobot-record records episode 1 again, the dataset ends with 5 episodes,
and `runs/shift/shift_report.html` shows 6 takes, 1 re-recorded and 1 discarded, with the delete
command for the discarded episode. `--dataset.root` must not exist yet (lerobot-record refuses
to overwrite it). In an interactive terminal, lerobot-record's own keys (right arrow, left
arrow, Esc) still work.

## License

MIT
