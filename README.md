# lampic

Will this robot dataset train correctly with your exact training setup? Run this inside your
OpenVLA or OpenVLA-OFT checkout:

```bash
pip install lampic
lampic setup-check lerobot/LIBERO_10-Cosmos3
```

It finds your training code, the dataset key and the eval script on its own and prints what it
found. Then it replays your code's gripper handling on the recording and says OK, or names the line
to change. No GPU, no TensorFlow, no training run. Exit codes: `0` OK, `1` mismatch, `2` could not tell.

## Audit a whole dataset (`lampic audit`)

`lampic audit` is a pre-training data-quality gate for robot learning datasets. Point it at a LeRobot dataset
(local folder or Hugging Face id), a folder of MCAP teleop recordings, HDF5 episodes
(ALOHA / robomimic style), an RLDS / Open X-Embodiment TFRecord dataset (no TensorFlow needed),
or a Zarr replay buffer (Diffusion Policy / UMI). It checks every episode, exits non-zero if any episode should not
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
lampic audit lerobot/svla_so100_stacking --detect            # also name what moved in the picture (person, ...)
lampic audit ./my_dataset --no-video --json > result.json     # print the quarantine document for CI scripts
lampic export ./my_dataset --out clean_v3/                    # write only the clean episodes as LeRobot v3.0
```

Exit codes: `0` gate passed, `1` gate failed, `2` input could not be read or nothing was checked
(for example an `--episodes` range that matches no episode).

`export` never writes into the source dataset or a folder inside it, and refuses a folder that
already has files unless you pass `--overwrite`. Each episode's video is cut or padded to its
number of data rows, so a camera that lost a few frames cannot borrow the next episode's pictures.

Speed: with a Hugging Face id, `--episodes` / `--max-episodes` download only those episodes' files,
and `--no-video` never downloads videos. A dataset kept in a subfolder of a bigger repo is named
`ORG/NAME/SUBFOLDER`. Video checks decode an evenly spread sample of 10 episodes
by default (`--video-episodes N` to change it, `--full-video` for every episode; use `--full-video`
before exporting a clean set).

## Check a recording against your own training code (`lampic setup-check`)

A gripper convention is not right or wrong on its own: what matters is whether your loader and your
eval code convert it. `setup-check` reads your checkout of the training code, replays its gripper
handling on the recording, and says whether the model is taught the gripper the right way round and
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
  prismatic/vla/datasets/rlds/oxe/transforms.py:830: the model would learn the gripper backwards (closing taught as 1; OpenVLA's convention is 0 = close). The recording is fine: the transform's own note ('# gripper action is in -1 (open)...1 (close) --> clip to 0...1, flip --> +1 = open, 0 = close') expects the other convention. Train it under a key whose transform passes this gripper through instead of flipping it
  end to end the robot opens when the demonstrator closed: fix the train transform above

how lampic got there:
  setup      OpenVLA, dataset key 'libero_10_no_noops': prismatic/vla/datasets/rlds/oxe/transforms.py:921 -> libero_dataset_transform (line 827)
  recording  the gripper command 'gripper_0' closes at 0 and opens at 1 (read from 15 grasps where the fingers stop on the object)
  train      line 830: gripper_action = invert_gripper_actions(tf.clip_by_value(gripper_action, 0, 1))
             -> the model is taught 1 while the demonstrator closes, 0 while open
  model      pretrained OpenVLA uses 0 = close, 1 = open (openvla prismatic/vla/datasets/rlds/utils/data_utils.py rel2abs_gripper_actions: '0 = closed; 1 = open')
  deploy     experiments/robot/libero/run_libero_eval.py:220 action = normalize_gripper_action(action, binarize=True); experiments/robot/libero/run_libero_eval.py:225 action = invert_gripper_action(action)
             -> when the demonstrator closed, the robot is sent -1; when open, 1. The libero env closes at 1 (openvla experiments/robot/robot_utils.py invert_gripper_action: '-1 = open, +1 = close')
  frames     the robot gets the demonstrator's open/close on 0% (token head) of 5,444 frames where the demonstrator's gripper is clearly open or closed
```
setup      OpenVLA, dataset key 'libero_10_no_noops': prismatic/vla/datasets/rlds/oxe/transforms.py:921 -> libero_dataset_transform (line 827)
recording  the gripper command 'gripper_0' closes at 0 and opens at 1 (read from 15 grasps where the fingers stop on the object)
train      line 830: gripper_action = invert_gripper_actions(tf.clip_by_value(gripper_action, 0, 1))
           -> the model is taught 1 while the demonstrator closes, 0 while open
model      pretrained OpenVLA uses 0 = close, 1 = open (openvla prismatic/vla/datasets/rlds/utils/data_utils.py rel2abs_gripper_actions: '0 = closed; 1 = open')
deploy     experiments/robot/libero/run_libero_eval.py:220 action = normalize_gripper_action(action, binarize=True); experiments/robot/libero/run_libero_eval.py:225 action = invert_gripper_action(action)
           -> when the demonstrator closed, the robot is sent -1; when open, 1. The libero env closes at 1 (openvla experiments/robot/robot_utils.py invert_gripper_action: '-1 = open, +1 = close')
frames     the robot gets the demonstrator's open/close on 0% (token head) of 5,444 frames where the demonstrator's gripper is clearly open or closed
verdict    GRIPPER FLIPPED: the model learns it backwards and the robot opens when the demonstrator closed

fix:
  prismatic/vla/datasets/rlds/oxe/transforms.py:830: the model would learn the gripper backwards (closing taught as 1; OpenVLA's convention is 0 = close). The recording is fine: the transform's own note ('# gripper action is in -1 (open)...1 (close) --> clip to 0...1, flip --> +1 = open, 0 = close') expects the other convention. Train it under a key whose transform passes this gripper through instead of flipping it
  end to end the robot opens when the demonstrator closed: fix the train transform above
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
- Supported now: OpenVLA and OpenVLA-OFT (and forks that keep their file layout). Not yet: OpenPI, LeRobot.
- It replays only plain array code (clip, concat, where, sign, arithmetic and the OpenVLA gripper
  helpers). Anything else, for example `tf.py_function`, stops with "could not replay" and exit
  code 2 rather than guessing.

## What it catches that a training run will not tell you

| Check | What it catches | Severity |
|-------|-----------------|----------|
| Gripper convention | which way each episode closes the gripper, read from the physics (the command keeps pushing while the jaws are stalled on an object); episodes recorded the other way round; mixed scales; with `--target`, a dataset that closes the opposite way to OpenVLA, LIBERO, DROID or OpenPI ALOHA, with the formula to fix it | error |
| Normalisation blow-ups | replays the LeRobot and OpenPI quantile formulas on every frame: joints where q01 and q99 are so close that normal motion maps to hundreds (or past FP16 range); stale `norm_stats.json`; collapsed quantiles; a constant joint that FP16 normalisation turns into NaN; with `--norm-stats`, stats a checkpoint will use (OpenPI `norm_stats.json`, LeRobot `stats.json`, a LeRobot policy's normaliser `.safetensors` or its checkpoint folder) that do not match this data | error / warn |
| Camera-to-joint lag (ms) | per episode and camera: brightness-normalised optical flow on the arm's own image region, cross-correlated with joint speed; flicker and moving backgrounds do not count as motion | warn / error |
| Camera role swap | wrist and fixed cameras told apart by how much of the image changes; a whole dataset whose `wrist` key holds the fixed view (or the reverse) | error |
| Schema / key swaps | missing or mis-shaped columns, frame_index/timestamp breaks, action channel tracking the wrong state channel, episodes with fewer than 3 rows, channels named like a quaternion that are not unit length (axis-angle saved under quaternion names) | error / warn |
| NaN/Inf, frozen encoders | non-finite values; a joint stuck on one value for 1 s or more while its command moves | error |
| Duplicate episodes | the same state and action trajectory saved twice (also when one copy starts up to 10 frames later): it counts double in training and can land in both train and test | error |
| Idle stretches | leading/trailing stretches where nothing moves; episodes that are mostly idle; a dataset where most frames are idle | warn / error |
| Stats file | features with no entry in `stats.json`, missing quantile keys, stats computed on other episodes than the ones here, gaps in episode numbering | error / warn |
| Episode metadata | lengths and row ranges that disagree with the rows; LeRobot v3 video segments whose span does not match the episode or that overlap another episode's (LeRobot then decodes the wrong frames without an error); v3 data files that no episode points to (left behind after an edit); a picture size in info.json that differs from the video files | error / warn |
| Gripper overload | the command keeps squeezing well past a gripper stalled on an object for seconds | warn |
| Split risks | the last episodes look unlike the rest (a tail validation split holds out unseen conditions); episodes come in near-identical recording blocks | warn |
| Spikes | one-to-three-frame glitches, exact-zero encoder dropouts, all-zero frames | error |
| Video | black or frozen frames while the robot moves or while another camera of the same episode keeps changing, timestamp gaps, frame count vs data rows | error |
| Scene change | something moves in a fixed camera's picture while the arm stands still: usually a person's hand doing the task or resetting the scene, or someone walking past. With `--detect`, a small object detector (YOLOX-Tiny, COCO classes, Apache-2.0, 20 MB downloaded once) names what moved and writes its tracked boxes per frame to `detections.json` | warn |
| Command/measured sign | command and measured position moving in opposite directions within an episode | error |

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
- Gripper joints are found by name. Unnamed motors (for example raw ALOHA) need `--gripper 6`.
- MCAP: JSON and ROS 2 (CDR) encodings. Protobuf schemas are not supported yet.
- RLDS: images are decoded from the episode records; the rate is not stored in RLDS, so it is
  guessed for known datasets (DROID 15 Hz, Bridge 5 Hz, ...) and otherwise needs `--fps`.
- Zarr: zarr format 2 only; camera arrays are not decoded yet (video checks are skipped). Only plain
  compressors are decoded (blosc, zstd, lz4, zlib, gzip, bz2, lzma and numeric filters); a store that
  names a codec such as `pickle`, which can run code from the file, is refused.
- Lance (`.lance` tables) is not read yet.
- A swap of two fixed cameras in every episode of a dataset cannot be told apart from their names
  being chosen that way; a swap in some episodes is caught when those episodes' video is decoded.
- `--detect` knows the 80 COCO object classes. It has no "hand" class: a hand or arm shows up as
  "person". It can also call the robot arm a person, so a detection only counts where the pixels
  inside its box changed while the arm was still. It runs on the CPU, on every third frame of the
  flagged recordings only. Offline, download the model yourself and set
  `LAMPIC_DETECT_MODEL=/path/to/yolox_tiny.onnx`.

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
  that `lerobot-record` is still writing shows no episodes until its metadata is flushed
  (every 10 episodes, and at the end), and folder mode cannot ask for a re-record.

After each take, a terminal panel prints `PASS`, `WARN`, or `FAIL` with a one-line reason
(for example `top cam froze 2.0 s at 00:02; joint_6.pos command/state sign inverted`),
optionally rings the terminal bell (`--beep`), and prompts `keep / re-record / discard`
(only on WARN/FAIL unless `--prompt-all`; `--no-prompt` keeps passes and discards failures):

- **keep**: the take is saved as usual.
- **re-record**: lampic sets lerobot-record's own `rerecord_episode` flag, so the recorder
  throws the take away and records that episode again. It is never written to the dataset.
- **discard**: the take is saved (nothing is deleted during a shift), listed in the shift report,
  and the report prints the `lerobot-edit-dataset --operation.type delete_episodes ...` command
  that removes all discarded episodes.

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
