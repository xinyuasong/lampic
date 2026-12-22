# Changelog

## 0.7.2

Added
- `flat.quantiles_too_wide` (warning): the q01..q99 range in `stats.json` is at least twice as wide as the data's, so
  quantile normalisation squeezes real motion into a small part of -1..1. The usual cause is how LeRobot merges
  episodes: it keeps the lowest q01 and the highest q99 of any single episode, so a few unusual episodes set the range
  for all. Lampic says so when the numbers match. `lampic export` writes q01/q99 over all frames. Quiet when the wide
  range is what keeps a rare move (a gripper that opens once) in scale, for a parked joint, and below 2x, which is
  normal for LeRobot datasets.
- `integrity.marked_missing` (warning, once per dataset): zeros that the dataset itself marks as "hand not found".

Fixed
- Hand-tracking data: a hand that is out of view is often stored as zeros next to a 0/1 column such as
  `observation.hands.valid`. Those zeros were called dropped messages (which held good episodes out of training), lost
  tracking, or a robot standing still. Zeros that the column does not explain are still reported.
- The advice for averaged q01/q99 said to recompute with current LeRobot. That gives the widest per-episode range
  instead, not the percentiles of all frames, so it now points to `lampic export` only.

## 0.7.1

Fixed
- A sensor log that holds only its column names is now an error (`integrity.sensor_empty`). It used to pass without a
  word.

## 0.7.0

Added
- WebDataset: `.tar` shards of video recordings (video + JSON, with or without sensor CSVs), the format large
  collections from people wearing cameras are shipped in. Videos are read straight from the tar. On Hugging Face,
  `ORG/NAME/FOLDER` or one shard with `--max-episodes N` downloads only those samples, and `--no-video` skips the
  video bytes. New checks: cut-off shards, missing or unreadable files, repeated names and files, JSON that
  disagrees with the video, activity labels that stop before the recording does, sensor logs with backwards time,
  holes, early stops or stuck readings, and the delay and drift between the picture and the gyroscope. Robot
  checks are marked as not run.

Changed
- Videos over about 5 minutes use far less memory while they are checked.

## 0.6.4

Added
- New check: one arm's joints stopped updating (`integrity.arm_stopped_updating`, keep out of training). On a two-arm
  robot, one arm reads bit-for-bit the same values for a whole episode while the other works, and that arm's wrist
  camera shows it moving. A really parked arm still shows sensor noise and its wrist camera barely changes (~20% of
  the picture), so it is not flagged. Without video, the same frozen values repeated in 3+ episodes give a warning
  (`integrity.arm_frozen`). Lampic says what it saw (the joint readings never change), not why.
- The terminal answer starts with a short block: the verdict in words ("FAIL: 5 episodes should come out before
  training"), how many episodes were checked ("14 of 522 episodes checked (a subset)" when only some were), aligned
  counts that add up (fine + worth a look + keep out = checked), recorded time vs time in episodes you can train on,
  the biggest problem and where to look next. The old one-line "FAIL 522 episodes checked ..." read as "all 522 failed".
- Hugging Face downloads say what they are doing ("looking up ... (listing files)", "downloading N files") instead
  of a silent pause of up to a minute on big repos.

Fixed
- Feature names wrapped in an extra list (`"names": [["left_waist", ...]]`) are read, so findings name the joint
  ("left_gripper") instead of "observation.state[6]", and gripper checks know which channel is the gripper.
- A joint that glides smoothly down to exactly 0.0 and back (a gripper closed all the way, a waist passing through
  0) is no longer called a dropped encoder. A dropout jumps to 0.0 from a normal reading.
- macOS: the "Class AVFFrameReceiver is implemented in both ..." lines (PyAV and OpenCV each bundle FFmpeg) and
  numpy's "Mean of empty slice" on one-episode runs no longer print. Neither changed any result.

## 0.6.3

Added
- Lampic tells you when a newer version is on PyPI: "Lampic X is out ... Run: pip install -U "lampic[video]"",
  printed on stderr after the command. It checks at most once a day with a 1 s timeout in the background, so a run
  never waits on it. It stays silent offline, in CI, when output is piped, with `--quiet`, and with
  `LAMPIC_NO_UPDATE_CHECK=1`. The only request is to pypi.org for the public version number.

Fixed
- A channel that is constant in every episode is no longer reported as a dead joint. It is almost always an unused
  or padding channel (a format conversion padded the state, or the robot has no such joint), not a broken sensor.
  It is now `flat.unused_channel` (info). The real risk, a std of 0 in stats.json that turns into NaN in FP16
  training, is still a warning (`flat.zero_std`). `flat.dead_joint` is gone.
- `gripper.polarity_flip` no longer fires on short pieces that start or end mid-grasp, such as pieces cut out of an
  episode around a bad stretch. A piece where the gripper barely moves (under a quarter of a typical episode's
  travel) has no grasp to read the direction from, and a piece where the jaws stand at their own travel limit while
  the command pushes past it is seeing the open end stop, not a flipped close. Whole-episode flips are still caught.

## 0.6.2

Added
- Every finding in quarantine.json carries `training_cost`. "costs success" means a lab test measured a drop in
  policy success from that fault, "no cost seen" means the lab test saw none beyond seed noise, "possible cost"
  means one seed dropped but the others did not, "not measured" means it was not tested. Lab test: ACT on ALOHA
  sim transfer-cube, one fault type in 10 of 50 takes, 3 seeds, 100 rollouts each.
  Findings where a signal means the wrong thing (flipped gripper or command, unit or order mix-ups, swapped
  cameras) also carry `"meaning": true`.
- The summary counts recorded time. `summary.hours` has total, usable, held back and hours with a fault of
  measured cost, and the first line of the terminal answer says how much of the batch is usable.

Changed
- Wrong-meaning faults lead. They are an episode's main hold reason when it has one, their group comes first in the
  terminal and in autopsy.html, and each hold heading says if the fault means the wrong thing and what it cost in
  the lab test. Holds are unchanged, nothing new is held or let through.

## 0.6.1

Added
- `lampic audit ORG/NAME` on a Hugging Face repo that holds several datasets in subfolders audits each one and
  writes the usual batch summary. A folder that fails to load is reported and the others still run. A path such as
  `ORG/NAME/task` still audits just that folder. `--max-episodes` applies to each dataset. A repo with more than 50
  datasets asks for one path at a time instead of downloading them all. A repo of tar archives asks for an
  extracted local copy.
- The quick look that 0.5.8 added for LeRobot mp4 now covers HDF5 images, padded JPEGs and image frames from MCAP
  and image datasets. Each camera gets a look every half second, matched to the nearest joint reading, and a
  suspicious episode gets a full decode.
- `quarantine.json` has a new top-level `not_checked` map. For every episode it lists the check families that did
  not run on it, for example `video` and `lag` for an episode whose video was not decoded. All existing keys keep
  their meaning.

Fixed
- A fixed camera that loses sight of the arm for part of a take, so its picture repeats while the joints move, gets
  the warning `video.static_view` instead of the error `video.frozen` when the picture shows no clear change at
  either end of the repeat. A visible jump, a camera on the arm, a slow move or a camera stuck for at least half
  the take keeps the error.

Tests
- A regression from public DROID 1.0.1 episode 114 (seven reduced frames around the torn frame 138) keeps
  `video.torn_frames` caught.

Measured (Dec 20, cloud box, 18 public datasets, `--max-episodes 20 --video-episodes 5`)
- Held back 47 to 43. Mesa episodes 1, 8, 10 and 18 are warnings now (shoulder camera loses the arm). No episode
  newly held.

## 0.6.0

Fixed
- A gripper or joint command that runs backwards for only part of an episode is now held back (`sign.inverted`).
  Lampic compares how the command and the measured joint move in 2 second windows, after allowing for the usual
  delay between them, and holds an episode with two or more stretches that move the wrong way (one is enough at
  20 fps and above when it is strongly wrong). The message names the longest stretch in seconds.
- When some recording sessions were made with the command flipped, those episodes are held back even when they are
  close to half the dataset. 0.5.8 compared each episode with the dataset median, which sits near zero then. When
  exactly half go each way there is no way to tell which half is right, so no episode is held and the dataset gets
  the warning `sign.dataset_inverted` naming both counts.
- A gripper that closes on something wide is no longer called a unit mix-up. When the measured gripper moves over
  only part of its usual range but its command sweeps 3 or more times further, the episode gets the note
  `gripper.blocked` instead of the error `gripper.scale_mixed`. A gripper logged 10x or more smaller than its
  command stays an error.
- A camera flagged late in one episode (`lag.desync`) is checked against another camera of the same episode whose own
  lag is normal. If the two pictures show the shift, the message says the second camera confirms it. If they move at
  their usual offset, the finding drops one level (error to warning, warning to note). Each camera's usual lag and
  the video frame rate are taken into account.

Measured (Dec 19, cloud box, `--no-video` for the sign check)
- 120 episodes with a flipped gripper command injected into 4 public datasets (whole episode, half, or a 3 s
  stretch, 10 each): 106 held (0.5.8: 43). The one even split (10 of 20 in so100_battery) gets the dataset warning.
  No other episode newly held.
- DROID 1.0.1, 450 episodes, `--full-video`: held back 5 to 3 (episodes 46 and 62 closed on a wide object).
  `lag.desync` warnings 35 to 31, the other 4 now notes.
- 18 public datasets, 20 episodes each, `--video-episodes 5`: the same episodes held as 0.5.8.

Tests
- `tests/test_v060.py`.

## 0.5.8

Fixed
- A plain `pip install lampic` (no video decoder) no longer reads as a clean camera result. The run still checks
  every joint, then says so in four places: a warning line at the start, "(cameras NOT checked)" in the PASS or FAIL
  line, a whole-dataset warning `video.not_checked` in the report and the JSON, and a last line with
  `pip install "lampic[video]"`. With `--fail-on warn` that warning fails the run. `--no-video` stays quiet.
- `lampic export` stops with a clear message when the dataset has video and the decoder is missing. It used to write
  a copy with every camera left out. `--no-video` still exports the joints only.
- Short camera faults outside the video sample are now caught on the default run (LeRobot mp4 video). Each episode
  left out of the sample gets a quick look, one frame every half second for the whole episode. It seeks when key
  frames are close together and decodes straight through when they are far apart. An episode with a blank frame, or
  with two looks in a row that show the same picture while the arm is not parked, is decoded in full (up to
  `--video-episodes` more episodes), and the usual video checks decide on it. Camera roles, swaps, scene changes and
  camera lag are still measured on the sample only. On 50 ALOHA transfer-cube episodes with a 1.5 s black or 2 s
  frozen camera in 10 of them, the default run now holds back 10 of 10 of each (0.5.7: 4 of 10 each), with no clean
  episode held. Default-run time on that clean set went from 8.3 s to 8.9 s (4-core cloud box); on 18 public
  datasets the audit took up to about 30% longer where the quick look sent extra episodes to a full decode.
  On those 18 datasets (20 episodes each, `--video-episodes 5`) the default run holds back 9 more episodes on 3
  datasets, and `--full-video` on 0.5.7 holds back every one of them too.

Tests
- `tests/test_v058.py`.

## 0.5.7

New
- Late commands are held back (`sign.command_lag`). Lampic measures how far each episode's joint commands run ahead
  of the measured motion and holds back episodes whose delay is 0.15 s and 3 or more frames away from the rest of the
  dataset. The report says how many frames to shift the action column. Thresholds `command_lag_s` and
  `command_lag_frames`. On 10 ALOHA transfer-cube episodes with commands 0.3 s late it holds back 10 of 10.

Fixed
- A camera frozen for 1 s or more while the arm moves slowly is now caught (`video.frozen`). A slow arm used to read
  as still, so 8 of 10 two-second freezes passed. Now 10 of 10.
- `spikes.pose_zero` no longer fires on step or velocity actions (Bridge, RT-1 fractal, Kuka, BC-Z, DROID
  conversions), where 0 is a normal pause. On IPEC fractal it went from 21 flags to 0, on IPEC kuka from 27 to 0.
- `video.black` no longer fires on depth cameras (any camera with "depth" in its name).
- `integrity.stuck_zero` and `integrity.zero_episode` find the command by name when the state and action have
  different widths, and skip two-state 0/1 grippers that have no command. About 1,600 false flags gone on RoboCOIN
  humanoid hands (Kuavo 122 to 0, fmb 3 to 0, ur5 12 to 0).
- A camera that behaves unlike its name, with no swapped partner, is now a note, not a warning
  (`schema.camera_role`). On 160 real datasets it was a head camera on a humanoid or mobile base, or a wrist camera
  on an arm that barely moves. A real swap of two camera keys is still an error (`schema.camera_role_swap`).

Tests
- `tests/test_v057.py` and `tests/test_command_lag.py`.

## Earlier

See the release history on PyPI (https://pypi.org/project/lampic/#history).
