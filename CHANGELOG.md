# Changelog

## 0.7.11

A wrist camera that is dead for most of an episode is found in more datasets (`video.frozen`, an error). In a dataset whose
cameras repeat pictures all the time, also when all is well, Lampic didn't look for a camera that is stuck, unless every camera
was. So an episode whose wrist camera showed one picture from start to end passed. Now it is held when a wrist camera gives the
very same picture for half the episode or longer while its own arm moves and another camera goes on. This works for cameras and
joints that both say left or right in their names, and another episode has to show that the camera works.

A joint that is parked in the whole dataset, for example a wrist roll at the end of its range, was an error (a frozen sensor)
when its command wandered by a degree or two and the servo didn't follow. That held back 37 of the 71 episodes of a small
two-arm robot. It is a warning now (`integrity.at_limit`).

## 0.7.10

New faults it finds:

- Joint readings that freeze and then jump (`integrity.froze_then_jumped`, an error). Every joint of an arm reports the same
  number for a second or longer while the command keeps changing, and in the next row they all have jumped. We wrote this
  rule while looking at 43 episodes of `lerobot/droid_1.0.1`. It flags the 18 in which we had seen the fault and none of the 25
  without it. The dataset marks all 18 as successful.
- Rows in which every joint of an arm reads exactly 0 while its gripper still has a normal reading (`spikes.zero_frame`, an
  error). It looks like a lost message. 57 of the first 60 episodes of `lerobot/austin_sirius_dataset` have it. Before, the
  whole row had to be 0, so one normal gripper reading was enough to hide it.
- One-row glitches in joints that are called roll, pitch or yaw, such as the wrist roll of an SO-100. Before, Lampic took these
  joints for the rotation of a hand and skipped them.

Good episodes that are no longer held back:

- An angle can flip from 179.9 to -179.9 degrees and back while the arm hardly moves. That is a warning now and no glitch. A
  policy still sees the jump. The same goes for an SO-101 wrist on LeRobot's scale from -100 to 100.
- Rotation vectors and roll, pitch and yaw can write one rotation in more than one way. When the numbers switch for a few rows
  and the rotation stays the same, that is a warning too.
- `lampic watch` no longer compares the position of a joint with a command that is a speed or a change of position. It also
  finds the command of a joint by its name.

The README now reports a second run of the training test, and one with a camera that was black in most of the takes.

## 0.7.9

**Run the audit again if you used a printed gripper direction, or a formula from `--target`.** When the command stands a
little past open for most of the episode, 0.7.8 and older could print the direction the wrong way round.

New faults it finds:

- With two or more cameras: all of them show one still picture for 2 seconds or longer while the robot moves. A camera that hung was
  missed when the video was compressed again afterwards, or when the cameras are slower than the joints and repeat
  pictures all the time. It is an error when it lasts for the whole episode. A shorter stretch is a warning, because the
  robot may just have been out of view. So is a hang in very small or heavily compressed video (160x120, crf 30 and up),
  where the pictures never come out alike.
- A robot that ignores its command for the whole episode (`idle.command_ignored`, a warning): the command goes somewhere, and
  no joint moves by even 1% of its range. Before, such an episode was fine, or got "still at the start, trim it". That is 7
  of the first 1,500 episodes of `lerobot/droid_1.0.1`.
- An arm that reads the same values for a whole episode while the other arm works. The audit now looks at that arm's own wrist
  camera in every such episode, also in those that the video sample leaves out. When nobody could look at the camera
  (`--no-video`, no video reader, a broken file), it is a warning that names the camera and the episodes. An arm
  that the camera shows at rest is no longer reported. On a robot that drives, or has a lift or a waist that moves,
  the picture changes with the arm at rest too. There the arm is an error when its command clearly moves, a warning when
  the picture changes, and a note when everything looks like a simulator's parked arm.

Good episodes that are no longer held back:

- Two arms that take turns are not "cameras swapped" any more. When the arm that usually rests does the work in this episode,
  and its wrist camera is the one that sees everything move, the names are right. `lampic watch` uses the same rule.
- Grippers whose direction was read the wrong way round, see above.
- A hand that turns slower than its command has no "inverted sign". Its rotation (six numbers) is now compared as one.
  A rotation number whose sign is wrong for only a few seconds can be missed now. For the whole episode it is found.
- Open fingers that read exactly 0 are not a dropped sensor when their command is at 0 in the same moment. This now also
  works when the command has another name (`finger.q_des` for `finger.q`) and another place in the list. Three
  other episodes must show the finger at rest there. A joint that jumps to 0 together with its command lost its
  connection, and is still an error.
- Some drivers report every small reading as exactly 0. Where three other episodes show that, and no command says otherwise,
  a joint that rests at 0 is not a dropped sensor.
- Recordings of an odd shape no longer stop a check for the whole dataset: a joint name without a column, readings or commands
  that only some episodes have, a gripper whose commands are all missing. An episode whose readings or commands have
  fewer or more rows than it has timestamps is an error of that one episode.

Easier to use:

- A folder that Lampic can't read gets an answer that helps. ROS 1 bags and the older ROS 2 `.db3` bags are named, with the
  commands that turn them into `.mcap`. When the dataset is in a subfolder, or one level up, it names that folder. A LeRobot
  dataset without its `meta/info.json` is called incomplete. For other files, it says what Lampic reads and how to bring in
  a format of your own.
- After an audit that holds episodes back, the terminal and the report name the command that writes only the good ones, and the
  options it needs. `lampic export --no-video` now says that the copy is without camera pictures.
- `autopsy.html` starts with what was found and what to do next, in the words of the terminal: "keep out of training" and
  "worth a look". Checks that found nothing are one line. The layout of `quarantine.json` hasn't changed.
- The delay of a camera is said in plain words: how much later or earlier the picture is than in the other episodes, and
  what to look for.

## 0.7.8

- Recordings of a person in LeRobot and the other row formats (head cameras, gloves, hand-held grippers) get three new
  checks: hands that are lost for long (`integrity.hands_lost`, `integrity.hands_unmarked`), gloves, trackers and motion
  sensors that freeze (`integrity.hands_held`, `integrity.pose_held`, `integrity.sensor_stuck`), and a picture that slips against the head's
  gyroscope or pose (`lag.slip`, `lag.timestamps`).
- A column that marks lost hands is now also understood when it is named `hand_mask`, when each hand is only two numbers,
  and in a recording of a person when it doesn't name the hand (`observation.state_valid`).
- New: `lampic safe-copy AUDIT_FOLDER` writes the verdicts of an audit without pictures, paths or names, for someone who may
  not see your data.
- A glove's gesture guess of 0 is no longer called a dropped sensor, and hand-held grippers whose motion sits in
  `observation.pose.*` are no longer called a robot that never moved, or told to cut the part where they move.
- Online WebDatasets could not be read with `huggingface_hub` older than 1.0. They can now.
- `audit` on a computer with little free memory: good videos were called broken when several were read at once. They are
  now tried again with fewer at a time. A video that still can't be read for lack of memory is "not checked", a warning.
- Datasets with cameras and no joints: a picture that stands still for 2 seconds, or for 1 second while another camera
  goes on, is a warning, and the audit says what it can't tell without joints.
- Fewer good episodes are held back or warned about:
  - An arm that creeps slowly at the start or end is no longer called still. Only the part in which nothing moves is reported.
  - A parked arm in a simulator, whose command rests too, is a note and no longer "stopped updating".
  - A robot that waits for a long time and then does its task in a second or two has shown something. It gets a warning.
  - An open finger that reads exactly 0 is no dead sensor, and a finger that isn't used is not on another scale.
  - A stick or trigger that is let go is no jump.
  - Gripper errors need proof. The noise of a gripper that isn't used says nothing about it. A gripper that rests where
    other episodes go too is on their scale. A command that hardly moves says nothing about which way it closes. Jaws
    that haven't started to move yet, or hold something in every grasp, are not called flipped.
- A correct gripper could be called reversed, with a formula for `--target` that turns it round, when every grasp stopped
  at the same wide object. Jaws that haven't started to move yet, or that rest where the command wants them, no longer
  count as a grasp. When the command takes every position on another range than the reading, only
  the moments with the command fully on or off count, and without them Lampic says that the direction is not known.
- Rotations named `w`, `wx`, `wy`, `wz` are recognised, and a change of their sign is reported as that.
- A jump is now called what it is: a command that jumps, a recording that skips, an angle that wraps, or one reading that jumps alone.
- NaN that every episode has is said once, and only the robot's state and command hold the episodes for it.
- New: a hand whose finger readings stopped updating while its commands move (`integrity.hand_not_updating`). Fingers count
  as grippers, and a gripper may stand still, so a set in which every finger reading was dead passed before.
- A finger reading that changes only once or twice in an episode is no longer called swapped with another one.
- A joint that doesn't follow one short push right before the recording ends is still held. The message now says how to
  tell a blocked joint from a dead sensor on the video.
- `setup-check` said OK for setups that are wrong. If you changed your training or eval code by hand and relied on an
  OK, please run it again. The published OpenVLA, OpenPI and GR00T code gets the same verdicts as before.
  - An OK needs two looks now. Lampic reads the OpenVLA, OpenPI or GR00T code in the new way and in the way of 0.7.7, and says
    OK only when both do. When they don't agree it says "cannot tell" and shows what the second look said.
  - OpenVLA, training: a transform that returns a new dictionary, a changed `binarize_gripper_actions`, or a dataset key that
    is given another transform further down the file.
  - OpenVLA, eval: a gripper change around the call of the model, in a function of the script's own, through a view, an
    `out=` or a loop, or behind an `if` that depends on a setting.
  - OpenPI: changes in `AlohaInputs` itself, a second gripper, settings that are not plain values, transforms that
    are not undone on the way out, norm stats with another spread or for fewer joints.
  - GR00T: a gripper change in or above the line that builds the action, and a `modality.json` that names a column past the end.
  - LeRobot: a policy built for another number of joints, cameras that look too much alike to tell, and a checkpoint that
    doesn't say what it was trained on. The new `--train-dataset ID` says it.
- `diff-runs` called two different runs the same, or the same code different:
  - The arm part of an OpenVLA transform and eval script is now compared, not only the gripper.
  - Two folders with the same name, two revisions of a dataset, a state that comes from another column, and stats that
    only one run has (or that are infinite) are differences.
  - The same code a few lines further down is no longer a difference.
- `watch`: with `--fail-on warn`, a crash in one of Lampic's own checks could throw a good take away. Such a take is kept now.
  Joint names with brackets, such as `arm[left]`, are shown whole and can't stop the watch.
- Zarr: actions and states with more than 64 columns are read, `agent_pos` and `proprio` count as the robot's state, and
  arrays or rows that are not checked are named. A set whose only signal is a gripper is no longer held for reading 0.
- HDF5: when readings have different lengths, that is now an error, and the rest is still checked. Before, the whole state was
  left out without a word.
- A name for `--out` that Windows can't use is refused before the work starts, not after it.
- A camera that runs at another rate than the rows (30 pictures a second beside 50 rows) lost no frames. When `info.json`
  gives that rate and the video keeps it, the pictures are counted by the clock, and one warning (`video.frame_rate`) says
  that LeRobot's loader needs a larger `tolerance_s` for such a dataset. Pictures that are really missing are still an error.

## 0.7.7

A second security release, from our own tests of 0.7.6. Please update if you check data or policies that somebody else
made, above all on Windows.

- Checking an online dataset by its name: a file with a made-up name could be saved outside the download folder on
  Windows, or make Windows contact another computer and offer it your sign-in. This was possible for the `.tar` files of
  a WebDataset, and with an older `huggingface_hub` for other files too. Every name from outside now goes through one
  check that follows the rules of Windows, Mac and Linux, however the name is joined to a folder.
- `setup-check` and `diff-runs`: a LeRobot policy could do the same with the version (`revision`) of its training set,
  and with an older `huggingface_hub` with the name of its stats file. A version that git would not allow as a name is
  refused now wherever it comes from, `--revision` too, and `setup-check` says CANNOT TELL for what it needs that data
  for.
- HDF5: when one file linked to some recordings of another file in the same folder (a `val.hdf5` that points into
  `train.hdf5`), the other recordings of that file were left out without a word, since 0.7.4. Each recording is now
  checked once. If your folder has such files, please run the audit again. A recording without joints that shares, say, a
  calibration with another file is now reported too, where it used to be left out.
- Lampic now asks for `huggingface_hub` 0.25 or newer. With 0.23 and 0.24 it could not read online files.
- README: what an OK from `setup-check` does not cover.

## 0.7.6

A security release. Please update if you check data or policies that somebody else made.

- A video file that is really a playlist or a stream description could make Lampic open a file, a port or, on Windows,
  a network share that the dataset picked. Lampic now opens only video containers. A Zarr array's `dimension_separator`
  could do the same, and only `.` and `/` are accepted now.
- `setup-check` and `diff-runs` contacted the web address or network share that a LeRobot policy gave as the name of its
  training set. The name is shown now but not opened, and `setup-check` says CANNOT TELL for what it needs that data
  for. If the training set really is there, give it as the dataset yourself. `diff-runs` could also read a stats file
  outside the policy folder, and ignores it now.
- Files of a Hugging Face dataset whose names lead out of the download folder are refused with every version of
  `huggingface_hub`. The newest ones already did this.
- With `HF_HUB_OFFLINE=1`, a folder name that is not here says that it was not looked up on Hugging Face.
- New tests watch every connection and every written file while Lampic checks a local folder. It makes no connection, and
  writes only where `--out` says.

## 0.7.5

- `watch <folder>` beside `lerobot-record`: good takes of a LeRobot v3 dataset were marked FAIL with "Parquet magic
  bytes not found in footer", because LeRobot keeps its files open until the recording ends. They are now checked
  after that, and a watch that ends before the recorder says which takes it did not check. If you threw takes away
  because of this message, please check them again with `lampic audit`. `watch --record` was not affected.
- Robots that move are no longer called "not moving" because of a joint name such as `robot_q_current`, or because only
  one joint of many (a lift, say) is moving. If an audit called a humanoid or a robot with a lift still, run it again.
  Sudden jumps in joints named like `robot_q_current` are now reported. They were skipped before.
- `export`: an episode whose timestamps don't start at 0, with a video that has one picture more or less than rows, got
  its last picture in every row. An export that was stopped half way can be replaced with `--overwrite` again, and the
  next export names the folder that a stopped `--overwrite` left behind.
- `export` keeps AV1 video as AV1. It used to write H.264, and LeRobot then refused to merge the export with a new
  recording of the same robot. Other videos are still written as H.264.
- `export --quarantine` refuses verdicts of another dataset from audits before 0.7.3 too, by the name of the dataset.
- `audit`: when nothing could be read, verdicts of an earlier audit in the same folder are renamed to
  `quarantine.previous.json`, so that `lampic report` no longer accepts episodes because of them.
- `report` on a batch reads no file outside the audit folder.
- HDF5: one task text per row is kept. It used to become "default".
- HDF5: a clock that counts from when the computer or camera was switched on could be read 1000 times too slow or more,
  and good takes were then called "not moving". A folder can be typed in any capitals, or reached through a link, when
  its files link to each other by full path. An index file, an episode that others link to, or a dead link that
  Lampic doesn't need no longer costs episodes. Two more spellings of a link to a file elsewhere are refused.
- MCAP: a take whose commands are missing for more than half of its length fails. Commands or joint readings that stop
  while the robot moves on are named, and when one arm stops reporting, what the other arm did is kept. Two arms
  called `arm_l` and `arm_r` get their own joint names.
- Four faults that 0.7.3 and 0.7.4 missed are found again: an arm that never moves, in a dataset where a joint that is
  never used flickers a little; a frozen encoder when the arm follows its commands 0.2 seconds late or more, or when
  the commands have names of their own such as `elbow.cmd`; and a gripper that rests on another scale in one episode.
- A gripper with a name like `left_joint_6` that closes on an object is no longer called a frozen sensor. Lampic now
  tells such a joint by what it does, stopping at the same width in several episodes while its command goes on, and
  `--gripper NAME` counts for this check too. A gripper that rests closed is not called another scale any more.
- Fewer good episodes are held back. If `audit` failed a dataset because of one of these, run it again:
  - Columns that hold a table per frame, such as a 3x1x1 or 5x3 shape, could be called unreadable. A shape of `[-1]`
    in `info.json` was called a wrong size.
  - A torque of 0 is a reading, not a dead sensor. Hand positions of 0 are no lost message when a column such as
    `observation.hand_valid` says that the hand was not found.
  - A walking command that hops around 0 at the edge of a joystick's dead zone, or a short push on that stick, is no fault.
  - A joint that stops while its command goes on, and later moves on from the same place, gets a warning that it was
    blocked. A sensor that comes back somewhere else is still called frozen.
  - Two quaternions in one column are read one by one. `gripper` and `gripper_cmd` count as one joint.
- A label or log column without values, such as `complementary_info.progress`, is a warning. It used to fail every episode.
- A few black pictures at the start or end of an episode, less than a second, are a warning that says how much to cut.
  They used to fail the episode, and `watch` called the take bad while the camera was still waking up.
- A joint stream faster than 50 Hz that is a few hundredths of a second late now and then gets a warning. It used to fail.
- RLDS: episodes that a shard lacks are named, by the counts in `dataset_info.json`.
- Zarr: a store that leaves out its all-zero chunks, as zarr 3 does, is no longer called incomplete. A missing chunk is
  still an error when the rows right next to it are not zeros.
- A cut-off `.mkv` or `.webm` video is an error, like a cut-off `.mp4`.
- Windows: an export waits up to 2 seconds when another program, such as a virus scanner, holds one of its files, and
  `watch` lets go of a take's video once the take is checked, so the take can be deleted right away.

## 0.7.4

- `export`: LeRobot's own tools now work on an exported dataset. `lerobot-edit-dataset` stopped with
  `KeyError: 'meta/episodes/chunk_index'` when it deleted, split or merged episodes, and recording could not continue
  in one. Every episode now also has its own statistics, which these tools add up for the new dataset. Export again to
  get a dataset they can edit. Older exports still open and read as before.
- `watch` on Windows: a recorder that replaces `meta/info.json` or `meta/episodes.jsonl` could be refused, because
  `watch` opened those files several times a second. It now opens them once after each change. LeRobot writes these
  files in place, so its recordings were not affected.

## 0.7.3

A review of all of Lampic's code, with over 400 new tests. Please update if you run Lampic on datasets or training
code you did not write yourself, or use `lampic export --overwrite`.

Security
- `setup-check` could be made to run code from the training repository it reads. It now replays plain array code
  only, with limits on size, and stops with file and line at anything else.
- An HDF5 file can point at any other file on your computer, and `export` would copy what it found there into the
  new dataset. Such files are now refused. Links to other files inside the dataset folder still work.
- Paths in `info.json`, camera names and `gs://` file names can no longer leave the dataset, export or cache folder.
- `lampic report` rebuilds the pictures of an audit instead of copying their HTML.

Export
- `--overwrite` keeps the old export until the new one is complete, so replacing needs room for both. It refuses a
  link, a folder that holds no dataset, and the source under another name.
- Task text is kept, also when it changes inside an episode. It used to become "default" for some formats.
- Pictures keep their place in time: a camera that is slower than the joints, starts late or has a hole is no longer
  shifted. Two cameras never share a folder, and a LeRobot camera called `observation.image` keeps that name.
- Unreadable episodes count as dropped, and verdicts from another dataset, or from before it was edited, are
  refused.

Audit
- A check that could not run now fails the gate. It used to be a note under a PASS.
- New errors: timestamps that are NaN or infinite, an fps in `info.json` that is not a frame rate, stats that are
  not numbers, an episode without commands, a camera without pictures, a video file that was cut off, asking for an
  episode that does not exist.
- New warnings: episodes with different frame rates, a clock of the wrong length, a frame rate that an HDF5 file
  does not give (30 Hz was assumed without a word), a `--gripper` name that is not in the data, a robot that moves
  very slowly.
- MCAP: both arms of a two-arm recording are read. Topics that were not read are named. A command that starts late
  no longer condemns the recording.
- A damaged file, shard or chunk costs its own episode and not the whole audit, and the others keep their numbers.
- Fewer false alarms: commands that are not positions (velocities, steps) are no longer compared with positions as
  if they were, using the gripper more than usual is not another scale, and 60 fps and 30 fps episodes are each
  judged at their own rate.
- Without a network, Lampic says so within seconds and does not blame the dataset.

Setup-check
- Every line between the model's output and `env.step` is replayed, for OpenVLA, OpenPI and GR00T. An added flip, or
  a helper you wrote yourself, used to be missed or blamed on the wrong line.
- Missing numbers in the recording are left out and mentioned. They used to be blamed on the code.
- New verdict GRIPPER LOST: the training code cuts the gripper off, or squeezes open and closed into one value.
- `--stock` notices a changed checkout, moves to newer versions, and never deletes a folder it did not make.

Diff-runs
- Every setting that differs is shown. Observation steps, optimizer epsilon, picture augmentation, lists and edits
  to `config.json` used to be left out.
- Checkpoints are compared by their weights. Two different local folders used to be called the same.
- A setting that neither run records, or only one, is "not compared" and not "same" or "differs". Exit code 2 when
  nothing differs but half or more of the settings could not be compared.
- Misspelled keys in a run file are named.

Watch
- A take is read once it is complete, and takes that finish while the recorder shuts down are read too.
- One bad take no longer fails the good ones after it. Each take gets the same joint checks as an audit.
- An error inside Lampic never costs a recording.
- The command for removing discarded takes now writes a copy without them beside the dataset. As printed before, it left
  the dataset unchanged and put the copy in LeRobot's cache folder. It can be pasted whatever the folder is called, on
  Windows too.

Report
- The acceptance report follows the verdict of the audit, also for problems of the whole dataset and with `--fail-on
  warn`, and says which accepted episodes had no camera check.
- Held episodes are listed under what is wrong with them. Missing files, broken clocks and NaN values used to be listed
  under names such as "Broken or mislabelled columns".
- JSON output is valid JSON when a number is not finite.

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
