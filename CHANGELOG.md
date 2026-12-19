# Changelog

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
