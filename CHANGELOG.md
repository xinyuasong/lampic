# Changelog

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
