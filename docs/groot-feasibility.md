# GR00T setup-check feasibility note

Checked against `NVIDIA/Isaac-GR00T` commit `83485ee` (`83485ee431d67abd90f3d7032e917df368bef05f`).

## Where the gripper is touched between dataset and `env.step`

1. **Dataset schema (`meta/modality.json`, reference copy `examples/LIBERO/modality.json:30-55`)**
   - Maps named action groups (`x`, `y`, `z`, `roll`, `pitch`, `yaw`, `gripper`) to column slices.
   - For LIBERO, `action.gripper` is `{"start": 6, "end": 7}` (a 1-D slice at index 6) and `state.gripper` is `{"start": 6, "end": 8}`.
   - **Readable without torch:** yes (plain JSON).

2. **Embodiment / modality config (`gr00t/configs/data/embodiment_configs.py:26-362`)**
   - `MODALITY_CONFIGS` lists `modality_keys` and per-key `ActionConfig(rep=ActionRepresentation.ABSOLUTE|RELATIVE, ...)`.
   - Gripper keys use `ActionRepresentation.ABSOLUTE`.
   - **Readable without torch:** partially (AST-readable for built-in dict entries, but custom user configs and runtime `ModalityConfig` subclasses can import `torch` / `gr00t` modules dynamically).

3. **Training-side data transforms (`gr00t/data/transform/` and dataset loaders)**
   - Normalization, state/action transforms, and embodiment-specific processors are composed in PyTorch dataset pipelines and subclass `ModalityTransform` (`torch.Tensor` operations).
   - **Readable without torch:** no — replaying arbitrary `torch` transform pipelines without importing `torch` would require guessing.

4. **LIBERO deploy / eval wrapper (`gr00t/eval/sim/LIBERO/libero_env.py`)**
   - `normalize_gripper_action(action, binarize=True)` (`libero_env.py:68-85`): maps `[0, 1]` to `[-1, +1]` via `2 * x - 1` and binarizes with `np.sign`.
   - `invert_gripper_action(action)` (`libero_env.py:88-95`): multiplies `action[..., -1]` by `-1.0`.
   - `LiberoEnv.step(action)` (`libero_env.py:170-185`): concatenates `action.x .. action.gripper` into `action_vector`, runs `normalize_gripper_action(action_vector)` (line 183) then `invert_gripper_action(action_vector)` (line 184), and passes `action_vector` to `self._env.step(action_vector)` (line 185).
   - **Readable without torch:** yes — pure NumPy functions, replayed directly from the user's `libero_env.py` with `lampic.setupcheck.pyreplay`.

## What Lampic checks (and what returns exit 2)

- **Checked (`--stack groot`):**
  - Reads `meta/modality.json` from the dataset (or the GR00T repo's `examples/LIBERO/modality.json` if explicitly noted) to locate `action.gripper` (`start:end`).
  - Measures which recording value closes vs opens the gripper from the data physics.
  - Replays the gripper calls in `gr00t/eval/sim/LIBERO/libero_env.py` (`LiberoEnv.step`) on the recording's closing and opening values to verify what `self._env.step` receives against LIBERO's convention (`-1` open, `+1` close).
  - Always states **`train side not checked`** (because GR00T's training transforms require `torch`).
- **Returns exit 2 (`CANNOT TELL`):**
  - Missing `gr00t/eval/sim/LIBERO/libero_env.py`, non-LIBERO env with no readable deploy wrapper, unreplayable edits in `libero_env.py`, or missing/ambiguous gripper direction in the recording.
