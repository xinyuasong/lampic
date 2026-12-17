# Lampic Regression Matrix

Runs the verified `setup-check` (4a, 4b) and `audit` (4c) regression rows defined in `matrix.yaml`.

## Setup

Prepare the pinned upstream checkouts (`openvla`, `openvla-oft`, `openvla-mini`) and broken variants:

```bash
python tools/regression/setup_checkouts.py
```

By default checkouts are cached under `~/.cache/lampic-regression/checkouts` (override with `--cache-dir`).

## Run

Run the full matrix (auto-runs `setup_checkouts.py` if the cache is missing):

```bash
python tools/regression/run.py
```

Useful flags:

- `--only 4a-01,4a-16,4c-stacking-novideo`: run specific row IDs
- `--group 4a,4b`: run only selected sections
- `--offline`: set `HF_HUB_OFFLINE=1` and skip rows whose datasets are not cached locally
- `--cache-dir PATH`: use a custom checkout cache directory

Exit code is `0` if every non-skipped row passes (or is marked `known_unreproduced`), and `1` if any row fails.
