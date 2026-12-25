"""Plain data containers shared by loaders, checks and reports."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

ERROR = "error"
WARN = "warn"
INFO = "info"
SEVERITY_RANK = {INFO: 0, WARN: 1, ERROR: 2}


@dataclass
class Finding:
    check: str                      # one of the 8 check families
    code: str                       # e.g. "video.frozen"
    severity: str                   # error | warn | info
    message: str
    episode: int | None = None      # None = dataset-level finding
    frames: tuple[int, int] | None = None   # inclusive frame range inside the episode
    joint: str | None = None
    camera: str | None = None
    value: float | None = None
    thumbs: list[tuple[int, bytes]] = field(default_factory=list)  # (frame, jpeg) evidence
    episodes: list[int] | None = None       # the episodes a dataset-level finding comes from, where that is known

    def to_json(self) -> dict[str, Any]:
        d = {
            "check": self.check,
            "code": self.code,
            "severity": self.severity,
            "message": self.message,
        }
        for k in ("episode", "episodes", "joint", "camera", "value"):
            v = getattr(self, k)
            if v is not None:
                d[k] = v
        if self.frames is not None:
            d["frames"] = [int(self.frames[0]), int(self.frames[1])]
        return d


@dataclass
class VideoRef:
    """Where one camera's frames for one episode live."""

    key: str
    kind: str                       # "mp4" | "frames" | "hdf5"
    path: str | None = None         # mp4 or hdf5 file
    from_ts: float = 0.0            # segment start inside the mp4 (LeRobot v3 packs episodes)
    to_ts: float | None = None
    frames: list[tuple[float, bytes]] | None = None  # (t seconds on episode clock, encoded image)
    dataset_path: str | None = None                  # HDF5 dataset path inside `path`
    timestamps: np.ndarray | None = None             # optional per-frame timestamps (seconds on episode clock)


@dataclass
class Episode:
    index: int
    fps: float
    t: np.ndarray                   # seconds, episode clock, one per row
    frame_index: np.ndarray | None
    signals: dict[str, np.ndarray]  # feature -> (T, D) float64
    names: dict[str, list[str]]
    videos: list[VideoRef]
    expected_length: int | None = None   # length claimed by metadata
    load_findings: list[Finding] = field(default_factory=list)
    # recordings of a person with a camera (WebDataset); a robot episode leaves these empty
    sidecar: dict[str, Any] = field(default_factory=dict)       # the recording's JSON description
    seconds: float = 0.0                                        # how long the video lasts
    turn: tuple[np.ndarray, np.ndarray] | None = None           # (seconds on the video clock, turn rate in rad/s)
    fingerprint: str | None = None                              # equal for two copies of one video file
    tasks: list[str] = field(default_factory=list)              # what the robot was told to do, in order of use
    task_row: np.ndarray | None = None                          # per row, which of `tasks` (None: the first, always)

    def __post_init__(self):
        for key, x in self.signals.items():     # every channel has a name, so a finding can always say which one it is
            names = self.names.get(key) or []
            if getattr(x, "ndim", 0) == 2 and len(names) < x.shape[1]:
                self.names = {**self.names, key: [*names, *(f"{key}[{j}]" for j in range(len(names), x.shape[1]))]}

    @property
    def length(self) -> int:
        return int(len(self.t))

    @property
    def state(self) -> np.ndarray | None:
        return self.signals.get("observation.state")

    @property
    def action(self) -> np.ndarray | None:
        return self.signals.get("action")


def tasks_per_row(texts: list[str]) -> tuple[list[str], np.ndarray | None]:
    """Episode.tasks and Episode.task_row from one task text per row."""
    number: dict[str, int] = {}
    row = [number.setdefault(t, len(number)) for t in texts]
    return list(number), np.array(row) if len(number) > 1 else None


@dataclass
class Dataset:
    root: str
    fmt: str                        # "lerobot" | "mcap" | "hdf5" | "rlds" | "zarr" | "webdataset"
    version: str
    fps: float
    episodes: list[Episode]
    stats: dict[str, dict[str, np.ndarray]] = field(default_factory=dict)
    features: dict[str, Any] = field(default_factory=dict)
    load_findings: list[Finding] = field(default_factory=list)
    robot_type: str | None = None
    episode_labels: dict[int, str] = field(default_factory=dict)  # e.g. mcap/hdf5 file names
    total_episodes: int | None = None   # episodes the source says it holds (a subset may be loaded)
    partial_source: bool = False        # only some episodes were fetched and the source's total is unknown
    grippers: list[str] | None = None   # the joints that --gripper names


@dataclass
class VideoFeatures:
    camera: str
    kind: str                       # "mp4" | "frames" | "hdf5"
    t: np.ndarray                   # seconds on the episode clock, per decoded frame
    luma: np.ndarray                # mean gray level per frame (0-255)
    luma_std: np.ndarray
    diff: np.ndarray                # mean abs difference to the previous frame (0 for first)
    flow: np.ndarray                # mean optical-flow magnitude to the previous frame (px)
    expected: int | None            # frames we expected for this episode (data rows, or by the clock when own_fps is set)
    errors: list[str] = field(default_factory=list)
    thumbs: dict[int, bytes] = field(default_factory=dict)   # frame -> jpeg, candidates only
    strip: list[tuple[int, bytes]] = field(default_factory=list)  # evenly spaced jpegs
    mean_img: np.ndarray | None = None   # 12x16x3 average picture over the episode (camera fingerprint)
    flow_cells: np.ndarray | None = None  # (n, 16) flow magnitude per 4x4 grid cell
    flow_coh: np.ndarray | None = None    # (n,) |mean flow vector| / mean |flow|: ~1 = whole view slides
    changed_px: np.ndarray | None = None  # (n,) share of pixels that changed since the previous frame
    torn: list[tuple[int, int]] = field(default_factory=list)  # (first frame, length) of torn bursts, see video_decode
    changing: float | None = None         # share of pixels whose brightness changes over the episode
                                          # (fixed camera: the arm's region; camera on the arm: ~all)
    own_fps: float | None = None          # the camera's rate, when it isn't one picture per data row
    same_since: np.ndarray | None = None  # (n,) the first frame of the stretch in which nothing in the picture changes, see video_decode


def declared_camera_fps(features: dict[str, Any], camera: str) -> float | None:
    """The frame rate a LeRobot dataset gives for CAMERA in info.json, None when it gives none."""
    said = camera_info(features, camera).get("video.fps")
    ok = isinstance(said, (int, float)) and not isinstance(said, bool) and 0 < said < 1e4
    return float(said) if ok else None


def camera_info(features: dict[str, Any], camera: str) -> dict[str, Any]:
    """What a LeRobot dataset says about the videos of CAMERA. The key has two spellings."""
    info = (features or {}).get(camera)
    if not isinstance(info, dict):
        return {}
    return {k: v for part in ("info", "video_info") if isinstance(info.get(part), dict) for k, v in info[part].items()}
