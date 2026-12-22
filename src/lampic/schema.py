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

    def to_json(self) -> dict[str, Any]:
        d = {
            "check": self.check,
            "code": self.code,
            "severity": self.severity,
            "message": self.message,
        }
        for k in ("episode", "joint", "camera", "value"):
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
    compress_len: np.ndarray | None = None           # optional per-frame byte lengths for padded ALOHA JPEGs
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

    @property
    def length(self) -> int:
        return int(len(self.t))

    @property
    def state(self) -> np.ndarray | None:
        return self.signals.get("observation.state")

    @property
    def action(self) -> np.ndarray | None:
        return self.signals.get("action")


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


@dataclass
class VideoFeatures:
    camera: str
    kind: str                       # "mp4" | "frames" | "hdf5"
    t: np.ndarray                   # seconds on the episode clock, per decoded frame
    luma: np.ndarray                # mean gray level per frame (0-255)
    luma_std: np.ndarray
    diff: np.ndarray                # mean abs difference to the previous frame (0 for first)
    flow: np.ndarray                # mean optical-flow magnitude to the previous frame (px)
    expected: int | None            # frames we expected for this episode (data rows)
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
