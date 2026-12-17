"""A scripted leader arm for LeRobot sims, so lerobot-record can run unattended.

    lerobot-record ... --teleop.type=scripted_aloha

Sends the ALOHA home pose plus slow sinusoidal sweeps on every arm joint and a gripper that
opens and closes every few seconds. The sweeps ramp in over the first second of each take
(a pause of more than 0.1 s between calls starts a new take), the two arms run at
different speeds so their joints are not copies of each other, and each take starts at a
different phase.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

from lerobot.teleoperators.config import TeleoperatorConfig
from lerobot.teleoperators.teleoperator import Teleoperator

# gym-aloha start pose for one arm: waist, shoulder, elbow, forearm_roll, wrist_angle, wrist_rotate, gripper
_HOME = [0.0, -0.96, 1.16, 0.0, -0.3, 0.0, 0.1]
_AMP = [0.35, 0.25, 0.25, 0.3, 0.35, 0.4, 0.0]
_PERIOD_S = [4.0, 5.0, 3.5, 4.5, 3.0, 2.5, 3.0]


@TeleoperatorConfig.register_subclass("scripted_aloha")
@dataclass
class ScriptedAlohaConfig(TeleoperatorConfig):
    fps: float = 50.0
    arms: int = 2


class ScriptedAloha(Teleoperator):
    config_class = ScriptedAlohaConfig
    name = "scripted_aloha"

    def __init__(self, config: ScriptedAlohaConfig):
        super().__init__(config)
        self.config = config
        self._connected = False
        self._i = 0
        self._take_i = 0
        self._last = 0.0

    @property
    def action_features(self) -> dict:
        return {f"joint_{j}.pos": float for j in range(7 * self.config.arms)}

    @property
    def feedback_features(self) -> dict:
        return {}

    @property
    def is_connected(self) -> bool:
        return self._connected

    def connect(self, calibrate: bool = True) -> None:
        self._connected = True

    @property
    def is_calibrated(self) -> bool:
        return True

    def calibrate(self) -> None:
        pass

    def configure(self) -> None:
        pass

    def get_action(self) -> dict[str, float]:
        now = time.perf_counter()
        if now - self._last > 0.1:
            self._take_i = 0
        self._last = now
        t = self._i / self.config.fps
        ramp = min(1.0, self._take_i / self.config.fps)
        self._i += 1
        self._take_i += 1
        act: dict[str, float] = {}
        for arm in range(self.config.arms):
            phase = 0.7 * arm
            speed = 1.0 + 0.37 * arm
            for k in range(7):
                w = 2 * math.pi * speed * t / _PERIOD_S[k] + phase
                if k == 6:
                    v = _HOME[k] + ramp * (0.4 + 0.4 * math.sin(w))
                else:
                    v = _HOME[k] + ramp * _AMP[k] * math.sin(w + 0.3 * k)
                act[f"joint_{7 * arm + k}.pos"] = float(v)
        return act

    def send_feedback(self, feedback: dict) -> None:
        pass

    def disconnect(self) -> None:
        self._connected = False
