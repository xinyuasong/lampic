"""A LeRobot sim robot that injects hardware-style faults into chosen takes.

Used to test `lampic watch --record` against the real `lerobot-record` loop:

    lerobot-record --robot.type=faulty_sim --robot.env.type=aloha \
        --robot.fault_takes='[2]' --robot.freeze_camera_s=2.0 --robot.flip_gripper=joint_6.pos ...

A "take" is one recorded attempt (re-recorded attempts count as new takes), numbered from 0.
In a faulty take the camera returns the same frame for `freeze_camera_s` seconds starting at
`freeze_at_s`, and the named gripper's measured position comes back with its sign flipped,
as if the encoder direction were wired backwards. Commands still reach the sim unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from lerobot.robots.config import RobotConfig
from lerobot.robots.sim_robot import SimRobot, SimRobotConfig


@RobotConfig.register_subclass("faulty_sim")
@dataclass
class FaultySimConfig(SimRobotConfig):
    fault_takes: list[int] = field(default_factory=list)
    freeze_camera_s: float = 2.0
    freeze_at_s: float = 2.0
    flip_gripper: str | None = None
    fps: float = 50.0


class FaultySim(SimRobot):
    config_class = FaultySimConfig
    name = "faulty_sim"

    def __init__(self, config: FaultySimConfig):
        super().__init__(config)
        self.config = config
        self._take = -2          # connect() starts one episode before the first recorded take
        self._step = 0
        self._frozen: dict[str, np.ndarray] = {}

    def start_episode(self, seed: int | None = None) -> None:
        super().start_episode(seed)
        self._take += 1
        self._step = 0
        self._frozen = {}

    @property
    def faulty(self) -> bool:
        return self._take in set(self.config.fault_takes)

    def get_observation(self):
        obs = super().get_observation()
        if not self.faulty:
            return obs
        t = self._step / float(self.config.fps)
        if self.config.freeze_at_s <= t < self.config.freeze_at_s + self.config.freeze_camera_s:
            for cam in self.cameras:
                if cam not in self._frozen:
                    self._frozen[cam] = np.array(obs[cam], copy=True)
                obs[cam] = self._frozen[cam]
        if self.config.flip_gripper and self.config.flip_gripper in obs:
            obs[self.config.flip_gripper] = -float(obs[self.config.flip_gripper])
        return obs

    def send_action(self, action):
        out = super().send_action(action)
        self._step += 1
        return out
