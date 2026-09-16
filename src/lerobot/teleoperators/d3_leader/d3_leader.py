# Copyright 2025 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import logging
import time
from typing import Any

import carm

from lerobot.utils.errors import DeviceNotConnectedError

from ..teleoperator import Teleoperator
from ..utils import TeleopEvents
from .config_d3_leader import D3LeaderConfig

logger = logging.getLogger(__name__)

NUM_JOINTS = 7


class D3Leader(Teleoperator):
    """D3 dual-arm leader teleoperator using carm.CArmDualBot."""

    config_class = D3LeaderConfig
    name = "d3_leader"

    def __init__(self, config: D3LeaderConfig):
        super().__init__(config)
        self.config = config
        self.arm = carm.CArmDualBot(self.config.addr)
        time.sleep(1.0) 
        #self.arm.set_ready()

    @property
    def action_features(self) -> dict[str, type]:
        if self.config.move_mode == "joint":
            motors = []
            motors += [f"joint{i}_left" for i in range(NUM_JOINTS)]
            motors.append("gripper_left")
            motors += [f"joint{i}_right" for i in range(NUM_JOINTS)]
            motors.append("gripper_right")
            return {m: float for m in motors}

        elif self.config.move_mode == "pose":
            motors = [
                "tx_left", "ty_left", "tz_left",
                "qx_left", "qy_left", "qz_left", "qw_left",
                "gripper_left",
                "tx_right", "ty_right", "tz_right",
                "qx_right", "qy_right", "qz_right", "qw_right",
                "gripper_right",
            ]
            return {m: float for m in motors}

        elif self.config.move_mode == "both":
            motors = {f"joint{i}_left": float for i in range(NUM_JOINTS)}
            motors.update({f"{k}_left": float for k in ["tx", "ty", "tz", "qx", "qy", "qz", "qw"]})
            motors["gripper_left"] = float
            motors.update({f"joint{i}_right": float for i in range(NUM_JOINTS)})
            motors.update({f"{k}_right": float for k in ["tx", "ty", "tz", "qx", "qy", "qz", "qw"]})
            motors["gripper_right"] = float
            return motors

        else:
            raise ValueError(f"Invalid move_mode: {self.config.move_mode}")

    @property
    def feedback_features(self) -> dict[str, type]:
        return {}

    @property
    def is_connected(self) -> bool:
        return self.arm is not None

    def connect(self, calibrate: bool = True) -> None:
        logger.info(f"{self} connected.")

    @property
    def is_calibrated(self) -> bool:
        return True

    def calibrate(self) -> None:
        pass

    def configure(self) -> None:
        pass

    def setup_motors(self) -> None:
        pass

    def get_action(self) -> dict[str, float]:
        if not self.is_connected:
            raise DeviceNotConnectedError(f"{self} is not connected.")

        action = {}

        if self.config.move_mode == "joint":
            start = time.perf_counter()
            action.update({f"joint{i}_left": val for i, val in enumerate(self.arm.get_left_plan_joint_pos())})
            action["gripper_left"] = self.arm.get_left_plan_gripper_pos()
            dt_ms = (time.perf_counter() - start) * 1e3
            logger.debug(f"{self} read left arm action: {dt_ms:.1f}ms")

            start = time.perf_counter()
            action.update({f"joint{i}_right": val for i, val in enumerate(self.arm.get_right_plan_joint_pos())})
            action["gripper_right"] = self.arm.get_right_plan_gripper_pos()
            dt_ms = (time.perf_counter() - start) * 1e3
            logger.debug(f"{self} read right arm action: {dt_ms:.1f}ms")

        elif self.config.move_mode == "pose":
            start = time.perf_counter()
            pose_left = self.arm.get_left_plan_cart_pose()
            action.update({f"{k}_left": v for k, v in zip(["tx", "ty", "tz", "qx", "qy", "qz", "qw"], pose_left)})
            action["gripper_left"] = self.arm.get_left_plan_gripper_pos()
            dt_ms = (time.perf_counter() - start) * 1e3
            logger.debug(f"{self} read left arm pose action: {dt_ms:.1f}ms")

            start = time.perf_counter()
            pose_right = self.arm.get_right_plan_cart_pose()
            action.update({f"{k}_right": v for k, v in zip(["tx", "ty", "tz", "qx", "qy", "qz", "qw"], pose_right)})
            action["gripper_right"] = self.arm.get_right_plan_gripper_pos()
            dt_ms = (time.perf_counter() - start) * 1e3
            logger.debug(f"{self} read right arm pose action: {dt_ms:.1f}ms")

        elif self.config.move_mode == "both":
            start = time.perf_counter()
            action.update({f"joint{i}_left": val for i, val in enumerate(self.arm.get_left_plan_joint_pos())})
            pose_left = self.arm.get_left_plan_cart_pose()
            action.update({f"{k}_left": v for k, v in zip(["tx", "ty", "tz", "qx", "qy", "qz", "qw"], pose_left)})
            action["gripper_left"] = self.arm.get_left_plan_gripper_pos()
            dt_ms = (time.perf_counter() - start) * 1e3
            logger.debug(f"{self} read left arm both action: {dt_ms:.1f}ms")

            start = time.perf_counter()
            action.update({f"joint{i}_right": val for i, val in enumerate(self.arm.get_right_plan_joint_pos())})
            pose_right = self.arm.get_right_plan_cart_pose()
            action.update({f"{k}_right": v for k, v in zip(["tx", "ty", "tz", "qx", "qy", "qz", "qw"], pose_right)})
            action["gripper_right"] = self.arm.get_right_plan_gripper_pos()
            dt_ms = (time.perf_counter() - start) * 1e3
            logger.debug(f"{self} read right arm both action: {dt_ms:.1f}ms")

        else:
            raise ValueError(f"Invalid move_mode: {self.config.move_mode}")

        return action

    def send_feedback(self, feedback: dict[str, float]) -> None:
        # TODO: Implement force feedback if needed.
        raise NotImplementedError

    def disconnect(self) -> None:
        if not self.is_connected:
            DeviceNotConnectedError(f"{self} is not connected.")

        self.arm = None
        logger.info(f"{self} disconnected.")
