#!/usr/bin/env python

# Copyright 2024 The HuggingFace Inc. team. All rights reserved.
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
from functools import cached_property
from typing import Any

import numpy as np

import carm

from lerobot.cameras.utils import make_cameras_from_configs
from lerobot.motors import Motor, MotorCalibration, MotorNormMode
from lerobot.motors.feetech import (
    FeetechMotorsBus,
    OperatingMode,
)
from lerobot.utils.errors import DeviceAlreadyConnectedError, DeviceNotConnectedError

from ..robot import Robot
from ..utils import ensure_safe_goal_position
from .configuration_a3 import A3RobotConfig, ArmConfig

logger = logging.getLogger(__name__)


class A3Robot(Robot):

    config_class = A3RobotConfig
    name = "a3_robot"

    def __init__(self, config: A3RobotConfig):
        super().__init__(config)
        self.config = config

        # Whether this robot is being used for policy inference (True) or
        # data collection (False). Affects how `send_action` interprets
        # `move_mode == "both"`: collection -> drive joint targets only;
        # inference -> raise an error (use "joint" or "pose" instead).
        self._inference_mode: bool = False

        if len(self.config.addr) == 1:
            self.config.is_dual_arm = False
            print("Single arm mode.")
        elif len(self.config.addr) == 2:
            self.config.is_dual_arm = True
            print("Dual arm mode.")
        else:
            raise ValueError("config.addr must contain one or two addresses.")

        self.cameras = make_cameras_from_configs(config.cameras)

        if not self.config.is_dual_arm:
            self.arm = carm.CArmSingleCol(next(iter(self.config.addr.values())))
            self.arm.set_ready()

            self.arm.set_gripper(0.08, 10)
            init_joint_pos = [0.025119, 1.50232, -1.66991, -0.017738, 1.36816, 0.084498]
            self.arm.move_joint(init_joint_pos, desire_time=2, is_sync=True)
            time.sleep(0.5)

        else:
            self.left_arm = carm.CArmSingleCol(self.config.addr["left"])
            self.right_arm = carm.CArmSingleCol(self.config.addr["right"])
            self.left_arm.set_ready()
            self.right_arm.set_ready()

            self.left_arm.set_gripper(0.08, 10)
            init_joint_pos_left = [0.025119, 1.50232, -1.66991, -0.017738, 1.36816, 0.084498]
            self.left_arm.move_joint(init_joint_pos_left, desire_time=2, is_sync=True)
            time.sleep(0.5)

            self.right_arm.set_gripper(0.08, 10)
            init_joint_pos_right = [0.025119, 1.50232, -1.66991, -0.017738, 1.36816, 0.084498]
            self.right_arm.move_joint(init_joint_pos_right, desire_time=2, is_sync=True)
            time.sleep(0.5)

    def _get_arm_cfg(self, side: str = "single") -> ArmConfig:
        """Get the arm config for the given side."""
        if side == "left":
            return self.config.left_arm
        elif side == "right":
            return self.config.right_arm
        else:
            return self.config.arm

    def set_inference_mode(self, inference_mode: bool) -> None:
        """Toggle inference vs data-collection behavior for `send_action`.

        - In data collection mode (False), `move_mode == "both"` will drive the
          arm using only the joint part of the action.
                - In inference mode (True), `move_mode == "both"` is rejected and the
                    caller must use either "joint" or "pose".
        """
        self._inference_mode = bool(inference_mode)

    @property
    def _motors_ft(self) -> dict[str, type]:
        if not self.config.is_dual_arm:
            arm_cfg = self.config.arm
            if self.config.move_mode == "joint":
                if arm_cfg.enable_gripper:
                    motors = [f"joint{i}" for i in range(6)] + ["gripper"]
                    return {m: float for m in motors}
                else:
                    motors = [f"joint{i}" for i in range(6)]
                    return {m: float for m in motors}
            elif self.config.move_mode == "pose":
                if arm_cfg.enable_gripper:
                    return {m: float for m in ["tx", "ty", "tz", "qx", "qy", "qz", "qw", "gripper"]}
                else:
                    return {m: float for m in ["tx", "ty", "tz", "qx", "qy", "qz", "qw"]}
            elif self.config.move_mode == "both":
                motors = {f"joint{i}": float for i in range(6)}
                motors.update({m: float for m in ["tx", "ty", "tz", "qx", "qy", "qz", "qw"]})
                if arm_cfg.enable_gripper:
                    motors["gripper"] = float
                return motors
            else:
                raise ValueError(f"Invalid move_mode: {self.config.move_mode}")
        else:
            left_cfg = self.config.left_arm
            right_cfg = self.config.right_arm
            if self.config.move_mode == "joint":
                motors = []
                motors += [f"joint{i}_left" for i in range(6)]
                if left_cfg.enable_gripper:
                    motors.append("gripper_left")
                motors += [f"joint{i}_right" for i in range(6)]
                if right_cfg.enable_gripper:
                    motors.append("gripper_right")
                return {m: float for m in motors}
            elif self.config.move_mode == "pose":
                motors = ["tx_left", "ty_left", "tz_left", "qx_left", "qy_left", "qz_left", "qw_left"]
                if left_cfg.enable_gripper:
                    motors.append("gripper_left")
                motors += ["tx_right", "ty_right", "tz_right", "qx_right", "qy_right", "qz_right", "qw_right"]
                if right_cfg.enable_gripper:
                    motors.append("gripper_right")
                return {f"{motor}": float for motor in motors}
            elif self.config.move_mode == "both":
                motors = {f"joint{i}_left": float for i in range(6)}
                motors.update({f"{k}_left": float for k in ["tx", "ty", "tz", "qx", "qy", "qz", "qw"]})
                if left_cfg.enable_gripper:
                    motors["gripper_left"] = float
                motors.update({f"joint{i}_right": float for i in range(6)})
                motors.update({f"{k}_right": float for k in ["tx", "ty", "tz", "qx", "qy", "qz", "qw"]})
                if right_cfg.enable_gripper:
                    motors["gripper_right"] = float
                return motors
            else:
                raise ValueError(f"Invalid move_mode: {self.config.move_mode}")

    @property
    def _cameras_ft(self) -> dict[str, tuple]:
        return {
            cam: (self.config.cameras[cam].height, self.config.cameras[cam].width, 3) for cam in self.cameras
        }

    @cached_property
    def observation_features(self) -> dict[str, type | tuple]:
        return {**self._motors_ft, **self._cameras_ft}

    @cached_property
    def action_features(self) -> dict[str, type]:
        return self._motors_ft

    @property
    def is_connected(self) -> bool:
        return all(cam.is_connected for cam in self.cameras.values())

    def connect(self, calibrate: bool = True) -> None:
        for cam in self.cameras.values():
            cam.connect()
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

    def get_observation(self) -> dict[str, Any]:
        if not self.is_connected:
            raise DeviceNotConnectedError(f"{self} is not connected.")

        if not self.config.is_dual_arm:
            if self.config.move_mode == "joint":
                start = time.perf_counter()
                obs_dict = {f"joint{index}": val for index, val in enumerate(self.arm.get_joint_pos())}
                obs_dict["gripper"] = self.arm.get_gripper_pos()
                dt_ms = (time.perf_counter() - start) * 1e3
                logger.debug(f"{self} read state: {dt_ms:.1f}ms")
            elif self.config.move_mode == "pose":
                start = time.perf_counter()
                pose_state = self.arm.get_cart_pose()
                obs_dict = {k: v for k, v in zip(["tx", "ty", "tz", "qx", "qy", "qz", "qw"], pose_state)}
                obs_dict["gripper"] = self.arm.get_gripper_pos()
                dt_ms = (time.perf_counter() - start) * 1e3
                logger.debug(f"{self} read pose state: {dt_ms:.1f}ms")
            elif self.config.move_mode == "both":
                start = time.perf_counter()
                obs_dict = {f"joint{index}": val for index, val in enumerate(self.arm.get_joint_pos())}
                pose_state = self.arm.get_cart_pose()
                obs_dict.update({k: v for k, v in zip(["tx", "ty", "tz", "qx", "qy", "qz", "qw"], pose_state)})
                obs_dict["gripper"] = self.arm.get_gripper_pos()
                dt_ms = (time.perf_counter() - start) * 1e3
                logger.debug(f"{self} read both state: {dt_ms:.1f}ms")
            else:
                raise ValueError(f"Invalid move_mode: {self.config.move_mode}")
        else:
            if self.config.move_mode == "joint":
                start = time.perf_counter()
                obs_dict = {f"joint{index}_left": val for index, val in enumerate(self.left_arm.get_joint_pos())}
                obs_dict["gripper_left"] = self.left_arm.get_gripper_pos()
                dt_ms = (time.perf_counter() - start) * 1e3
                logger.debug(f"{self} read left arm state: {dt_ms:.1f}ms")

                start = time.perf_counter()
                obs_dict.update({f"joint{index}_right": val for index, val in enumerate(self.right_arm.get_joint_pos())})
                obs_dict["gripper_right"] = self.right_arm.get_gripper_pos()
                dt_ms = (time.perf_counter() - start) * 1e3
                logger.debug(f"{self} read right arm state: {dt_ms:.1f}ms")
            elif self.config.move_mode == "pose":
                start = time.perf_counter()
                pose_state_left = self.left_arm.get_cart_pose()
                obs_dict = {f"{k}_left": v for k, v in zip(["tx", "ty", "tz", "qx", "qy", "qz", "qw"], pose_state_left)}
                obs_dict["gripper_left"] = self.left_arm.get_gripper_pos()
                dt_ms = (time.perf_counter() - start) * 1e3
                logger.debug(f"{self} read left arm pose state: {dt_ms:.1f}ms")

                start = time.perf_counter()
                pose_state_right = self.right_arm.get_cart_pose()
                obs_dict.update({f"{k}_right": v for k, v in zip(["tx", "ty", "tz", "qx", "qy", "qz", "qw"], pose_state_right)})
                obs_dict["gripper_right"] = self.right_arm.get_gripper_pos()
                dt_ms = (time.perf_counter() - start) * 1e3
                logger.debug(f"{self} read right arm pose state: {dt_ms:.1f}ms")
            elif self.config.move_mode == "both":
                start = time.perf_counter()
                obs_dict = {f"joint{index}_left": val for index, val in enumerate(self.left_arm.get_joint_pos())}
                pose_state_left = self.left_arm.get_cart_pose()
                obs_dict.update({f"{k}_left": v for k, v in zip(["tx", "ty", "tz", "qx", "qy", "qz", "qw"], pose_state_left)})
                obs_dict["gripper_left"] = self.left_arm.get_gripper_pos()
                dt_ms = (time.perf_counter() - start) * 1e3
                logger.debug(f"{self} read left arm both state: {dt_ms:.1f}ms")

                start = time.perf_counter()
                obs_dict.update({f"joint{index}_right": val for index, val in enumerate(self.right_arm.get_joint_pos())})
                pose_state_right = self.right_arm.get_cart_pose()
                obs_dict.update({f"{k}_right": v for k, v in zip(["tx", "ty", "tz", "qx", "qy", "qz", "qw"], pose_state_right)})
                obs_dict["gripper_right"] = self.right_arm.get_gripper_pos()
                dt_ms = (time.perf_counter() - start) * 1e3
                logger.debug(f"{self} read right arm both state: {dt_ms:.1f}ms")
            else:
                raise ValueError(f"Invalid move_mode: {self.config.move_mode}")

        for cam_key, cam in self.cameras.items():
            start = time.perf_counter()
            obs_dict[cam_key] = cam.async_read()
            dt_ms = (time.perf_counter() - start) * 1e3
            logger.debug(f"{self} read {cam_key}: {dt_ms:.1f}ms")

        return obs_dict

    def send_action(self, action: dict[str, Any]) -> dict[str, Any]:
        """Command arm to move to a target joint configuration."""
        if not self.is_connected:
            raise DeviceNotConnectedError(f"{self} is not connected.")

        expected_keys = set(self._motors_ft.keys())
        action_keys = set(action.keys())
        missing = expected_keys - action_keys
        if missing:
            raise RuntimeError(
                f"Action keys mismatch for move_mode='{self.config.move_mode}'. "
                f"Missing keys: {missing}. Got keys: {action_keys}"
            )
        
        # Coerce values to native Python scalars so the underlying carm websocket/JSON
        # transport can serialize them.
        #  Sources of `action` values:
        #   - Python float        -> teleop recording
        #   - numpy scalar        -> policy inference output
        #   - torch.Tensor (0-d)  -> dataset replay (LeRobotDataset returns tensors)
        # The .item() duck-type check normalizes all three into plain float/int.
        action = {k: (v.item() if hasattr(v, "item") else v) for k, v in action.items()}

        if not self.config.is_dual_arm:
            arm_cfg = self.config.arm
            if self.config.move_mode == "joint":
                if arm_cfg.enable_action:
                    self.arm.track_joint([action[f"joint{i}"] for i in range(6)])
                    if arm_cfg.enable_gripper:
                        gripper_pos = action["gripper"]
                        if gripper_pos < arm_cfg.gripper_pos_threshold:
                            self.arm.set_gripper(gripper_pos, arm_cfg.gripper_close_force)
                        else:
                            self.arm.set_gripper(gripper_pos, 0)

            elif self.config.move_mode == "pose":
                if arm_cfg.enable_action:
                    pose_action = [action[key] for key in ["tx", "ty", "tz", "qx", "qy", "qz", "qw"]]
                    self.arm.track_pose(pose_action)
                    if arm_cfg.enable_gripper:
                        gripper_pos = action["gripper"]
                        if gripper_pos < arm_cfg.gripper_pos_threshold:
                            self.arm.set_gripper(gripper_pos, arm_cfg.gripper_close_force)
                        else:
                            self.arm.set_gripper(gripper_pos, 0)

            elif self.config.move_mode == "both":
                if self._inference_mode:
                    raise RuntimeError(
                        "move_mode='both' is not supported during inference. "
                        "Use move_mode='joint' or move_mode='pose' instead."
                    )
                # Data collection: drive the follower using the joint part of the action only.
                if arm_cfg.enable_action:
                    self.arm.track_joint([action[f"joint{i}"] for i in range(6)])
                    if arm_cfg.enable_gripper:
                        gripper_pos = action["gripper"]
                        if gripper_pos < arm_cfg.gripper_pos_threshold:
                            self.arm.set_gripper(gripper_pos, arm_cfg.gripper_close_force)
                        else:
                            self.arm.set_gripper(gripper_pos, 0)

        else:
            left_cfg = self.config.left_arm
            right_cfg = self.config.right_arm

            if self.config.move_mode == "joint":
                if left_cfg.enable_action:
                    self.left_arm.track_joint([action[f"joint{i}_left"] for i in range(6)])
                    if left_cfg.enable_gripper:
                        gripper_pos = action["gripper_left"]
                        if gripper_pos < left_cfg.gripper_pos_threshold:
                            self.left_arm.set_gripper(gripper_pos, left_cfg.gripper_close_force)
                        else:
                            self.left_arm.set_gripper(gripper_pos, 0)

                if right_cfg.enable_action:
                    self.right_arm.track_joint([action[f"joint{i}_right"] for i in range(6)])
                    if right_cfg.enable_gripper:
                        gripper_pos = action["gripper_right"]
                        if gripper_pos < right_cfg.gripper_pos_threshold:
                            self.right_arm.set_gripper(gripper_pos, right_cfg.gripper_close_force)
                        else:
                            self.right_arm.set_gripper(gripper_pos, 0)

            elif self.config.move_mode == "pose":
                if left_cfg.enable_action:
                    pose_left = [action[k] for k in ["tx_left", "ty_left", "tz_left", "qx_left", "qy_left", "qz_left", "qw_left"]]
                    self.left_arm.track_pose(pose_left)
                    if left_cfg.enable_gripper:
                        gripper_pos = action["gripper_left"]
                        if gripper_pos < left_cfg.gripper_pos_threshold:
                            self.left_arm.set_gripper(gripper_pos, left_cfg.gripper_close_force)
                        else:
                            self.left_arm.set_gripper(gripper_pos, 0)

                if right_cfg.enable_action:
                    pose_right = [action[k] for k in ["tx_right", "ty_right", "tz_right", "qx_right", "qy_right", "qz_right", "qw_right"]]
                    self.right_arm.track_pose(pose_right)
                    if right_cfg.enable_gripper:
                        gripper_pos = action["gripper_right"]
                        if gripper_pos < right_cfg.gripper_pos_threshold:
                            self.right_arm.set_gripper(gripper_pos, right_cfg.gripper_close_force)
                        else:
                            self.right_arm.set_gripper(gripper_pos, 0)

            elif self.config.move_mode == "both":
                if self._inference_mode:
                    raise RuntimeError(
                        "move_mode='both' is not supported during inference. "
                        "Use move_mode='joint' or move_mode='pose' instead."
                    )
                # Data collection: drive both followers using the joint part of the action only.
                if left_cfg.enable_action:
                    self.left_arm.track_joint([action[f"joint{i}_left"] for i in range(6)])
                    if left_cfg.enable_gripper:
                        gripper_pos = action["gripper_left"]
                        if gripper_pos < left_cfg.gripper_pos_threshold:
                            self.left_arm.set_gripper(gripper_pos, left_cfg.gripper_close_force)
                        else:
                            self.left_arm.set_gripper(gripper_pos, 0)

                if right_cfg.enable_action:
                    self.right_arm.track_joint([action[f"joint{i}_right"] for i in range(6)])
                    if right_cfg.enable_gripper:
                        gripper_pos = action["gripper_right"]
                        if gripper_pos < right_cfg.gripper_pos_threshold:
                            self.right_arm.set_gripper(gripper_pos, right_cfg.gripper_close_force)
                        else:
                            self.right_arm.set_gripper(gripper_pos, 0)

        return action

    def disconnect(self):
        if not self.config.is_dual_arm:
            self.arm = None
        else:
            self.left_arm = None
            self.right_arm = None

        for cam in self.cameras.values():
            cam.disconnect()

        logger.info(f"{self} disconnected.")

    def get_init_pose(self) -> np.ndarray:
        return self._init_pose.copy()
