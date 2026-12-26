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
from functools import cached_property
from typing import Any

import carm

from lerobot.cameras.utils import make_cameras_from_configs
from lerobot.utils.decorators import check_if_already_connected, check_if_not_connected
from lerobot.utils.errors import DeviceNotConnectedError

from ..robot import Robot
from .configuration_d3 import ArmConfig, D3RobotConfig

logger = logging.getLogger(__name__)

NUM_JOINTS = 7


class D3Robot(Robot):
    """D3 dual-arm follower robot using carm.CArmDualBot."""

    config_class = D3RobotConfig
    name = "d3_follower"

    def __init__(self, config: D3RobotConfig):
        super().__init__(config)
        self.config = config

        # D3Robot is always a dual-arm robot.
        self.config.is_dual_arm = True

        self._inference_mode: bool = False

        self.cameras = make_cameras_from_configs(config.cameras)

        self.arm = carm.CArmDualBot(self.config.addr) 
        
        # 统一调用 reset 方法回到初始位置（包含夹爪初始化）
        self.reset_to_initial_position()

    def set_inference_mode(self, inference_mode: bool) -> None:
        """Toggle inference vs data-collection behavior for `send_action`."""
        self._inference_mode = bool(inference_mode)

    def reset_to_initial_position(self) -> None:
        """Move both arms and grippers to the initial position at the start of each episode."""
        if self.arm is None:
            raise DeviceNotConnectedError(f"{self} is not connected.")

        collision_enabled = False
        if self.config.enable_reset_collision_detection:
            # carm.CArmDualBot.set_collision_config returns 1 on success, -1 on failure.
            ret = self.arm.set_collision_config(True, self.config.reset_collision_sensitivity)
            if ret != 1:
                raise RuntimeError(
                    f"{self} failed to enable collision detection (ret={ret}); "
                    "aborting reset to initial position for safety. "
                    "Set enable_reset_collision_detection=False to reset without it."
                )
            collision_enabled = True

        try:
            self.arm.set_left_gripper(0.08, 30)
            self.arm.set_right_gripper(0.08, 30)

            init_joint_pos_left =  [0.694617,0.381286,0.066099,-2.082256,0.345775,0.27219,0.080404]
            init_joint_pos_right = [0.545583,-0.163983,-0.069244,-1.79916,-0.110393,0.02495,0.080657]
            self.arm.move_left_joint(init_joint_pos_left)
            self.arm.move_right_joint(init_joint_pos_right)
            self._wait_until_reached(init_joint_pos_left, init_joint_pos_right)
        finally:
            if collision_enabled:
                self.arm.set_collision_config(False)

    def _wait_until_reached(
        self,
        target_left: list[float],
        target_right: list[float],
        tolerance: float = 0.10,
        poll_period: float = 0.1,
    ) -> None:
        """Block until both arms reach the target joints; raise if the reset timeout expires.

        A timeout usually means a collision stop (or an obstacle) prevented the
        arms from reaching the initial position.
        """
        deadline = time.monotonic() + self.config.reset_timeout_s
        while time.monotonic() < deadline:
            left = self.arm.get_left_joint_pos()
            right = self.arm.get_right_joint_pos()
            left_ok = all(abs(cur - tgt) <= tolerance for cur, tgt in zip(left, target_left))
            right_ok = all(abs(cur - tgt) <= tolerance for cur, tgt in zip(right, target_right))
            if left_ok and right_ok:
                return
            time.sleep(poll_period)

        raise RuntimeError(
            f"{self} timed out after {self.config.reset_timeout_s:.1f}s waiting for arms "
            "to reach the initial position. This may indicate a collision stop or an "
            "obstacle; please check the arms before continuing."
        )

    def _get_arm_cfg(self, side: str) -> ArmConfig:
        """Get the arm config for the given side."""
        if side == "left":
            return self.config.left_arm
        return self.config.right_arm

    @property
    def _motors_ft(self) -> dict[str, type]:
        left_cfg = self.config.left_arm
        right_cfg = self.config.right_arm

        if self.config.move_mode == "joint":
            motors = []
            motors += [f"joint{i}_left" for i in range(NUM_JOINTS)]
            if left_cfg.enable_gripper:
                motors.append("gripper_left")
            motors += [f"joint{i}_right" for i in range(NUM_JOINTS)]
            if right_cfg.enable_gripper:
                motors.append("gripper_right")
            return {m: float for m in motors}

        elif self.config.move_mode == "pose":
            motors = [
                "tx_left", "ty_left", "tz_left",
                "qx_left", "qy_left", "qz_left", "qw_left",
            ]
            if left_cfg.enable_gripper:
                motors.append("gripper_left")
            motors += [
                "tx_right", "ty_right", "tz_right",
                "qx_right", "qy_right", "qz_right", "qw_right",
            ]
            if right_cfg.enable_gripper:
                motors.append("gripper_right")
            return {m: float for m in motors}

        elif self.config.move_mode == "both":
            motors = {f"joint{i}_left": float for i in range(NUM_JOINTS)}
            motors.update({f"{k}_left": float for k in ["tx", "ty", "tz", "qx", "qy", "qz", "qw"]})
            if left_cfg.enable_gripper:
                motors["gripper_left"] = float
            motors.update({f"joint{i}_right": float for i in range(NUM_JOINTS)})
            motors.update({f"{k}_right": float for k in ["tx", "ty", "tz", "qx", "qy", "qz", "qw"]})
            if right_cfg.enable_gripper:
                motors["gripper_right"] = float
            return motors

        else:
            raise ValueError(f"Invalid move_mode: {self.config.move_mode}")

    @property
    def _cameras_ft(self) -> dict[str, tuple]:
        return {
            cam: (self.config.cameras[cam].height, self.config.cameras[cam].width, 3)
            for cam in self.cameras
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

    # @check_if_already_connected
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

    @check_if_not_connected
    def get_observation(self) -> dict[str, Any]:
        if not self.is_connected:
            raise DeviceNotConnectedError(f"{self} is not connected.")

        obs_dict = {}
        left_cfg = self.config.left_arm
        right_cfg = self.config.right_arm

        if self.config.move_mode == "joint":
            start = time.perf_counter()
            obs_dict.update({f"joint{i}_left": val for i, val in enumerate(self.arm.get_left_joint_pos())})
            obs_dict["gripper_left"] = self.arm.get_left_gripper_pos()
            dt_ms = (time.perf_counter() - start) * 1e3
            logger.debug(f"{self} read left arm state: {dt_ms:.1f}ms")

            start = time.perf_counter()
            obs_dict.update({f"joint{i}_right": val for i, val in enumerate(self.arm.get_right_joint_pos())})
            obs_dict["gripper_right"] = self.arm.get_right_gripper_pos()
            dt_ms = (time.perf_counter() - start) * 1e3
            logger.debug(f"{self} read right arm state: {dt_ms:.1f}ms")

        elif self.config.move_mode == "pose":
            start = time.perf_counter()
            pose_state_left = self.arm.get_left_cart_pose()
            obs_dict.update({f"{k}_left": v for k, v in zip(["tx", "ty", "tz", "qx", "qy", "qz", "qw"], pose_state_left)})
            obs_dict["gripper_left"] = self.arm.get_left_gripper_pos()
            dt_ms = (time.perf_counter() - start) * 1e3
            logger.debug(f"{self} read left arm pose state: {dt_ms:.1f}ms")

            start = time.perf_counter()
            pose_state_right = self.arm.get_right_cart_pose()
            obs_dict.update({f"{k}_right": v for k, v in zip(["tx", "ty", "tz", "qx", "qy", "qz", "qw"], pose_state_right)})
            obs_dict["gripper_right"] = self.arm.get_right_gripper_pos()
            dt_ms = (time.perf_counter() - start) * 1e3
            logger.debug(f"{self} read right arm pose state: {dt_ms:.1f}ms")

        elif self.config.move_mode == "both":
            start = time.perf_counter()
            obs_dict.update({f"joint{i}_left": val for i, val in enumerate(self.arm.get_left_joint_pos())})
            pose_state_left = self.arm.get_left_cart_pose()
            obs_dict.update({f"{k}_left": v for k, v in zip(["tx", "ty", "tz", "qx", "qy", "qz", "qw"], pose_state_left)})
            obs_dict["gripper_left"] = self.arm.get_left_gripper_pos()
            dt_ms = (time.perf_counter() - start) * 1e3
            logger.debug(f"{self} read left arm both state: {dt_ms:.1f}ms")

            start = time.perf_counter()
            obs_dict.update({f"joint{i}_right": val for i, val in enumerate(self.arm.get_right_joint_pos())})
            pose_state_right = self.arm.get_right_cart_pose()
            obs_dict.update({f"{k}_right": v for k, v in zip(["tx", "ty", "tz", "qx", "qy", "qz", "qw"], pose_state_right)})
            obs_dict["gripper_right"] = self.arm.get_right_gripper_pos()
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

    @check_if_not_connected
    def send_action(self, action: dict[str, Any]) -> dict[str, Any]:
        """Command arms to move to target configurations."""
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

        # Coerce values to native Python scalars for the underlying carm transport.
        action = {k: (v.item() if hasattr(v, "item") else v) for k, v in action.items()}

        left_cfg = self.config.left_arm
        right_cfg = self.config.right_arm

        if self.config.move_mode == "joint":
            if left_cfg.enable_action:
                self.arm.track_left_joint([action[f"joint{i}_left"] for i in range(NUM_JOINTS)])
                if left_cfg.enable_gripper:
                    gripper_pos = action["gripper_left"]
                    self.arm.set_left_gripper(gripper_pos, left_cfg.gripper_close_force)

            if right_cfg.enable_action:
                self.arm.track_right_joint([action[f"joint{i}_right"] for i in range(NUM_JOINTS)])
                if right_cfg.enable_gripper:
                    gripper_pos = action["gripper_right"]
                    self.arm.set_right_gripper(gripper_pos, right_cfg.gripper_close_force)

        elif self.config.move_mode == "pose":
            if left_cfg.enable_action:
                pose_left = [action[k] for k in ["tx_left", "ty_left", "tz_left", "qx_left", "qy_left", "qz_left", "qw_left"]]
                self.arm.track_left_pose(pose_left)
                if left_cfg.enable_gripper:
                    gripper_pos = action["gripper_left"]
                    self.arm.set_left_gripper(gripper_pos, left_cfg.gripper_close_force)

            if right_cfg.enable_action:
                pose_right = [action[k] for k in ["tx_right", "ty_right", "tz_right", "qx_right", "qy_right", "qz_right", "qw_right"]]
                self.arm.track_right_pose(pose_right)
                if right_cfg.enable_gripper:
                    gripper_pos = action["gripper_right"]
                    self.arm.set_right_gripper(gripper_pos, right_cfg.gripper_close_force)

        elif self.config.move_mode == "both":
            if self._inference_mode:
                raise RuntimeError(
                    "move_mode='both' is not supported during inference. "
                    "Use move_mode='joint' or move_mode='pose' instead."
                )
            # Data collection: drive both arms using the joint part of the action only.
            if left_cfg.enable_action:
                self.arm.move_left_joint([action[f"joint{i}_left"] for i in range(NUM_JOINTS)])
                if left_cfg.enable_gripper:
                    gripper_pos = action["gripper_left"]
                    self.arm.set_left_gripper(gripper_pos, left_cfg.gripper_close_force)

            if right_cfg.enable_action:
                self.arm.move_right_joint([action[f"joint{i}_right"] for i in range(NUM_JOINTS)])
                if right_cfg.enable_gripper:
                    gripper_pos = action["gripper_right"]
                    self.arm.set_right_gripper(gripper_pos, right_cfg.gripper_close_force)

        else:
            raise ValueError(f"Invalid move_mode: {self.config.move_mode}")

        return action

    @check_if_not_connected
    def disconnect(self):
        self.arm = None

        for cam in self.cameras.values():
            cam.disconnect()

        logger.info(f"{self} disconnected.")
