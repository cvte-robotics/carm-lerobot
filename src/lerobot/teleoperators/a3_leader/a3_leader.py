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
import os
import sys
import time
from queue import Queue
from typing import Any

import numpy as np

from lerobot.motors import Motor, MotorCalibration, MotorNormMode
from lerobot.motors.feetech import (
    FeetechMotorsBus,
    OperatingMode,
)
from lerobot.utils.errors import DeviceAlreadyConnectedError, DeviceNotConnectedError

from ..teleoperator import Teleoperator
from ..utils import TeleopEvents
from .config_a3_leader import A3LeaderConfig

import carm

logger = logging.getLogger(__name__)

PYNPUT_AVAILABLE = True
try:
    if ("DISPLAY" not in os.environ) and ("linux" in sys.platform):
        logging.info("No DISPLAY set. Skipping pynput import.")
        raise ImportError("pynput blocked intentionally due to no display.")

    from pynput import keyboard
except ImportError:
    keyboard = None
    PYNPUT_AVAILABLE = False
except Exception as e:
    keyboard = None
    PYNPUT_AVAILABLE = False
    logging.info(f"Could not import pynput: {e}")


class A3Leader(Teleoperator):

    config_class = A3LeaderConfig
    name = "a3_leader"

    def __init__(self, config: A3LeaderConfig):
        super().__init__(config)
        self.config = config

        self.event_queue = Queue()
        self.misc_keys_queue = Queue()
        self.current_pressed = {}
        self._prev_pressed = {}
        self._intervention_active = False
        self.listener = None

        if len(self.config.addr) == 1:
            self.config.is_dual_arm = False
            print("Single arm mode.")
        elif len(self.config.addr) == 2:
            self.config.is_dual_arm = True
            print("Dual arm mode.")
        else:
            raise ValueError("config.addr must contain one or two addresses.")

        if not self.config.is_dual_arm:
            self.arm = carm.CArmSingleCol(next(iter(self.config.addr.values())))
            self.arm.set_ready()
        else:
            self.left_arm = carm.CArmSingleCol(self.config.addr["left"])
            self.right_arm = carm.CArmSingleCol(self.config.addr["right"])
            self.left_arm.set_ready()
            self.right_arm.set_ready()

    @property
    def action_features(self) -> dict[str, type]:
        if not self.config.is_dual_arm:
            if self.config.move_mode == "joint":
                motors = [f"joint{i}" for i in range(6)] + ["gripper"]
                return {m: float for m in motors}
            elif self.config.move_mode == "pose":
                motors = ["tx", "ty", "tz", "qx", "qy", "qz", "qw", "gripper"]
                return {m: float for m in motors}
            elif self.config.move_mode == "both":
                motors = [f"joint{i}" for i in range(6)]
                motors += ["tx", "ty", "tz", "qx", "qy", "qz", "qw"]
                motors += ["gripper"]
                return {m: float for m in motors}
            else:
                raise ValueError(f"Invalid move_mode: {self.config.move_mode}")
        else:
            if self.config.move_mode == "joint":
                motors = [f"joint{i}_left" for i in range(6)] + ["gripper_left"]
                motors += [f"joint{i}_right" for i in range(6)] + ["gripper_right"]
                return {m: float for m in motors}
            elif self.config.move_mode == "pose":
                motors = ["tx_left", "ty_left", "tz_left", "qx_left", "qy_left", "qz_left", "qw_left", "gripper_left"]
                motors += ["tx_right", "ty_right", "tz_right", "qx_right", "qy_right", "qz_right", "qw_right", "gripper_right"]
                return {m: float for m in motors}
            elif self.config.move_mode == "both":
                motors = [f"joint{i}_left" for i in range(6)]
                motors += [f"{k}_left" for k in ["tx", "ty", "tz", "qx", "qy", "qz", "qw"]]
                motors += ["gripper_left"]
                motors += [f"joint{i}_right" for i in range(6)]
                motors += [f"{k}_right" for k in ["tx", "ty", "tz", "qx", "qy", "qz", "qw"]]
                motors += ["gripper_right"]
                return {m: float for m in motors}
            else:
                raise ValueError(f"Invalid move_mode: {self.config.move_mode}")

    @property
    def feedback_features(self) -> dict[str, type]:
        return {}

    @property
    def is_connected(self) -> bool:
        return True

    def _on_press(self, key):
        if key == keyboard.Key.space:
            self.event_queue.put(("space", True))
        elif hasattr(key, "char"):
            self.event_queue.put((key.char, True))

    def _on_release(self, key):
        if key == keyboard.Key.space:
            self.event_queue.put(("space", False))
        elif hasattr(key, "char"):
            self.event_queue.put((key.char, False))


    def _drain_pressed_keys(self):
        while not self.event_queue.empty():
            key_char, is_pressed = self.event_queue.get_nowait()
            prev_pressed = self._prev_pressed.get(key_char, False)
            self._prev_pressed[key_char] = is_pressed
            self.current_pressed[key_char] = is_pressed

            rising_edge = is_pressed and not prev_pressed
            if not rising_edge:
                continue

            # Toggle intervention on each press of the space bar.
            if key_char == "space":
                self._intervention_active = not self._intervention_active

            # Route single-press event keys to the misc queue.
            if key_char in ("s", "f", "r"):
                self.misc_keys_queue.put(key_char)

    def connect(self, calibrate: bool = True) -> None:
        # if self.is_connected:
        #     raise DeviceAlreadyConnectedError(f"{self} already connected")

        if self.config.enable_keyboard and PYNPUT_AVAILABLE:
            logging.info("pynput is available - enabling local keyboard listener for A3Leader.")
            self.listener = keyboard.Listener(
                on_press=self._on_press,
                on_release=self._on_release,
            )
            self.listener.start()
        elif not self.config.enable_keyboard:
            logging.info("Keyboard listener disabled by configuration for A3Leader.")
            self.listener = None
        else:
            logging.info("pynput not available - skipping local keyboard listener for A3Leader.")
            self.listener = None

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
        if not self.config.is_dual_arm:
            if self.config.move_mode == "joint":
                start = time.perf_counter()
                action = {f"joint{index}": val for index, val in enumerate(self.arm.get_plan_joint_pos())}
                action["gripper"] = self.arm.get_plan_gripper_pos()
                dt_ms = (time.perf_counter() - start) * 1e3
                logger.debug(f"{self} read action: {dt_ms:.1f}ms")
            elif self.config.move_mode == "pose":
                start = time.perf_counter()
                pose_action = self.arm.get_plan_cart_pose()
                action = {k: v for k, v in zip(["tx", "ty", "tz", "qx", "qy", "qz", "qw"], pose_action)}
                action["gripper"] = self.arm.get_plan_gripper_pos()
                dt_ms = (time.perf_counter() - start) * 1e3
                logger.debug(f"{self} read pose action: {dt_ms:.1f}ms")
            elif self.config.move_mode == "both":
                start = time.perf_counter()
                action = {f"joint{index}": val for index, val in enumerate(self.arm.get_plan_joint_pos())}
                pose_action = self.arm.get_plan_cart_pose()
                action.update({k: v for k, v in zip(["tx", "ty", "tz", "qx", "qy", "qz", "qw"], pose_action)})
                action["gripper"] = self.arm.get_plan_gripper_pos()
                dt_ms = (time.perf_counter() - start) * 1e3
                logger.debug(f"{self} read both action: {dt_ms:.1f}ms")
            else:
                raise ValueError(f"Invalid move_mode: {self.config.move_mode}")
        else:
            if self.config.move_mode == "joint":
                start = time.perf_counter()
                action = {f"joint{index}_left": val for index, val in enumerate(self.left_arm.get_plan_joint_pos())}
                action["gripper_left"] = self.left_arm.get_plan_gripper_pos()
                dt_ms = (time.perf_counter() - start) * 1e3
                logger.debug(f"{self} read left arm action: {dt_ms:.1f}ms")

                start = time.perf_counter()
                action.update({f"joint{index}_right": val for index, val in enumerate(self.right_arm.get_plan_joint_pos())})
                action["gripper_right"] = self.right_arm.get_plan_gripper_pos()
                dt_ms = (time.perf_counter() - start) * 1e3
                logger.debug(f"{self} read right arm action: {dt_ms:.1f}ms")
            elif self.config.move_mode == "pose":
                start = time.perf_counter()
                pose_action_left = self.left_arm.get_plan_cart_pose()
                action = {f"{k}_left": v for k, v in zip(["tx", "ty", "tz", "qx", "qy", "qz", "qw"], pose_action_left)}
                action["gripper_left"] = self.left_arm.get_plan_gripper_pos()
                dt_ms = (time.perf_counter() - start) * 1e3
                logger.debug(f"{self} read left arm pose action: {dt_ms:.1f}ms")

                start = time.perf_counter()
                pose_action_right = self.right_arm.get_plan_cart_pose()
                action.update({f"{k}_right": v for k, v in zip(["tx", "ty", "tz", "qx", "qy", "qz", "qw"], pose_action_right)})
                action["gripper_right"] = self.right_arm.get_plan_gripper_pos()
                dt_ms = (time.perf_counter() - start) * 1e3
                logger.debug(f"{self} read right arm pose action: {dt_ms:.1f}ms")
            elif self.config.move_mode == "both":
                start = time.perf_counter()
                action = {f"joint{index}_left": val for index, val in enumerate(self.left_arm.get_plan_joint_pos())}
                pose_action_left = self.left_arm.get_plan_cart_pose()
                action.update({f"{k}_left": v for k, v in zip(["tx", "ty", "tz", "qx", "qy", "qz", "qw"], pose_action_left)})
                action["gripper_left"] = self.left_arm.get_plan_gripper_pos()
                dt_ms = (time.perf_counter() - start) * 1e3
                logger.debug(f"{self} read left arm both action: {dt_ms:.1f}ms")

                start = time.perf_counter()
                action.update({f"joint{index}_right": val for index, val in enumerate(self.right_arm.get_plan_joint_pos())})
                pose_action_right = self.right_arm.get_plan_cart_pose()
                action.update({f"{k}_right": v for k, v in zip(["tx", "ty", "tz", "qx", "qy", "qz", "qw"], pose_action_right)})
                action["gripper_right"] = self.right_arm.get_plan_gripper_pos()
                dt_ms = (time.perf_counter() - start) * 1e3
                logger.debug(f"{self} read right arm both action: {dt_ms:.1f}ms")
            else:
                raise ValueError(f"Invalid move_mode: {self.config.move_mode}")

        return action

    def get_teleop_events(self) -> dict[str, Any]:
        """
        Get extra control events from the keyboard such as intervention status,
        episode termination, success indicators, etc.

        Keyboard mappings:
        - Space = toggle intervention on/off
        - 's' key = success (terminate episode successfully)
        - 'f' key = failure (terminate episode without success)
        - 'r' key = rerecord episode (terminate and rerecord)

        Returns:
            Dictionary containing:
                - is_intervention: bool - Whether human is currently intervening
                - terminate_episode: bool - Whether to terminate the current episode
                - success: bool - Whether the episode was successful
                - rerecord_episode: bool - Whether to rerecord the episode
        """
        self._drain_pressed_keys()

        is_intervention = self._intervention_active

        terminate_episode = False
        success = False
        rerecord_episode = False

        while not self.misc_keys_queue.empty():
            key = self.misc_keys_queue.get_nowait()
            if key == "s":
                success = True
                terminate_episode = True
            elif key == "f":
                success = False
                terminate_episode = True
            elif key == "r":
                terminate_episode = True
                rerecord_episode = True

        return {
            TeleopEvents.IS_INTERVENTION: is_intervention,
            TeleopEvents.TERMINATE_EPISODE: terminate_episode,
            TeleopEvents.SUCCESS: success,
            TeleopEvents.RERECORD_EPISODE: rerecord_episode,
        }

    def send_feedback(self, feedback: dict[str, float]) -> None:
        # TODO(rcadene, aliberts): Implement force feedback
        raise NotImplementedError

    def disconnect(self) -> None:
        if not self.is_connected:
            DeviceNotConnectedError(f"{self} is not connected.")

        if self.listener is not None:
            self.listener.stop()
            self.listener = None

        if not self.config.is_dual_arm:
            self.arm = None
        else:
            self.left_arm = None
            self.right_arm = None
        logger.info(f"{self} disconnected.")