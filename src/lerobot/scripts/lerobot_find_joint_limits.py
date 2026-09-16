#!/usr/bin/env python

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

"""
Script to find joint limits and end-effector bounds via teleoperation.

For most robots, a URDF is used to compute forward kinematics from joint positions.
For carm_a3 robots, the end-effector pose is read directly from the robot's
observation when ``robot.move_mode`` is set to ``"pose"`` or ``"both"``,
so no URDF is required.

Example (SO-ARM100 with URDF):

```shell
lerobot-find-joint-limits \
  --robot.type=so100_follower \
  --robot.port=/dev/tty.usbmodem58760432981 \
  --robot.id=black \
  --teleop.type=so100_leader \
  --teleop.port=/dev/tty.usbmodem58760434471 \
  --teleop.id=blue \
  --urdf_path=<user>/SO-ARM100-main/Simulation/SO101/so101_new_calib.urdf \
  --target_frame_name=gripper \
  --teleop_time_s=30 \
  --warmup_time_s=5 \
  --control_loop_fps=30
```

Example (carm_a3 without URDF):

```shell
lerobot-find-joint-limits \
  --robot.type=a3_follower \
  --robot.addr='{"right":"10.42.0.101"}' \
  --robot.move_mode=both \
  --teleop.type=a3_leader \
  --teleop_time_s=30 \
  --warmup_time_s=5 \
  --control_loop_fps=30
```
"""

import time
from dataclasses import dataclass

import draccus
import numpy as np

from lerobot.model.kinematics import RobotKinematics
from lerobot.robots import (  # noqa: F401
    RobotConfig,
    bi_openarm_follower,
    bi_so_follower,
    koch_follower,
    make_robot_from_config,
    omx_follower,
    openarm_follower,
    so_follower,
    carm_a3,
)
from lerobot.robots.carm_a3 import A3Robot
from lerobot.teleoperators import (  # noqa: F401
    TeleoperatorConfig,
    bi_openarm_leader,
    bi_so_leader,
    gamepad,
    koch_leader,
    make_teleoperator_from_config,
    omx_leader,
    openarm_leader,
    openarm_mini,
    so_leader,
    a3_leader,
)
from lerobot.utils.robot_utils import precise_sleep


def _is_a3_robot(robot) -> bool:
    return isinstance(robot, A3Robot)


def _get_a3_joint_positions(observation: dict, robot: A3Robot) -> np.ndarray:
    """Extract joint positions from an A3 robot observation.

    Expects ``move_mode == "both"`` so that ``joint0..joint5`` and ``gripper``
    are present in the observation.
    """
    if robot.config.is_dual_arm:
        raise NotImplementedError(
            "Dual-arm A3 is not supported by lerobot-find-joint-limits yet."
        )

    joint_values = [observation[f"joint{i}"] for i in range(6)]
    if "gripper" in observation:
        joint_values.append(observation["gripper"])
    return np.array(joint_values)


def _get_a3_ee_position(observation: dict, robot: A3Robot) -> np.ndarray:
    """Extract end-effector position (x, y, z) from an A3 robot observation.

    Expects ``move_mode == "both"`` so that ``tx``, ``ty``, ``tz`` are present
    in the observation.
    """
    if robot.config.is_dual_arm:
        raise NotImplementedError(
            "Dual-arm A3 is not supported by lerobot-find-joint-limits yet."
        )

    return np.array([observation["tx"], observation["ty"], observation["tz"]])


@dataclass
class FindJointLimitsConfig:
    teleop: TeleoperatorConfig
    robot: RobotConfig

    # Path to URDF file for kinematics.
    urdf_path: str | None = None
    target_frame_name: str = "gripper"

    # Duration of the recording phase in seconds
    teleop_time_s: float = 30
    # Duration of the warmup phase in seconds
    warmup_time_s: float = 5
    # Control loop frequency
    control_loop_fps: int = 30


@draccus.wrap()
def find_joint_and_ee_bounds(cfg: FindJointLimitsConfig):
    teleop = make_teleoperator_from_config(cfg.teleop)
    robot = make_robot_from_config(cfg.robot)

    if _is_a3_robot(robot) and robot.config.move_mode != "both":
        raise ValueError(
            "For carm_a3 robots, robot.move_mode must be set to 'both' so that "
            "joint positions and end-effector pose are available simultaneously."
        )

    print(f"Connecting to robot: {cfg.robot.type}...")
    teleop.connect()
    robot.connect()
    print("Devices connected.")

    # Initialize Kinematics (only needed for non-A3 robots)
    kinematics = None
    if not _is_a3_robot(robot):
        if cfg.urdf_path is None:
            print("Error: urdf_path is required for non-A3 robots.")
            robot.disconnect()
            teleop.disconnect()
            return
        try:
            kinematics = RobotKinematics(cfg.urdf_path, cfg.target_frame_name)
        except Exception as e:
            print(f"Error initializing kinematics: {e}")
            print("Ensure URDF path and target frame name are correct.")
            robot.disconnect()
            teleop.disconnect()
            return

    # Initialize variables
    max_pos = None
    min_pos = None
    max_ee = None
    min_ee = None

    start_t = time.perf_counter()
    warmup_done = False

    print("\n" + "=" * 40)
    print(f"  WARMUP PHASE ({cfg.warmup_time_s}s)")
    print("  Move the robot freely to ensure control works.")
    print("  Data is NOT being recorded yet.")
    print("=" * 40 + "\n")

    try:
        while True:
            t0 = time.perf_counter()

            # 1. Teleoperation Control Loop
            action = teleop.get_action()
            robot.send_action(action)

            # 2. Read Observations
            observation = robot.get_observation()

            # 3. Extract joint positions and end-effector position
            if _is_a3_robot(robot):
                # A3 robots can provide joints and/or pose directly via observation,
                # depending on the configured move_mode.
                joint_positions = _get_a3_joint_positions(observation, robot)
                ee_pos = _get_a3_ee_position(observation, robot)
            else:
                joint_positions = np.array([observation[f"{key}.pos"] for key in robot.bus.motors])
                # Forward kinematics to get (x, y, z) translation
                ee_pos = kinematics.forward_kinematics(joint_positions)[:3, 3]

            current_time = time.perf_counter()
            elapsed = current_time - start_t

            # 4. Handle Phases
            if elapsed < cfg.warmup_time_s:
                # Still in warmup
                pass

            else:
                # Phase Transition: Warmup -> Recording
                if not warmup_done:
                    print("\n" + "=" * 40)
                    print("  RECORDING STARTED")
                    print("  Move robot to ALL joint limits.")
                    print("  Press Ctrl+C to stop early and save results.")
                    print("=" * 40 + "\n")

                    # Initialize limits with current position at start of recording
                    if joint_positions is not None:
                        max_pos = joint_positions.copy()
                        min_pos = joint_positions.copy()
                    if ee_pos is not None:
                        max_ee = ee_pos.copy()
                        min_ee = ee_pos.copy()
                    warmup_done = True

                # Update Limits
                if joint_positions is not None:
                    max_pos = np.maximum(max_pos, joint_positions)
                    min_pos = np.minimum(min_pos, joint_positions)
                if ee_pos is not None:
                    max_ee = np.maximum(max_ee, ee_pos)
                    min_ee = np.minimum(min_ee, ee_pos)

                # Time check
                recording_time = elapsed - cfg.warmup_time_s
                remaining = cfg.teleop_time_s - recording_time

                # Simple throttle for print statements (every ~1 sec)
                if int(recording_time * 100) % 100 == 0:
                    print(f"Time remaining: {remaining:.1f}s", end="\r")

                if recording_time > cfg.teleop_time_s:
                    print("\nTime limit reached.")
                    break

            precise_sleep(max(1.0 / cfg.control_loop_fps - (time.perf_counter() - t0), 0.0))

    except KeyboardInterrupt:
        print("\n\nInterrupted by user. Stopping safely...")

    finally:
        # Safety: Disconnect devices
        print("\nDisconnecting devices...")
        robot.disconnect()
        teleop.disconnect()

    # Results Output
    if max_pos is not None or max_ee is not None:
        print("\n" + "=" * 40)
        print("FINAL RESULTS")
        print("=" * 40)

        if max_ee is not None:
            # Rounding for readability
            r_max_ee = np.round(max_ee, 4).tolist()
            r_min_ee = np.round(min_ee, 4).tolist()
            print("\n# End Effector Bounds (x, y, z):")
            print(f"max_ee = {r_max_ee}")
            print(f"min_ee = {r_min_ee}")

        if max_pos is not None:
            # Rounding for readability
            r_max_pos = np.round(max_pos, 4).tolist()
            r_min_pos = np.round(min_pos, 4).tolist()
            print("\n# Joint Position Limits (radians):")
            print(f"max_pos = {r_max_pos}")
            print(f"min_pos = {r_min_pos}")

    else:
        print("No data recorded (exited during warmup).")


def main():
    find_joint_and_ee_bounds()


if __name__ == "__main__":
    main()
