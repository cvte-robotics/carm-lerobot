# !/usr/bin/env python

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
import os
import time
from dataclasses import dataclass
from typing import Any

import gymnasium as gym
import numpy as np
import torch

from lerobot.cameras import opencv  # noqa: F401
from lerobot.configs import parser
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.envs.configs import HILSerlRobotEnvConfig
from lerobot.model.kinematics import RobotKinematics
from lerobot.processor import (
    AddBatchDimensionProcessorStep,
    AddTeleopActionAsComplimentaryDataStep,
    AddTeleopEventsAsInfoStep,
    DataProcessorPipeline,
    DeviceProcessorStep,
    EnvTransition,
    GripperPenaltyProcessorStep,
    GymHILAdapterProcessorStep,
    ImageCropResizeProcessorStep,
    InterventionActionProcessorStep,
    MapDeltaActionToRobotActionStep,
    RelativePoseTeleopProcessorStep,
    MapTensorToDeltaActionDictStep,
    Numpy2TorchActionProcessorStep,
    RewardClassifierProcessorStep,
    RobotActionToPolicyActionProcessorStep,
    RobotObservation,
    TimeLimitProcessorStep,
    Torch2NumpyActionProcessorStep,
    TransitionKey,
    VanillaObservationProcessorStep,
    create_transition,
)
from lerobot.processor.converters import identity_transition
from lerobot.robots import (  # noqa: F401
    RobotConfig,
    make_robot_from_config,
    so_follower,
    carm_a3,
)
from lerobot.robots.carm_a3 import A3Robot
from lerobot.robots.robot import Robot
from lerobot.robots.so_follower.robot_kinematic_processor import (
    EEBoundsAndSafety,
    EEReferenceAndDelta,
    ForwardKinematicsJointsToEEObservation,
    GripperVelocityToJoint,
    InverseKinematicsRLStep,
)
from lerobot.teleoperators import (
    gamepad,  # noqa: F401
    keyboard,  # noqa: F401
    make_teleoperator_from_config,
    so_leader,  # noqa: F401
    a3_leader,
)
from lerobot.teleoperators.teleoperator import Teleoperator
from lerobot.teleoperators.utils import TeleopEvents
from lerobot.utils.constants import ACTION, DONE, OBS_IMAGES, OBS_STATE, REWARD
from lerobot.utils.robot_utils import precise_sleep
from lerobot.utils.utils import log_say
from lerobot.utils.visualization_utils import init_rerun, log_rerun_data

from .joint_observations_processor import JointVelocityProcessorStep, MotorCurrentProcessorStep

logging.basicConfig(level=logging.INFO)


# ---------------------------------------------------------------------------
# Quaternion helpers for relative pose control.
# All quaternions are represented as [x, y, z, w].
# ---------------------------------------------------------------------------

def _quaternion_normalize(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    norm = np.linalg.norm(q)
    if norm < 1e-12:
        return np.array([0.0, 0.0, 0.0, 1.0])
    return q / norm


def _quaternion_multiply(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Hamilton product q1 * q2 with [x, y, z, w] convention."""
    x1, y1, z1, w1 = q1
    x2, y2, z2, w2 = q2
    return np.array(
        [
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        ],
        dtype=np.float64,
    )


def _quaternion_inverse(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    return np.array([-q[0], -q[1], -q[2], q[3]])


def _quaternion_delta(reference: np.ndarray, current: np.ndarray) -> np.ndarray:
    """Return the delta quaternion such that reference * delta == current."""
    return _quaternion_normalize(_quaternion_multiply(_quaternion_inverse(reference), current))


def _quaternion_apply_delta(current: np.ndarray, delta: np.ndarray) -> np.ndarray:
    """Apply a body-frame delta quaternion to the current orientation."""
    return _quaternion_normalize(_quaternion_multiply(current, delta))


@dataclass
class DatasetConfig:
    """Configuration for dataset creation and management."""

    repo_id: str
    task: str
    root: str | None = None
    num_episodes_to_record: int = 5
    replay_episode: int | None = None
    push_to_hub: bool = False


@dataclass
class GymManipulatorConfig:
    """Main configuration for gym manipulator environment."""

    env: HILSerlRobotEnvConfig
    dataset: DatasetConfig
    mode: str | None = None  # Either "record", "replay", None
    device: str = "cpu"
    use_rerun: bool = False  # Stream observations/actions to the Rerun viewer


def reset_follower_position(robot_arm: Robot, target_position: np.ndarray) -> None:
    """Reset robot arm to target position using smooth trajectory."""
    current_position_dict = robot_arm.bus.sync_read("Present_Position")
    current_position = np.array(
        [current_position_dict[name] for name in current_position_dict], dtype=np.float32
    )
    trajectory = torch.from_numpy(
        np.linspace(current_position, target_position, 50)
    )  # NOTE: 30 is just an arbitrary number
    for pose in trajectory:
        action_dict = dict(zip(current_position_dict, pose, strict=False))
        robot_arm.bus.sync_write("Goal_Position", action_dict)
        precise_sleep(0.015)


class RobotEnv(gym.Env):
    """Gym environment for robotic control with human intervention support."""

    def __init__(
        self,
        robot,
        use_gripper: bool = False,
        display_cameras: bool = False,
        reset_pose: list[float] | None = None,
        reset_time_s: float = 5.0,
    ) -> None:
        """Initialize robot environment with configuration options.

        Args:
            robot: Robot interface for hardware communication.
            use_gripper: Whether to include gripper in action space.
            display_cameras: Whether to show camera feeds during execution.
            reset_pose: Joint positions for environment reset.
            reset_time_s: Time to wait during reset.
        """
        super().__init__()

        self.robot = robot
        self.display_cameras = display_cameras

        # Connect to the robot if not already connected.
        if not self.robot.is_connected:
            self.robot.connect()

        # Episode tracking.
        self.current_step = 0
        self.episode_data = None

        self._joint_names = [f"{key}.pos" for key in self.robot.bus.motors]
        self._image_keys = self.robot.cameras.keys()

        self.reset_pose = reset_pose
        self.reset_time_s = reset_time_s

        self.use_gripper = use_gripper

        self._joint_names = list(self.robot.bus.motors.keys())
        self._raw_joint_positions = None

        self._setup_spaces()

    def _get_observation(self) -> RobotObservation:
        """Get current robot observation including joint positions and camera images."""
        obs_dict = self.robot.get_observation()
        raw_joint_joint_position = {f"{name}.pos": obs_dict[f"{name}.pos"] for name in self._joint_names}
        joint_positions = np.array([raw_joint_joint_position[f"{name}.pos"] for name in self._joint_names])

        images = {key: obs_dict[key] for key in self._image_keys}

        return {"agent_pos": joint_positions, "pixels": images, **raw_joint_joint_position}

    def _setup_spaces(self) -> None:
        """Configure observation and action spaces based on robot capabilities."""
        current_observation = self._get_observation()

        observation_spaces = {}

        # Define observation spaces for images and other states.
        if current_observation is not None and "pixels" in current_observation:
            prefix = OBS_IMAGES
            observation_spaces = {
                f"{prefix}.{key}": gym.spaces.Box(
                    low=0, high=255, shape=current_observation["pixels"][key].shape, dtype=np.uint8
                )
                for key in current_observation["pixels"]
            }

        if current_observation is not None:
            agent_pos = current_observation["agent_pos"]
            observation_spaces[OBS_STATE] = gym.spaces.Box(
                low=0,
                high=10,
                shape=agent_pos.shape,
                dtype=np.float32,
            )

        self.observation_space = gym.spaces.Dict(observation_spaces)

        # Define the action space for joint positions along with setting an intervention flag.
        action_dim = 3
        bounds = {}
        bounds["min"] = -np.ones(action_dim)
        bounds["max"] = np.ones(action_dim)

        if self.use_gripper:
            action_dim += 1
            bounds["min"] = np.concatenate([bounds["min"], [0]])
            bounds["max"] = np.concatenate([bounds["max"], [2]])

        self.action_space = gym.spaces.Box(
            low=bounds["min"],
            high=bounds["max"],
            shape=(action_dim,),
            dtype=np.float32,
        )

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[RobotObservation, dict[str, Any]]:
        """Reset environment to initial state.

        Args:
            seed: Random seed for reproducibility.
            options: Additional reset options.

        Returns:
            Tuple of (observation, info) dictionaries.
        """
        # Reset the robot
        # self.robot.reset()
        start_time = time.perf_counter()
        if self.reset_pose is not None:
            log_say("Reset the environment.", play_sounds=True)
            reset_follower_position(self.robot, np.array(self.reset_pose))
            log_say("Reset the environment done.", play_sounds=True)

        precise_sleep(max(self.reset_time_s - (time.perf_counter() - start_time), 0.0))

        super().reset(seed=seed, options=options)

        # Reset episode tracking variables.
        self.current_step = 0
        self.episode_data = None
        obs = self._get_observation()
        self._raw_joint_positions = {f"{key}.pos": obs[f"{key}.pos"] for key in self._joint_names}
        return obs, {TeleopEvents.IS_INTERVENTION: False}

    def step(self, action) -> tuple[RobotObservation, float, bool, bool, dict[str, Any]]:
        """Execute one environment step with given action."""
        joint_targets_dict = {f"{key}.pos": action[i] for i, key in enumerate(self.robot.bus.motors.keys())}

        self.robot.send_action(joint_targets_dict)

        obs = self._get_observation()

        self._raw_joint_positions = {f"{key}.pos": obs[f"{key}.pos"] for key in self._joint_names}

        if self.display_cameras:
            self.render()

        self.current_step += 1

        reward = 0.0
        terminated = False
        truncated = False

        return (
            obs,
            reward,
            terminated,
            truncated,
            {TeleopEvents.IS_INTERVENTION: False},
        )

    def render(self) -> None:
        """Display robot camera feeds."""
        import cv2

        current_observation = self._get_observation()
        if current_observation is not None:
            image_keys = [key for key in current_observation if "image" in key]

            for key in image_keys:
                cv2.imshow(key, cv2.cvtColor(current_observation[key].numpy(), cv2.COLOR_RGB2BGR))
                cv2.waitKey(1)

    def close(self) -> None:
        """Close environment and disconnect robot."""
        if self.robot.is_connected:
            self.robot.disconnect()

    def get_raw_joint_positions(self) -> dict[str, float]:
        """Get raw joint positions."""
        return self._raw_joint_positions


class A3RobotEnv(gym.Env):
    """Gym environment for carm_a3 robots with pose/joint control support."""

    def __init__(
        self,
        robot,
        use_gripper: bool = True,
        display_cameras: bool = False,
        reset_pose: list[float] | None = None,
        reset_gripper_position: float | None = None,
        reset_time_s: float = 5.0,
        max_gripper_pos: float | None = None,
        end_effector_bounds: dict[str, list[float]] | None = None,
    ) -> None:
        super().__init__()

        self.robot = robot
        self.use_gripper = use_gripper
        self.display_cameras = display_cameras
        self.reset_pose = reset_pose
        self.reset_gripper_position = reset_gripper_position
        self.reset_time_s = reset_time_s
        self.max_gripper_pos = max_gripper_pos if max_gripper_pos is not None else 0.08
        self.end_effector_bounds = end_effector_bounds
        self.current_step = 0

        if not self.robot.is_connected:
            self.robot.connect()

        move_mode = self.robot.config.move_mode
        if move_mode != "pose":
            logger.warning(
                "A3RobotEnv is configured for HIL-SERL relative pose control, "
                "but move_mode='%s' was requested. Only 'pose' is supported for "
                "relative actions; joint mode will receive absolute actions.",
                move_mode,
            )

        # Build the ordered list of action keys based on the robot's move_mode.
        self._action_keys = self._build_action_keys(use_gripper)

        self._setup_spaces()

    def _build_action_keys(self, use_gripper: bool) -> list[str]:
        """Return the ordered action keys expected by the robot.

        For pose-mode A3 HIL-SERL we use relative actions: the policy outputs
        delta pose and delta gripper, which the environment integrates into
        absolute commands before sending to the hardware.
        """
        if self.robot.config.is_dual_arm:
            raise NotImplementedError("Dual-arm A3 is not supported in A3RobotEnv yet.")

        move_mode = self.robot.config.move_mode
        keys = []
        if move_mode == "joint":
            keys.extend([f"joint{i}" for i in range(6)])
        elif move_mode == "pose":
            keys.extend(["delta_tx", "delta_ty", "delta_tz", "delta_qx", "delta_qy", "delta_qz", "delta_qw"])
        else:
            raise ValueError(f"A3RobotEnv only supports move_mode='joint' or 'pose', got '{move_mode}'")
        if use_gripper:
            gripper_key = "delta_gripper" if move_mode == "pose" else "gripper"
            keys.append(gripper_key)
        return keys

    def _action_dict_from_array(self, action) -> dict[str, float]:
        """Convert an array/tensor action into the dict format expected by A3Robot."""
        if isinstance(action, dict):
            return {k: float(v) for k, v in action.items()}
        if isinstance(action, torch.Tensor):
            action = action.detach().cpu().numpy()
        action = np.asarray(action).flatten()
        if len(action) != len(self._action_keys):
            raise ValueError(
                f"Action dimension mismatch: expected {len(self._action_keys)} "
                f"({self._action_keys}), got {len(action)}"
            )
        return {key: float(action[i]) for i, key in enumerate(self._action_keys)}

    def _get_observation(self) -> RobotObservation:
        """Get current robot observation including state and camera images."""
        obs_dict = self.robot.get_observation()

        # State vector: all motor-related keys in the order defined by the robot.
        motor_keys = [k for k in self.robot.observation_features if k not in self.robot.cameras]
        agent_pos = np.array([obs_dict[k] for k in motor_keys], dtype=np.float32)

        images = {key: obs_dict[key] for key in self.robot.cameras}

        return {"agent_pos": agent_pos, "pixels": images, **obs_dict}

    def _setup_spaces(self) -> None:
        """Configure observation and action spaces based on robot capabilities."""
        current_observation = self._get_observation()

        observation_spaces = {}
        if current_observation is not None and "pixels" in current_observation:
            prefix = OBS_IMAGES
            observation_spaces = {
                f"{prefix}.{key}": gym.spaces.Box(
                    low=0, high=255, shape=current_observation["pixels"][key].shape, dtype=np.uint8
                )
                for key in current_observation["pixels"]
            }

        if current_observation is not None:
            agent_pos = current_observation["agent_pos"]
            observation_spaces[OBS_STATE] = gym.spaces.Box(
                low=-np.inf,
                high=np.inf,
                shape=agent_pos.shape,
                dtype=np.float32,
            )

        self.observation_space = gym.spaces.Dict(observation_spaces)

        # Action space bounds are kept conservative. Adjust dataset_stats / action
        # normalization in the SAC config to match the real robot workspace.
        move_mode = self.robot.config.move_mode
        low, high = [], []
        if move_mode == "joint":
            for _ in range(6):
                low.append(-np.pi)
                high.append(np.pi)
        elif move_mode == "pose":
            # Relative position deltas per control step (meters).
            for _ in range(3):
                low.append(-0.05)
                high.append(0.05)
            # Relative quaternion deltas. Kept near identity to avoid singularities.
            for _ in range(4):
                low.append(-0.2)
                high.append(0.2)
        else:
            raise ValueError(f"A3RobotEnv only supports move_mode='joint' or 'pose', got '{move_mode}'")
        if "delta_gripper" in self._action_keys:
            # Relative gripper position delta (meters).
            low.append(-0.02)
            high.append(0.02)
        elif "gripper" in self._action_keys:
            low.append(0.0)
            high.append(self.max_gripper_pos)

        self.action_space = gym.spaces.Box(
            low=np.array(low, dtype=np.float32),
            high=np.array(high, dtype=np.float32),
            dtype=np.float32,
        )

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[RobotObservation, dict[str, Any]]:
        """Reset environment to initial state."""
        super().reset(seed=seed, options=options)

        start_time = time.perf_counter()
        if self.reset_pose is not None:
            log_say("Reset the environment.", play_sounds=True)
            # Use joint control for reset. The first 6 values are interpreted as
            # joint positions regardless of move_mode.
            reset_joints = [float(v) for v in self.reset_pose[:6]]
            self.robot.arm.move_joint(reset_joints, tm=2, is_sync=True)
            # Reset gripper to the configured position if enabled.
            if self.use_gripper:
                gripper_target = self.reset_gripper_position if self.reset_gripper_position is not None else 0.08
                gripper_force = self.robot.config.arm.gripper_close_force
                self.robot.arm.set_gripper(gripper_target, gripper_force)
            log_say("Reset the environment done.", play_sounds=True)

        precise_sleep(max(self.reset_time_s - (time.perf_counter() - start_time), 0.0))

        self.current_step = 0
        obs = self._get_observation()
        return obs, {TeleopEvents.IS_INTERVENTION: False}

    def step(self, action) -> tuple[RobotObservation, float, bool, bool, dict[str, Any]]:
        """Execute one environment step."""
        action_dict = self._action_dict_from_array(action)
        move_mode = self.robot.config.move_mode

        if move_mode == "joint":
            # Joint-mode A3 receives absolute joint/gripper targets directly.
            self.robot.send_action(action_dict)
        elif move_mode == "pose":
            # Pose-mode A3 receives relative pose + delta gripper. Integrate with
            # the current observed pose to produce an absolute target command.
            obs_dict = self.robot.get_observation()
            current_pos = np.array([obs_dict["tx"], obs_dict["ty"], obs_dict["tz"]], dtype=np.float64)
            current_quat = _quaternion_normalize(
                np.array([obs_dict["qx"], obs_dict["qy"], obs_dict["qz"], obs_dict["qw"]], dtype=np.float64)
            )
            current_gripper = float(obs_dict.get("gripper", 0.0))

            target_pos = current_pos + np.array(
                [
                    action_dict.get("delta_tx", 0.0),
                    action_dict.get("delta_ty", 0.0),
                    action_dict.get("delta_tz", 0.0),
                ],
                dtype=np.float64,
            )
            if self.end_effector_bounds is not None:
                target_pos = np.clip(
                    target_pos,
                    np.array(self.end_effector_bounds["min"], dtype=np.float64),
                    np.array(self.end_effector_bounds["max"], dtype=np.float64),
                )
            # Policy outputs quaternion delta relative to identity (identity == [0,0,0,0]).
            delta_quat = _quaternion_normalize(
                np.array(
                    [
                        action_dict.get("delta_qx", 0.0),
                        action_dict.get("delta_qy", 0.0),
                        action_dict.get("delta_qz", 0.0),
                        action_dict.get("delta_qw", 0.0) + 1.0,
                    ],
                    dtype=np.float64,
                )
            )
            target_quat = _quaternion_apply_delta(current_quat, delta_quat)

            absolute_action = {
                "tx": float(target_pos[0]),
                "ty": float(target_pos[1]),
                "tz": float(target_pos[2]),
                "qx": float(target_quat[0]),
                "qy": float(target_quat[1]),
                "qz": float(target_quat[2]),
                "qw": float(target_quat[3]),
            }
            if self.use_gripper:
                delta_gripper = action_dict.get("delta_gripper", 0.0)
                target_gripper = float(np.clip(current_gripper + delta_gripper, 0.0, self.max_gripper_pos))
                absolute_action["gripper"] = target_gripper

            self.robot.send_action(absolute_action)
        else:
            raise ValueError(f"A3RobotEnv only supports move_mode='joint' or 'pose', got '{move_mode}'")

        obs = self._get_observation()

        if self.display_cameras:
            self.render()

        self.current_step += 1

        reward = 0.0
        terminated = False
        truncated = False

        return (
            obs,
            reward,
            terminated,
            truncated,
            {TeleopEvents.IS_INTERVENTION: False},
        )

    def render(self) -> None:
        """Display robot camera feeds."""
        import cv2

        current_observation = self._get_observation()
        if current_observation is not None:
            image_keys = [key for key in current_observation if "image" in key]

            for key in image_keys:
                cv2.imshow(key, cv2.cvtColor(current_observation[key].numpy(), cv2.COLOR_RGB2BGR))
                cv2.waitKey(1)

    def close(self) -> None:
        """Close environment and disconnect robot."""
        if self.robot.is_connected:
            self.robot.disconnect()

    def get_raw_joint_positions(self) -> dict[str, float]:
        """Return the raw motor state as a dict."""
        obs = self.robot.get_observation()
        return {
            k: float(obs[k])
            for k in self.robot.observation_features
            if k not in self.robot.cameras
        }

    @property
    def action_features(self) -> dict[str, type]:
        """Return the dataset action feature names for this environment."""
        return {key: float for key in self._action_keys}


def _kill_stale_rerun_viewers() -> None:
    """Terminate any previously spawned Rerun viewer processes.

    Rerun viewers spawned by `rr.spawn()` inherit file descriptors from the
    parent process. If a previous run opened the camera before spawning the
    viewer, the stale viewer may keep the camera device open and prevent a new
    run from connecting. This helper cleans up those stale processes before we
    start a fresh viewer.
    """
    try:
        import psutil
    except ImportError:
        return

    current_pid = os.getpid()
    for proc in psutil.process_iter(["pid", "cmdline"]):
        if proc.info["pid"] == current_pid:
            continue
        cmdline = proc.info["cmdline"] or []
        if any("rerun" in part.lower() for part in cmdline):
            try:
                logging.info(f"Terminating stale Rerun viewer process {proc.pid}")
                proc.terminate()
                proc.wait(timeout=2)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass


def make_robot_env(cfg: HILSerlRobotEnvConfig) -> tuple[gym.Env, Any]:
    """Create robot environment from configuration.

    Args:
        cfg: Environment configuration.

    Returns:
        Tuple of (gym environment, teleoperator device).
    """
    # Check if this is a GymHIL simulation environment
    if cfg.name == "gym_hil":
        assert cfg.robot is None and cfg.teleop is None, "GymHIL environment does not support robot or teleop"
        import gym_hil  # noqa: F401

        # Extract gripper settings with defaults
        use_gripper = cfg.processor.gripper.use_gripper if cfg.processor.gripper is not None else True
        gripper_penalty = cfg.processor.gripper.gripper_penalty if cfg.processor.gripper is not None else 0.0

        env = gym.make(
            f"gym_hil/{cfg.task}",
            image_obs=True,
            render_mode="human",
            use_gripper=use_gripper,
            gripper_penalty=gripper_penalty,
        )

        return env, None

    # Real robot environment
    assert cfg.robot is not None, "Robot config must be provided for real robot environment"
    assert cfg.teleop is not None, "Teleop config must be provided for real robot environment"

    robot = make_robot_from_config(cfg.robot)
    teleop_device = make_teleoperator_from_config(cfg.teleop)
    teleop_device.connect()

    # Create base environment with safe defaults
    use_gripper = cfg.processor.gripper.use_gripper if cfg.processor.gripper is not None else True
    display_cameras = (
        cfg.processor.observation.display_cameras if cfg.processor.observation is not None else False
    )
    reset_pose = cfg.processor.reset.fixed_reset_joint_positions if cfg.processor.reset is not None else None
    reset_gripper_position = (
        cfg.processor.reset.fixed_reset_gripper_position if cfg.processor.reset is not None else None
    )

    if isinstance(robot, A3Robot):
        env = A3RobotEnv(
            robot=robot,
            use_gripper=use_gripper,
            display_cameras=display_cameras,
            reset_pose=reset_pose,
            reset_gripper_position=reset_gripper_position,
            reset_time_s=cfg.processor.reset.reset_time_s if cfg.processor.reset is not None else 5.0,
            max_gripper_pos=cfg.processor.max_gripper_pos,
            end_effector_bounds=cfg.processor.end_effector_bounds,
        )
    else:
        env = RobotEnv(
            robot=robot,
            use_gripper=use_gripper,
            display_cameras=display_cameras,
            reset_pose=reset_pose,
        )

    return env, teleop_device


def make_processors(
    env: gym.Env, teleop_device: Teleoperator | None, cfg: HILSerlRobotEnvConfig, device: str = "cpu"
) -> tuple[
    DataProcessorPipeline[EnvTransition, EnvTransition], DataProcessorPipeline[EnvTransition, EnvTransition]
]:
    """Create environment and action processors.

    Args:
        env: Robot environment instance.
        teleop_device: Teleoperator device for intervention.
        cfg: Processor configuration.
        device: Target device for computations.

    Returns:
        Tuple of (environment processor, action processor).
    """
    terminate_on_success = (
        cfg.processor.reset.terminate_on_success if cfg.processor.reset is not None else True
    )

    if cfg.name == "gym_hil":
        action_pipeline_steps = [
            InterventionActionProcessorStep(terminate_on_success=terminate_on_success),
            Torch2NumpyActionProcessorStep(),
        ]

        env_pipeline_steps = [
            GymHILAdapterProcessorStep(),
            Numpy2TorchActionProcessorStep(),
            VanillaObservationProcessorStep(),
            AddBatchDimensionProcessorStep(),
            DeviceProcessorStep(device=device),
        ]

        return DataProcessorPipeline(
            steps=env_pipeline_steps, to_transition=identity_transition, to_output=identity_transition
        ), DataProcessorPipeline(
            steps=action_pipeline_steps, to_transition=identity_transition, to_output=identity_transition
        )

    # Full processor pipeline for real robot environment
    is_a3_env = isinstance(env, A3RobotEnv)

    # Set up kinematics solver if inverse kinematics is configured.
    # A3 robots do not use IK; they receive pose/joint actions directly.
    kinematics_solver = None
    motor_names = None
    if cfg.processor.inverse_kinematics is not None and not is_a3_env:
        motor_names = list(env.robot.bus.motors.keys())
        kinematics_solver = RobotKinematics(
            urdf_path=cfg.processor.inverse_kinematics.urdf_path,
            target_frame_name=cfg.processor.inverse_kinematics.target_frame_name,
            joint_names=motor_names,
        )

    env_pipeline_steps = [VanillaObservationProcessorStep()]

    if cfg.processor.observation is not None:
        # A3 robots already provide velocity/current/pose through their own observation.
        if cfg.processor.observation.add_joint_velocity_to_observation and not is_a3_env:
            env_pipeline_steps.append(JointVelocityProcessorStep(dt=1.0 / cfg.fps))
        if cfg.processor.observation.add_current_to_observation and not is_a3_env:
            env_pipeline_steps.append(MotorCurrentProcessorStep(robot=env.robot))

    add_ee_pose = (
        cfg.processor.observation is not None and cfg.processor.observation.add_ee_pose_to_observation
    )
    if kinematics_solver is not None and add_ee_pose:
        env_pipeline_steps.append(
            ForwardKinematicsJointsToEEObservation(
                kinematics=kinematics_solver,
                motor_names=motor_names,
            )
        )

    if cfg.processor.image_preprocessing is not None:
        env_pipeline_steps.append(
            ImageCropResizeProcessorStep(
                crop_params_dict=cfg.processor.image_preprocessing.crop_params_dict,
                resize_size=cfg.processor.image_preprocessing.resize_size,
            )
        )

    # Add time limit processor if reset config exists
    if cfg.processor.reset is not None:
        env_pipeline_steps.append(
            TimeLimitProcessorStep(max_episode_steps=int(cfg.processor.reset.control_time_s * cfg.fps))
        )

    # Add gripper penalty processor if gripper config exists and enabled
    # Only add if max_gripper_pos is explicitly configured (required for normalization)
    if (
        cfg.processor.gripper is not None
        and cfg.processor.gripper.use_gripper
        and cfg.processor.max_gripper_pos is not None
    ):
        env_pipeline_steps.append(
            GripperPenaltyProcessorStep(
                penalty=cfg.processor.gripper.gripper_penalty,
                max_gripper_pos=cfg.processor.max_gripper_pos,
            )
        )

    if (
        cfg.processor.reward_classifier is not None
        and cfg.processor.reward_classifier.pretrained_path is not None
    ):
        env_pipeline_steps.append(
            RewardClassifierProcessorStep(
                pretrained_path=cfg.processor.reward_classifier.pretrained_path,
                device=device,
                success_threshold=cfg.processor.reward_classifier.success_threshold,
                success_reward=cfg.processor.reward_classifier.success_reward,
                terminate_on_success=terminate_on_success,
            )
        )

    env_pipeline_steps.append(AddBatchDimensionProcessorStep())
    env_pipeline_steps.append(DeviceProcessorStep(device=device))

    action_pipeline_steps = [
        AddTeleopActionAsComplimentaryDataStep(teleop_device=teleop_device),
        AddTeleopEventsAsInfoStep(teleop_device=teleop_device),
    ]

    # A3 leader arms report absolute poses, but the policy learns relative deltas.
    if is_a3_env:
        action_pipeline_steps.append(RelativePoseTeleopProcessorStep())

    action_pipeline_steps.append(
        InterventionActionProcessorStep(
            use_gripper=cfg.processor.gripper.use_gripper if cfg.processor.gripper is not None else False,
            terminate_on_success=terminate_on_success,
        )
    )

    # Replace InverseKinematicsProcessor with new kinematic processors
    if cfg.processor.inverse_kinematics is not None and kinematics_solver is not None and not is_a3_env:
        # Add EE bounds and safety processor
        inverse_kinematics_steps = [
            MapTensorToDeltaActionDictStep(
                use_gripper=cfg.processor.gripper.use_gripper if cfg.processor.gripper is not None else False
            ),
            MapDeltaActionToRobotActionStep(),
            EEReferenceAndDelta(
                kinematics=kinematics_solver,
                end_effector_step_sizes=cfg.processor.inverse_kinematics.end_effector_step_sizes,
                motor_names=motor_names,
                use_latched_reference=False,
                use_ik_solution=True,
            ),
            EEBoundsAndSafety(
                end_effector_bounds=cfg.processor.inverse_kinematics.end_effector_bounds,
            ),
            GripperVelocityToJoint(
                clip_max=cfg.processor.max_gripper_pos,
                speed_factor=1.0,
                discrete_gripper=True,
            ),
            InverseKinematicsRLStep(
                kinematics=kinematics_solver, motor_names=motor_names, initial_guess_current_joints=False
            ),
        ]
        action_pipeline_steps.extend(inverse_kinematics_steps)
        action_pipeline_steps.append(RobotActionToPolicyActionProcessorStep(motor_names=motor_names))

    return DataProcessorPipeline(
        steps=env_pipeline_steps, to_transition=identity_transition, to_output=identity_transition
    ), DataProcessorPipeline(
        steps=action_pipeline_steps, to_transition=identity_transition, to_output=identity_transition
    )


def step_env_and_process_transition(
    env: gym.Env,
    transition: EnvTransition,
    action: torch.Tensor,
    env_processor: DataProcessorPipeline[EnvTransition, EnvTransition],
    action_processor: DataProcessorPipeline[EnvTransition, EnvTransition],
) -> EnvTransition:
    """
    Execute one step with processor pipeline.

    Args:
        env: The robot environment
        transition: Current transition state
        action: Action to execute
        env_processor: Environment processor
        action_processor: Action processor

    Returns:
        Processed transition with updated state.
    """

    # Create action transition
    transition[TransitionKey.ACTION] = action
    transition[TransitionKey.OBSERVATION] = (
        env.get_raw_joint_positions() if hasattr(env, "get_raw_joint_positions") else {}
    )
    processed_action_transition = action_processor(transition)
    processed_action = processed_action_transition[TransitionKey.ACTION]

    obs, reward, terminated, truncated, info = env.step(processed_action)

    reward = reward + processed_action_transition[TransitionKey.REWARD]
    terminated = terminated or processed_action_transition[TransitionKey.DONE]
    truncated = truncated or processed_action_transition[TransitionKey.TRUNCATED]
    complementary_data = processed_action_transition[TransitionKey.COMPLEMENTARY_DATA].copy()
    new_info = processed_action_transition[TransitionKey.INFO].copy()
    new_info.update(info)

    new_transition = create_transition(
        observation=obs,
        action=processed_action,
        reward=reward,
        done=terminated,
        truncated=truncated,
        info=new_info,
        complementary_data=complementary_data,
    )
    new_transition = env_processor(new_transition)

    return new_transition


def _reset_teleop_state(teleop_device: Teleoperator) -> None:
    """Reset the teleoperator's internal state at episode boundaries.

    This avoids stale state (intervention flag, pressed-key tracking, etc.) from
    the previous episode carrying over into the next episode. The implementation
    is generic and only mutates the device if the expected attributes exist.
    """
    if hasattr(teleop_device, "_intervention_active"):
        teleop_device._intervention_active = False
    if hasattr(teleop_device, "event_queue"):
        try:
            while not teleop_device.event_queue.empty():
                teleop_device.event_queue.get_nowait()
        except Exception:
            pass
    if hasattr(teleop_device, "misc_keys_queue"):
        try:
            while not teleop_device.misc_keys_queue.empty():
                teleop_device.misc_keys_queue.get_nowait()
        except Exception:
            pass
    if hasattr(teleop_device, "_prev_pressed"):
        teleop_device._prev_pressed.clear()
    if hasattr(teleop_device, "current_pressed"):
        teleop_device.current_pressed.clear()


def control_loop(
    env: gym.Env,
    env_processor: DataProcessorPipeline[EnvTransition, EnvTransition],
    action_processor: DataProcessorPipeline[EnvTransition, EnvTransition],
    teleop_device: Teleoperator,
    cfg: GymManipulatorConfig,
) -> None:
    """Main control loop for robot environment interaction.
    if cfg.mode == "record": then a dataset will be created and recorded

    Args:
     env: The robot environment
     env_processor: Environment processor
     action_processor: Action processor
     teleop_device: Teleoperator device
     cfg: gym_manipulator configuration
    """
    dt = 1.0 / cfg.env.fps

    print(f"Starting control loop at {cfg.env.fps} FPS")
    print("Controls:")
    print("- Use gamepad/teleop device for intervention")
    print("- When not intervening, robot will stay still")
    print("- Press Ctrl+C to exit")

    # Reset environment and processors
    obs, info = env.reset()
    _reset_teleop_state(teleop_device)
    complementary_data = (
        {"raw_joint_positions": info.pop("raw_joint_positions")} if "raw_joint_positions" in info else {}
    )
    env_processor.reset()
    action_processor.reset()

    # Process initial observation
    transition = create_transition(observation=obs, info=info, complementary_data=complementary_data)
    transition = env_processor(data=transition)

    global_step = 0
    if cfg.use_rerun:
        log_transition_to_rerun(transition, global_step)

    # Determine if gripper is used
    use_gripper = cfg.env.processor.gripper.use_gripper if cfg.env.processor.gripper is not None else True

    dataset = None
    if cfg.mode == "record":
        if isinstance(env, A3RobotEnv):
            # A3 uses relative pose + delta gripper actions; use the env's action feature names.
            action_features = {
                "dtype": "float32",
                "shape": env.action_space.shape,
                "names": list(env.action_features.keys()),
            }
        elif teleop_device:
            action_features = teleop_device.action_features
            # Some teleoperators (e.g. A3Leader) return a {name: type} mapping instead of the
            # dataset feature descriptor. Convert it when necessary.
            if isinstance(action_features, dict) and "dtype" not in action_features:
                action_features = {
                    "dtype": "float32",
                    "shape": (len(action_features),),
                    "names": list(action_features.keys()),
                }
        else:
            action_features = {
                "dtype": "float32",
                "shape": (4,),
                "names": ["delta_x", "delta_y", "delta_z", "gripper"],
            }
        features = {
            ACTION: action_features,
            REWARD: {"dtype": "float32", "shape": (1,), "names": None},
            DONE: {"dtype": "bool", "shape": (1,), "names": None},
        }
        if use_gripper:
            features["complementary_info.discrete_penalty"] = {
                "dtype": "float32",
                "shape": (1,),
                "names": ["discrete_penalty"],
            }

        for key, value in transition[TransitionKey.OBSERVATION].items():
            if key == OBS_STATE:
                features[key] = {
                    "dtype": "float32",
                    "shape": value.squeeze(0).shape,
                    "names": None,
                }
            if "image" in key:
                features[key] = {
                    "dtype": "video",
                    "shape": value.squeeze(0).shape,
                    "names": ["channels", "height", "width"],
                }

        # Create dataset
        dataset = LeRobotDataset.create(
            cfg.dataset.repo_id,
            cfg.env.fps,
            root=cfg.dataset.root,
            use_videos=True,
            image_writer_threads=4,
            image_writer_processes=0,
            features=features,
        )

    episode_idx = 0
    episode_step = 0
    episode_start_time = time.perf_counter()

    if cfg.mode == "record":
        print(
            f"Starting data collection: {cfg.dataset.num_episodes_to_record} episodes "
            f"will be recorded to repo_id='{cfg.dataset.repo_id}'"
        )

    interrupted = False
    try:
        while episode_idx < cfg.dataset.num_episodes_to_record:
            global_step += 1
            step_start_time = time.perf_counter()
    
            if episode_step == 0:
                if cfg.mode == "record":
                    print(
                        f"Recording episode {episode_idx}/{cfg.dataset.num_episodes_to_record}"
                    )
                episode_start_time = time.perf_counter()
    
            # Create a neutral action (no movement). A3RobotEnv now expects relative actions,
            # so a zero vector means "hold the current pose".
            neutral_action = torch.zeros(env.action_space.shape, dtype=torch.float32)
    
            # Use the new step function
            transition = step_env_and_process_transition(
                env=env,
                transition=transition,
                action=neutral_action,
                env_processor=env_processor,
                action_processor=action_processor,
            )
            if cfg.use_rerun:
                log_transition_to_rerun(transition, global_step)

            terminated = transition.get(TransitionKey.DONE, False)
            truncated = transition.get(TransitionKey.TRUNCATED, False)
    
            if cfg.mode == "record":
                observations = {
                    k: v.squeeze(0).cpu()
                    for k, v in transition[TransitionKey.OBSERVATION].items()
                    if isinstance(v, torch.Tensor)
                }
                # Use teleop_action if available, otherwise use the action from the transition
                action_to_record = transition[TransitionKey.COMPLEMENTARY_DATA].get(
                    "teleop_action", transition[TransitionKey.ACTION]
                )
                frame = {
                    **observations,
                    ACTION: action_to_record.cpu(),
                    REWARD: np.array([transition[TransitionKey.REWARD]], dtype=np.float32),
                    DONE: np.array([terminated or truncated], dtype=bool),
                }
                if use_gripper:
                    discrete_penalty = transition[TransitionKey.COMPLEMENTARY_DATA].get("discrete_penalty", 0.0)
                    frame["complementary_info.discrete_penalty"] = np.array([discrete_penalty], dtype=np.float32)
    
                if dataset is not None:
                    frame["task"] = cfg.dataset.task
                    dataset.add_frame(frame)
    
            episode_step += 1
    
            # Handle episode termination
            if terminated or truncated:
                episode_time = time.perf_counter() - episode_start_time
                success = transition[TransitionKey.INFO].get(TeleopEvents.SUCCESS, False)
                rerecord = transition[TransitionKey.INFO].get(TeleopEvents.RERECORD_EPISODE, False)
    
                if rerecord:
                    result = "rerecord"
                elif terminated and success:
                    result = "success"
                elif terminated:
                    result = "failure"
                else:
                    result = "timeout"
    
                print(
                    f"Episode {episode_idx} ended in {episode_time:.1f}s "
                    f"(result={result}, reward={transition[TransitionKey.REWARD]:.2f})"
                )
                episode_step = 0
    
                if dataset is not None:
                    if rerecord:
                        print(f"Re-recording episode {episode_idx}")
                        dataset.clear_episode_buffer()
                    else:
                        print(f"Saving episode {episode_idx}")
                        dataset.save_episode()
    
                episode_idx += 1
    
                # Reset for new episode
                obs, info = env.reset()
                _reset_teleop_state(teleop_device)
                env_processor.reset()
                action_processor.reset()
    
                transition = create_transition(observation=obs, info=info)
                transition = env_processor(transition)
    
            # Maintain fps timing
            precise_sleep(max(dt - (time.perf_counter() - step_start_time), 0.0))
    
        if dataset is not None and cfg.dataset.push_to_hub:
            logging.info("Finalizing dataset before pushing to hub")
            dataset.finalize()
            logging.info("Pushing dataset to hub")
            dataset.push_to_hub()

    except KeyboardInterrupt:
        interrupted = True
        print("\nCtrl+C pressed. Stopping data collection...")
    finally:
        if interrupted and dataset is not None:
            print("Discarding current episode and cleaning up...")
            dataset.clear_episode_buffer()
        if teleop_device is not None and teleop_device.is_connected:
            teleop_device.disconnect()
        env.close()


def log_transition_to_rerun(transition: EnvTransition, step: int) -> None:
    """Convert a processed transition to numpy-compatible dicts and log to Rerun."""
    import rerun as rr

    rr.set_time("step", sequence=step)

    observation = transition.get(TransitionKey.OBSERVATION, {})
    action = transition.get(TransitionKey.ACTION)

    np_observation = {}
    images = {}
    for k, v in observation.items():
        if isinstance(v, torch.Tensor):
            v = v.detach().cpu()
            if v.ndim >= 1 and v.shape[0] == 1:
                v = v.squeeze(0)
            v = v.numpy()
        if isinstance(v, np.ndarray) and "image" in k and v.ndim == 3 and v.shape[0] in (1, 3, 4):
            v = np.transpose(v, (1, 2, 0))
            images[k] = v
        else:
            np_observation[k] = v

    np_action = None
    if action is not None:
        if isinstance(action, torch.Tensor):
            np_action = action.detach().cpu().squeeze(0).numpy()
        elif isinstance(action, np.ndarray):
            np_action = action
        elif isinstance(action, dict):
            np_action = {k: float(v) for k, v in action.items()}

    # `log_rerun_data` expects actions as a dict of scalars, not a flat array.
    log_rerun_data(observation=np_observation, action=None)

    # Log the executed action as individual scalar values.
    if isinstance(np_action, np.ndarray) and np_action.ndim == 1:
        for i, val in enumerate(np_action):
            rr.log(f"action_{i}", rr.Scalars(float(val)))

    # Log images as timeless entities so the viewer always shows the latest frame.
    # This keeps the live camera feed updating even when the timeline is paused.
    rr.reset_time()
    for k, img in images.items():
        rr.log(k, rr.Image(img))


def replay_trajectory(
    env: gym.Env, action_processor: DataProcessorPipeline, cfg: GymManipulatorConfig
) -> None:
    """Replay recorded trajectory on robot environment."""
    assert cfg.dataset.replay_episode is not None, "Replay episode must be provided for replay"

    dataset = LeRobotDataset(
        cfg.dataset.repo_id,
        root=cfg.dataset.root,
        episodes=[cfg.dataset.replay_episode],
        download_videos=False,
    )
    actions = dataset.select_columns(ACTION)

    _, info = env.reset()

    for action_data in actions:
        start_time = time.perf_counter()
        transition = create_transition(
            observation=env.get_raw_joint_positions() if hasattr(env, "get_raw_joint_positions") else {},
            action=action_data[ACTION],
        )
        transition = action_processor(transition)
        env.step(transition[TransitionKey.ACTION])
        precise_sleep(max(1 / cfg.env.fps - (time.perf_counter() - start_time), 0.0))


@parser.wrap()
def main(cfg: GymManipulatorConfig) -> None:
    """Main entry point for gym manipulator script."""
    if cfg.use_rerun:
        # Clean up any stale viewer from a previous run, then start a fresh one
        # *before* opening the camera so the viewer cannot inherit the camera fd.
        _kill_stale_rerun_viewers()
        init_rerun(session_name="gym_manipulator")

    env, teleop_device = make_robot_env(cfg.env)
    env_processor, action_processor = make_processors(env, teleop_device, cfg.env, cfg.device)

    print("Environment observation space:", env.observation_space)
    print("Environment action space:", env.action_space)
    print("Environment processor:", env_processor)
    print("Action processor:", action_processor)

    if cfg.mode == "replay":
        replay_trajectory(env, action_processor, cfg)
        exit()

    control_loop(env, env_processor, action_processor, teleop_device, cfg)


if __name__ == "__main__":
    main()
