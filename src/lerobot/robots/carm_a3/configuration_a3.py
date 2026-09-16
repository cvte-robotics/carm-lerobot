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

from dataclasses import dataclass, field

from lerobot.cameras import CameraConfig

from ..config import RobotConfig


@dataclass
class ArmConfig:
    """Per-arm configuration parameters."""
    use_mit: bool = False
    enable_action: bool = True
    enable_gripper: bool = True
    gripper_pos_threshold: float = 0.08
    gripper_close_force: float = 10.0


@RobotConfig.register_subclass("a3_follower")
@dataclass
class A3RobotConfig(RobotConfig):
    addr: dict[str, str] = field(
        default_factory=lambda: {
            "left": "ws://localhost:8090"
        }
    )

    is_dual_arm: bool = False

    cameras: dict[str, CameraConfig] = field(default_factory=dict)

    move_mode: str = "joint"  # "joint", "pose", or "both"

    # Single-arm config
    arm: ArmConfig = field(default_factory=ArmConfig)

    # Dual-arm configs
    left_arm: ArmConfig = field(default_factory=ArmConfig)
    right_arm: ArmConfig = field(default_factory=ArmConfig)
