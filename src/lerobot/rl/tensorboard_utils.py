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

import logging
from pathlib import Path

from lerobot.configs.train import TrainPipelineConfig

logger = logging.getLogger(__name__)


class TensorBoardLogger:
    """A helper class to log metrics using TensorBoard."""

    def __init__(self, cfg: TrainPipelineConfig):
        from torch.utils.tensorboard import SummaryWriter

        self.log_dir = Path(cfg.output_dir) / "tensorboard"
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self._writer = SummaryWriter(log_dir=str(self.log_dir))
        self._custom_step_keys: set[str] = set()
        logging.info(f"TensorBoard logs will be saved to {self.log_dir}")

    def log_policy(self, checkpoint_dir: Path) -> None:
        """TensorBoard does not support model artifacts the same way WandB does."""
        pass

    def log_dict(
        self, d: dict, step: int | None = None, mode: str = "train", custom_step_key: str | None = None
    ) -> None:
        if mode not in {"train", "eval"}:
            raise ValueError(mode)
        if step is None and custom_step_key is None:
            raise ValueError("Either step or custom_step_key must be provided.")

        # Reuse the same custom-step handling logic as WandB so that async RL metrics
        # are plotted against the correct x-axis.
        if custom_step_key is not None:
            full_custom_key = f"{mode}/{custom_step_key}"
            if full_custom_key not in self._custom_step_keys:
                self._custom_step_keys.add(full_custom_key)

        if custom_step_key is not None and custom_step_key not in d:
            logging.warning(
                f"custom_step_key '{custom_step_key}' not found in metrics dict. Skipping TensorBoard log."
            )
            return

        current_step = step if step is not None else int(d[custom_step_key])

        for k, v in d.items():
            # Do not log the custom step key itself as a metric.
            if custom_step_key is not None and k == custom_step_key:
                continue
            if not isinstance(v, (int, float)):
                logging.warning(
                    f'TensorBoard logging of key "{k}" was ignored as its type "{type(v)}" is not scalar.'
                )
                continue
            self._writer.add_scalar(f"{mode}/{k}", v, current_step)

    def log_video(self, video_path: str, step: int, mode: str = "train") -> None:
        """TensorBoard video logging is not implemented yet."""
        logging.debug(f"TensorBoard video logging skipped for {video_path}")
