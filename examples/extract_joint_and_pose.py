"""Split a "both"-mode A3 dataset into a joint dataset and a pose dataset.

When recording with `move_mode="both"`, each frame stores:
  - joint positions (joint{i})
  - pose (tx, ty, tz, qx, qy, qz, qw)
  - gripper position
all concatenated into a single `observation.state` / `action` vector.

This script reads such a dataset and produces two new datasets that look as if
they had been recorded with `move_mode="joint"` and `move_mode="pose"`.

Fast path: the script copies the source dataset directory tree as-is (videos,
episode metadata, tasks, ...) and only rewrites the two affected parquet
columns plus `meta/info.json` and `meta/stats.json`. Videos are NEVER
re-encoded, so image frames are byte-identical to the source.

Example:
    python examples/extract_joint_and_pose.py \\
        --src-repo-id task/multi_blocks \\
        --dst-joint-repo-id abs_joints/multi_blocks_joint \\
        --dst-pose-repo-id abs_pose/multi_blocks_pose
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

logger = logging.getLogger(__name__)


# Names of all "non-joint, non-gripper" pose components.
POSE_TOKENS = ("tx", "ty", "tz", "qx", "qy", "qz", "qw")


def _is_joint_name(name: str) -> bool:
    # Unified naming: joint{i} (single arm) or joint{i}_{left/right} (dual arm).
    return name.startswith("joint")


def _is_gripper_name(name: str) -> bool:
    return name.startswith("gripper")


def _is_pose_name(name: str) -> bool:
    # Single-arm: "tx" .. "qw"; dual-arm: "tx_left" .. "qw_right"
    base = name.split("_")[0]
    return base in POSE_TOKENS


def _split_names(names: list[str]) -> tuple[list[int], list[int]]:
    """Return (joint_indices, pose_indices). Gripper indices go into BOTH lists.

    Order is preserved according to the source `names` list.
    """
    joint_idx: list[int] = []
    pose_idx: list[int] = []
    for i, n in enumerate(names):
        if _is_joint_name(n):
            joint_idx.append(i)
        elif _is_pose_name(n):
            pose_idx.append(i)
        elif _is_gripper_name(n):
            joint_idx.append(i)
            pose_idx.append(i)
        else:
            raise ValueError(f"Unknown feature name in observation.state/action: {n!r}")
    return joint_idx, pose_idx


def _validate_both_mode_names(names: list[str], field_name: str) -> None:
    """Fail fast if the feature list is not a joint+pose (both-mode) layout.

    Requirements:
    - single arm: must contain at least one joint key and at least one pose key
    - dual arm: left and right must each contain at least one joint and one pose key
    """
    has_left = any(n.endswith("_left") for n in names)
    has_right = any(n.endswith("_right") for n in names)
    is_dual = has_left or has_right

    # Reuse existing categorization rules.
    joints = [n for n in names if _is_joint_name(n)]
    poses = [n for n in names if _is_pose_name(n)]

    if not joints or not poses:
        raise ValueError(
            f"{field_name} is not a valid both-mode layout: expected joint+pose keys, got {names}"
        )

    if not is_dual:
        return

    left_joint = any(_is_joint_name(n) and n.endswith("_left") for n in names)
    left_pose = any(_is_pose_name(n) and n.endswith("_left") for n in names)
    right_joint = any(_is_joint_name(n) and n.endswith("_right") for n in names)
    right_pose = any(_is_pose_name(n) and n.endswith("_right") for n in names)

    if not (left_joint and left_pose and right_joint and right_pose):
        raise ValueError(
            f"{field_name} is not a valid dual-arm both-mode layout: "
            "left/right must each contain joint+pose keys. "
            f"Got {names}"
        )


def _select(names: list[str], idx: list[int]) -> list[str]:
    return [names[i] for i in idx]


def _default_root() -> Path:
    return Path(os.environ.get("HF_LEROBOT_HOME") or Path.home() / ".cache/huggingface/lerobot")


def _resolve_root(repo_id: str, root: str | Path | None) -> Path:
    if root is None:
        return _default_root() / repo_id
    return Path(root) / repo_id


def _slice_list_column(col: pa.ChunkedArray, idx: list[int]) -> pa.Array:
    """Slice a ``list<float>`` (or ``fixed_size_list<float, N>``) column row-wise by ``idx``."""
    arr2d = np.asarray(col.to_pylist(), dtype=np.float32)
    if arr2d.ndim != 2:
        raise ValueError(f"Expected 2-D list column, got shape {arr2d.shape}")
    new2d = np.ascontiguousarray(arr2d[:, idx])
    n, k = new2d.shape
    flat = pa.array(new2d.reshape(-1), type=pa.float32())

    if pa.types.is_fixed_size_list(col.type):
        return pa.FixedSizeListArray.from_arrays(flat, k)
    offsets = pa.array(np.arange(n + 1, dtype=np.int32) * k, type=pa.int32())
    return pa.ListArray.from_arrays(offsets, flat)


def _rewrite_data_parquet(path: Path, state_idx: list[int], action_idx: list[int]) -> None:
    table = pq.read_table(path)
    new_state = _slice_list_column(table["observation.state"], state_idx)
    new_action = _slice_list_column(table["action"], action_idx)
    table = table.set_column(
        table.schema.get_field_index("observation.state"), "observation.state", new_state
    )
    table = table.set_column(
        table.schema.get_field_index("action"), "action", new_action
    )
    pq.write_table(table, path)


def _slice_stats(stats: dict, idx: list[int]) -> dict:
    """Slice per-dim arrays in a stats dict for one feature.

    Per-dim arrays (length == original feature dim) are sliced; scalar-like
    entries such as ``count`` (length 1) are preserved as-is.
    """
    needed = max(idx) + 1
    out: dict = {}
    for key, val in stats.items():
        if (
            isinstance(val, list)
            and len(val) >= needed
            and len(val) > 1
            and all(isinstance(v, (int, float)) for v in val)
        ):
            out[key] = [val[i] for i in idx]
        else:
            out[key] = val
    return out


def _update_meta(
    dst_root: Path,
    state_names: list[str],
    action_names: list[str],
    state_idx: list[int],
    action_idx: list[int],
) -> None:
    info_path = dst_root / "meta/info.json"
    info = json.loads(info_path.read_text())
    feats = info["features"]
    feats["observation.state"] = {
        **feats["observation.state"],
        "shape": [len(state_names)],
        "names": list(state_names),
    }
    feats["action"] = {
        **feats["action"],
        "shape": [len(action_names)],
        "names": list(action_names),
    }
    info_path.write_text(json.dumps(info, indent=4))

    stats_path = dst_root / "meta/stats.json"
    if stats_path.exists():
        stats = json.loads(stats_path.read_text())
        if "observation.state" in stats:
            stats["observation.state"] = _slice_stats(stats["observation.state"], state_idx)
        if "action" in stats:
            stats["action"] = _slice_stats(stats["action"], action_idx)
        stats_path.write_text(json.dumps(stats, indent=4))


def _copytree(src: Path, dst: Path, symlink_videos: bool) -> None:
    """Copy the dataset tree. Optionally symlink large mp4 files instead of copying."""
    if dst.exists():
        raise FileExistsError(
            f"Destination already exists: {dst}. Remove it first or pick a different repo_id."
        )

    if not symlink_videos:
        shutil.copytree(src, dst)
        return

    for dirpath, _dirnames, filenames in os.walk(src):
        rel = Path(dirpath).relative_to(src)
        target_dir = dst / rel
        target_dir.mkdir(parents=True, exist_ok=True)
        for fn in filenames:
            s = Path(dirpath) / fn
            d = target_dir / fn
            if fn.endswith(".mp4"):
                os.symlink(s.resolve(), d)
            else:
                shutil.copy2(s, d)


def _produce_one(
    src_root: Path,
    dst_root: Path,
    state_names: list[str],
    action_names: list[str],
    state_idx: list[int],
    action_idx: list[int],
    symlink_videos: bool,
) -> None:
    logger.info(
        "Copying %s -> %s%s",
        src_root, dst_root,
        " (videos symlinked)" if symlink_videos else "",
    )
    _copytree(src_root, dst_root, symlink_videos=symlink_videos)

    data_files = sorted((dst_root / "data").rglob("*.parquet"))
    logger.info("Rewriting %d data parquet file(s) (state/action columns only)...", len(data_files))
    for i, p in enumerate(data_files, 1):
        _rewrite_data_parquet(p, state_idx=state_idx, action_idx=action_idx)
        logger.info("  [%d/%d] %s", i, len(data_files), p.relative_to(dst_root))

    new_state_names = _select(state_names, state_idx)
    new_action_names = _select(action_names, action_idx)
    _update_meta(dst_root, new_state_names, new_action_names, state_idx, action_idx)
    logger.info(
        "Done: %s (state_dim=%d, action_dim=%d)",
        dst_root, len(new_state_names), len(new_action_names),
    )


def split_dataset(
    src_repo_id: str,
    dst_joint_repo_id: str,
    dst_pose_repo_id: str,
    src_root: str | Path | None = None,
    dst_root: str | Path | None = None,
    symlink_videos: bool = False,
) -> tuple[Path, Path]:
    """Split a both-mode dataset into joint and pose datasets via copy + column rewrite.

    Returns ``(joint_dst_root, pose_dst_root)`` on disk.
    """
    src_path = _resolve_root(src_repo_id, src_root)
    if not src_path.exists():
        raise FileNotFoundError(f"Source dataset not found at {src_path}")

    info = json.loads((src_path / "meta/info.json").read_text())
    state_names: list[str] = list(info["features"]["observation.state"]["names"])
    action_names: list[str] = list(info["features"]["action"]["names"])

    _validate_both_mode_names(state_names, "observation.state")
    _validate_both_mode_names(action_names, "action")

    state_joint_idx, state_pose_idx = _split_names(state_names)
    action_joint_idx, action_pose_idx = _split_names(action_names)

    logger.info(
        "Source: %s | state_dim=%d action_dim=%d -> joint(state=%d,action=%d) pose(state=%d,action=%d)",
        src_path, len(state_names), len(action_names),
        len(state_joint_idx), len(action_joint_idx),
        len(state_pose_idx), len(action_pose_idx),
    )

    joint_dst = _resolve_root(dst_joint_repo_id, dst_root)
    pose_dst = _resolve_root(dst_pose_repo_id, dst_root)

    _produce_one(
        src_path, joint_dst,
        state_names, action_names,
        state_joint_idx, action_joint_idx,
        symlink_videos=symlink_videos,
    )
    _produce_one(
        src_path, pose_dst,
        state_names, action_names,
        state_pose_idx, action_pose_idx,
        symlink_videos=symlink_videos,
    )

    return joint_dst, pose_dst


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--src-repo-id", required=True, help="Source dataset repo_id (recorded with move_mode='both').")
    parser.add_argument("--dst-joint-repo-id", required=True, help="Destination repo_id for the joint dataset.")
    parser.add_argument("--dst-pose-repo-id", required=True, help="Destination repo_id for the pose dataset.")
    parser.add_argument("--src-root", default=None, help="Local root containing the source dataset (defaults to $HF_LEROBOT_HOME).")
    parser.add_argument("--dst-root", default=None, help="Local root for output datasets (defaults to $HF_LEROBOT_HOME).")
    parser.add_argument(
        "--symlink-videos",
        action="store_true",
        help="Symlink mp4 files instead of copying them (saves disk; outputs reference source videos).",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    split_dataset(
        src_repo_id=args.src_repo_id,
        dst_joint_repo_id=args.dst_joint_repo_id,
        dst_pose_repo_id=args.dst_pose_repo_id,
        src_root=args.src_root,
        dst_root=args.dst_root,
        symlink_videos=args.symlink_videos,
    )


if __name__ == "__main__":
    main()
