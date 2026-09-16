#!/usr/bin/env python3
"""
在仿真环境上运行训练好的 LeRobot 策略推理。

用法:
  python infer.py --policy-dir ./outputs/carm_a3_pick_place/act
  python infer.py --policy-dir ./outputs/carm_a3_pick_place/act --randomize --num-episodes 3
  python infer.py --policy-dir ./outputs/carm_a3_pick_place/act --save-video --video-path ./infer_output.mp4
  python infer.py --policy-dir ./outputs/carm_a3_pick_place/act --display --randomize --num-episodes 3
"""

import argparse
import os
import sys
import time
from pathlib import Path

# 让脚本无论从哪个目录运行都能 import carm_mujoco（位于 examples/carm-mujoco/ 下）
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import cv2
import mujoco
import numpy as np
import torch

from carm_mujoco import CArmSingleCol
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.policies.factory import make_pre_post_processors
from lerobot.utils.control_utils import predict_action

SCRIPT_DIR = Path(__file__).resolve().parent
XML_PATH = SCRIPT_DIR.parents[2] / "models" / "carm_a3_mjcf" / "carm_a3_tutorial_01.xml"

HOME_JOINTS = np.array([0.025119, 1.50232, -1.66991, -0.017738, 1.36816, 0.084498], dtype=np.float32)
GRIPPER_OPEN = 0.07

IMAGE_HEIGHT = 240
IMAGE_WIDTH = 320

CAMERA_TOP = "fixed_cam"
CAMERA_WRIST = "wrist_cam"
CAMERA_NAMES = [CAMERA_TOP, CAMERA_WRIST]

CUBE_HOME_XY = np.array([0.3, 0.1])
CUBE_HALF = 0.025
CUBE_REST_Z = 0.8 + CUBE_HALF
CUBE_RANDOM_RANGE = 0.05


def reset_env(carm, rng=None, randomize=False):
    """重置环境到 home，可选随机化方块位置。"""
    mujoco.mj_resetData(carm.model, carm.data)
    carm.gripper_err_int = 0.0   # 清零夹爪 PI 积分，避免上一 episode 夹持时的积分残留
    carm._gripper_pending = None

    if randomize and rng is not None:
        cube_xy = CUBE_HOME_XY + rng.uniform(-CUBE_RANDOM_RANGE, CUBE_RANDOM_RANGE, size=2)
    else:
        cube_xy = CUBE_HOME_XY.copy()

    jid = mujoco.mj_name2id(carm.model, mujoco.mjtObj.mjOBJ_JOINT, "pick_object_joint")
    adr = carm.model.jnt_qposadr[jid]
    carm.data.qpos[adr:adr + 3] = [cube_xy[0], cube_xy[1], CUBE_REST_Z]
    carm.data.qpos[adr + 3:adr + 7] = [1.0, 0.0, 0.0, 0.0]

    carm.data.qpos[:6] = HOME_JOINTS
    # joint7/joint8 控制单指位移，实际指尖间距 = 2 * q7
    carm.data.qpos[6] = GRIPPER_OPEN / 2.0
    carm.data.qpos[7] = GRIPPER_OPEN / 2.0
    mujoco.mj_forward(carm.model, carm.data)
    carm.set_control_mode(1)
    return cube_xy



def get_observation(carm, renderer):
    """渲染两个相机图像并读取关节状态，构造策略输入。"""
    images = {}
    for camera_name in CAMERA_NAMES:
        renderer.update_scene(carm.data, camera=camera_name)
        images[camera_name] = renderer.render()  # (H, W, 3) uint8 RGB

    joints = np.array(carm.get_joint_pos(), dtype=np.float32)
    gripper = np.float32(carm.get_gripper_pos())
    state = np.concatenate([joints, [gripper]])

    return {
        "observation.images.top": images[CAMERA_TOP],
        "observation.images.wrist": images[CAMERA_WRIST],
        "observation.state": state,
    }


def send_action(carm, action: np.ndarray, desire_time: float = 0.02):
    """发送 7-D action [6 joints + gripper] 到机器人。

    夹爪直接使用模型输出的指尖间距（模型已学到闭合时输出约 0），
    不做任何阈值/偏移映射。
    """
    gripper_gap = float(action[6])
    target = np.asarray(action[:6], dtype=float)

    # 先下一帧力矩，再把保持目标立成 action 目标：
    # step(25) 期间 _update_traj_control 的保持分支会每步重算反馈力矩，
    # 避免首帧力矩被冻结 0.05s 导致过冲发散
    carm.track_joint(target.tolist(), gripper_pos=gripper_gap)
    carm._hold_target = target.copy()
    carm.step(25)    # 25 × 0.002 = 0.05 s，与采集的 20 FPS 对齐


def format_action(action: torch.Tensor) -> np.ndarray:
    """从可能分块的预测结果中提取第一步 action。"""
    action = action.float().cpu()
    if action.ndim == 3:
        # (batch, chunk_size, action_dim)
        action_step = action[0, 0]
    elif action.ndim == 2:
        # (batch, action_dim)
        action_step = action[0]
    elif action.ndim == 1:
        action_step = action
    else:
        raise ValueError(f"Unexpected action shape: {action.shape}")
    return action_step.numpy().astype(np.float32)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy-dir", type=Path, required=True,
                        help="训练好的策略 checkpoint 目录")
    parser.add_argument("--xml", type=str, default=str(XML_PATH),
                        help="MJCF 场景文件路径")
    parser.add_argument("--num-episodes", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=300,
                        help="每个 episode 最大步数")
    parser.add_argument("--device", type=str, default=None,
                        help='"cuda", "mps", "cpu"，省略则自动检测')
    parser.add_argument("--fps", type=int, default=20)
    parser.add_argument("--task", type=str,
                        default="pick and place the red cube onto the green target")
    parser.add_argument("--randomize", action="store_true",
                        help="每个 episode 随机化方块位置")
    parser.add_argument("--no-render", action="store_true",
                        help="不打开 MuJoCo viewer")
    parser.add_argument("--save-video", action="store_true")
    parser.add_argument("--video-path", type=Path, default=Path("infer_output.mp4"))
    parser.add_argument("--display", action="store_true",
                        help="实时显示双相机图像窗口")
    args = parser.parse_args()

    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device(
            "cuda" if torch.cuda.is_available() else
            "mps" if torch.backends.mps.is_available() else
            "cpu"
        )

    print("=" * 60)
    print("Inference on collect.py environment")
    print("=" * 60)
    print(f"  policy dir  : {args.policy_dir}")
    print(f"  xml         : {args.xml}")
    print(f"  device      : {device}")
    print(f"  episodes    : {args.num_episodes}")
    print(f"  max steps   : {args.max_steps}")
    print(f"  fps         : {args.fps}")
    print(f"  task        : {args.task}")
    print(f"  save video  : {args.save_video}")
    print("=" * 60)

    # 加载策略和预处理/后处理
    print("[INFO] Loading policy...")
    policy = ACTPolicy.from_pretrained(args.policy_dir)
    preprocessor, postprocessor = make_pre_post_processors(
        policy.config, pretrained_path=args.policy_dir
    )
    policy.eval()
    policy.to(device)

    # 创建环境
    carm = CArmSingleCol(args.xml, render=False)
    if not args.no_render:
        carm.viewer = mujoco.viewer.launch_passive(
            carm.model, carm.data,
            show_left_ui=False,
            show_right_ui=False,
        )

    # 渲染器（主线程使用）
    renderer = mujoco.Renderer(carm.model, height=IMAGE_HEIGHT, width=IMAGE_WIDTH)

    # 初始化 OpenCV 显示窗口
    # 注意：不要和 MuJoCo viewer 同时用 cv2.startWindowThread()，否则退出时容易段错误
    if args.display:
        cv2.namedWindow("Inference Cameras", cv2.WINDOW_NORMAL)

    video_writer = None
    if args.save_video:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        video_writer = cv2.VideoWriter(
            str(args.video_path), fourcc, args.fps,
            (IMAGE_WIDTH * 2, IMAGE_HEIGHT)
        )

    rng = np.random.default_rng(42)
    step_time = 1.0 / args.fps

    try:
        for ep in range(args.num_episodes):
            print(f"\n[INFO] Episode {ep + 1}/{args.num_episodes}")
            cube_xy = reset_env(carm, rng=rng, randomize=args.randomize)
            print(f"  cube_xy: {cube_xy.round(3)}")

            policy.reset()
            preprocessor.reset()
            postprocessor.reset()

            obs = get_observation(carm, renderer)

            for step in range(args.max_steps):
                loop_start = time.perf_counter()

                with torch.inference_mode():
                    action_tensor = predict_action(
                        observation=obs,
                        policy=policy,
                        device=device,
                        preprocessor=preprocessor,
                        postprocessor=postprocessor,
                        use_amp=False,
                        task=args.task,
                        robot_type="A3_DM_C",
                    )

                action = format_action(action_tensor)
                send_action(carm, action)
                obs = get_observation(carm, renderer)

                top_bgr = cv2.cvtColor(obs["observation.images.top"], cv2.COLOR_RGB2BGR)
                wrist_bgr = cv2.cvtColor(obs["observation.images.wrist"], cv2.COLOR_RGB2BGR)
                stacked = np.hstack([top_bgr, wrist_bgr])

                if args.display:
                    cv2.imshow("Inference Cameras", stacked)
                    cv2.waitKey(1)

                if args.save_video:
                    video_writer.write(stacked)

                if step % 20 == 0:
                    print(f"  step {step:>4} | action: {action.round(3)}")

                elapsed = time.perf_counter() - loop_start
                sleep_dt = step_time - elapsed
                if sleep_dt > 0:
                    time.sleep(sleep_dt)

            print(f"[INFO] Episode {ep + 1} done")

    finally:
        if video_writer is not None:
            video_writer.release()
            print(f"[INFO] Video saved to: {args.video_path}")
        # 先关闭 MuJoCo/GLFW viewer，再销毁 OpenCV 窗口，避免在退出时冲突
        renderer.close()   # 立即释放 GL 上下文，避免解释器退出阶段再析构导致段错误
        carm.close()
        if args.display:
            cv2.destroyAllWindows()
        print("[INFO] Inference complete")

    # 绕过解释器退出阶段的对象析构：GLFW/torch/FFmpeg 等 C 库在 teardown 时
    # 可能互相踩踏导致段错误。所有资源已在 finally 中清理完毕。
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
