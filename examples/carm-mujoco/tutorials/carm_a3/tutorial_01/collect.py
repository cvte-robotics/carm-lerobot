#!/usr/bin/env python3
"""
双相机版抓取方块脚本，支持 LeRobot 格式数据采集。

采集流程：
  1. 张开夹爪
  2. 读取方块世界坐标，生成竖直向下 pose
  3. pre_grasp -> grasp -> 闭合夹爪 -> lift -> pre_place -> place -> 张开 -> retract

用法:
  python collect.py                                       # 带 viewer，不保存数据
  python collect.py --save-dataset                        # 保存到 $HF_LEROBOT_HOME/carm_a3_mujoco/carm_a3_pick_place
  python collect.py --save-dataset --root ./datasets      # 保存到 ./datasets/carm_a3_mujoco/carm_a3_pick_place
  python collect.py --save-dataset --repo-id my_mujoco/my_test      # 保存到 $HF_LEROBOT_HOME/my_mujoco/my_test
  python collect.py --save-dataset --randomize --count 50 --display

保存路径规则: 最终路径 = root / repo-id
  --save-dataset   开启数据保存（不加则只演示，不保存）
  --root           数据集根目录，默认 $HF_LEROBOT_HOME（~/.cache/huggingface/lerobot）
  --repo-id        数据集名称，默认 carm_a3_mujoco/carm_a3_pick_place
"""

import argparse
import contextlib
import os
import queue
import shutil
import sys
import threading
import time
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import cv2
import mujoco
import numpy as np

from carm_mujoco import CArmSingleCol

try:
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.datasets.video_utils import VideoEncodingManager
    from lerobot.utils.constants import HF_LEROBOT_HOME
    LEROBOT_AVAILABLE = True
except ImportError:
    LeRobotDataset = None
    VideoEncodingManager = None
    HF_LEROBOT_HOME = None
    LEROBOT_AVAILABLE = False

# ── 配置 ─────────────────────────────────────────────────────────
SCRIPT_DIR = Path(__file__).resolve().parent
XML_PATH = SCRIPT_DIR.parents[2] / "models" / "carm_a3_mjcf" / "carm_a3_tutorial_01.xml"

HOME_JOINTS = [0.025119, 1.50232, -1.66991, -0.017738, 1.36816, 0.084498]
QUAT_DOWN = [1.0, 0.0, 0.0, 0.0]

GRIPPER_OPEN = 0.074
GRIPPER_CLOSED = 0.001

GRIPPER_CLOSE_STEPS = 200
GRIPPER_OPEN_STEPS = 200

CUBE_HOME_XY = np.array([0.3, 0.1])
CUBE_HALF = 0.025
CUBE_REST_Z = 0.8 + CUBE_HALF
CUBE_RANDOM_RANGE = 0.05

PLACE_XY = [0.3, -0.15]

PRE_GRASP_OFFSET = 0.255
GRASP_OFFSET = 0.14
LIFT_OFFSET = 0.235

# ── LeRobot 数据集配置 ───────────────────────────────────────────
DATASET_FPS = 20
IMAGE_HEIGHT = 240
IMAGE_WIDTH = 320

CAMERA_TOP = "fixed_cam"
CAMERA_WRIST = "wrist_cam"
CAMERA_NAMES = [CAMERA_TOP, CAMERA_WRIST]

TASK_NAME = "pick and place the red cube onto the green target"


def make_image_feature(camera_name: str):
    """构造单个相机的 LeRobot feature 配置。"""
    return {
        "dtype": "video",
        "shape": (IMAGE_HEIGHT, IMAGE_WIDTH, 3),
        "names": ["height", "width", "channels"],
        "info": {
            "video.height": IMAGE_HEIGHT,
            "video.width": IMAGE_WIDTH,
            "video.codec": "av1",
            "video.pix_fmt": "yuv420p",
            "video.is_depth_map": False,
            "video.fps": DATASET_FPS,
            "video.channels": 3,
            "has_audio": False,
        },
    }


FEATURES = {
    "observation.images.top": make_image_feature(CAMERA_TOP),
    "observation.images.wrist": make_image_feature(CAMERA_WRIST),
    "observation.state": {
        "dtype": "float32",
        "shape": (7,),
        "names": ["joint0", "joint1", "joint2", "joint3", "joint4", "joint5", "gripper"],
    },
    "action": {
        "dtype": "float32",
        "shape": (7,),
        "names": ["joint0", "joint1", "joint2", "joint3", "joint4", "joint5", "gripper"],
    },
}


# ── LeRobot 异步写入线程 ─────────────────────────────────────────
class LeRobotWriter(threading.Thread):
    """
    在独立线程中消费帧队列，写入 LeRobotDataset。
    主线程只负责生成帧，渲染和显示都在主线程完成。
    """

    def __init__(self, dataset, fps: int = DATASET_FPS):
        super().__init__(daemon=True)
        self.dataset = dataset
        self.fps = fps
        self.queue = queue.Queue()
        self._stop_event = threading.Event()
        self._pause_event = threading.Event()
        self.frame_count = 0

    def put(self, images: dict, state: np.ndarray, action: np.ndarray):
        """主线程调用，把一帧数据放入队列。"""
        if not self._stop_event.is_set():
            frame = {
                "observation.images.top": images[CAMERA_TOP],
                "observation.images.wrist": images[CAMERA_WRIST],
                "observation.state": state,
                "action": action,
                "task": TASK_NAME,
            }
            self.queue.put(frame)

    def run(self):
        while not self._stop_event.is_set() or not self.queue.empty():
            if self._pause_event.is_set():
                time.sleep(0.005)
                continue
            try:
                frame = self.queue.get(timeout=0.1)
            except queue.Empty:
                continue
            self.dataset.add_frame(frame)
            self.frame_count += 1
            self.queue.task_done()

    def pause(self):
        """暂停写入，等待队列清空。调用 save_episode 前应使用。"""
        # 必须先 join 排空队列，再置 pause 标志；顺序反过来会死锁：
        # 线程见到 pause 标志就停止消费，join 永远等不到 task_done
        self.queue.join()
        self._pause_event.set()

    def resume(self):
        """恢复写入。"""
        self._pause_event.clear()

    def stop(self):
        self._stop_event.set()


# ── 主线程采样器 ─────────────────────────────────────────────────
class StepSampler:
    """
    包装 carm.step()，在仿真推进时按固定仿真时间间隔采样帧。
    渲染、显示、生成帧数据都在主线程完成。
    """

    def __init__(self, carm, writer: LeRobotWriter = None, renderer: mujoco.Renderer = None,
                 fps: int = DATASET_FPS, display: bool = False):
        self.carm = carm
        self.writer = writer
        self.renderer = renderer
        self.dt = 1.0 / fps
        self.display = display
        self.next_sim_time = carm.data.time
        self.frame_count = 0
        self.original_step = carm.step

    def step(self, nstep: int = 1):
        result = self.original_step(nstep)
        while self.carm.data.time >= self.next_sim_time:
            images = self._render()
            joints = np.array(self.carm.get_joint_pos(), dtype=np.float32)
            gripper = np.float32(self.carm.get_gripper_pos())
            state = np.concatenate([joints, [gripper]])
            # action = 当前下发的控制目标：规划关节角 + 命令夹爪开合
            plan_joints = np.array(self.carm.get_plan_joint_pos(), dtype=np.float32)
            gripper_cmd = np.float32(self.carm.gripper_pos_pre)
            action = np.concatenate([plan_joints, [gripper_cmd]])

            if self.writer is not None:
                self.writer.put(images, state, action)
            self.frame_count += 1
            self.next_sim_time += self.dt

            if self.display:
                top_bgr = cv2.cvtColor(images[CAMERA_TOP], cv2.COLOR_RGB2BGR)
                wrist_bgr = cv2.cvtColor(images[CAMERA_WRIST], cv2.COLOR_RGB2BGR)
                stacked = np.hstack([top_bgr, wrist_bgr])
                cv2.putText(stacked, f"REC {self.frame_count}", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2, cv2.LINE_AA)
                cv2.imshow("LeRobot Recorder", stacked)
                cv2.waitKey(1)
        return result

    def _render(self):
        """渲染两个相机的图像。"""
        images = {}
        for camera_name in CAMERA_NAMES:
            self.renderer.update_scene(self.carm.data, camera=camera_name)
            images[camera_name] = self.renderer.render()
        return images


# ── 工具函数 ─────────────────────────────────────────────────────
#def set_gripper_gap(carm, pos: float, nsteps: int):
#    """保持当前机械臂位置，把夹爪移动到目标间距。"""
#    pos = float(np.clip(pos, 0.0, 0.0746))
#    cur_joints = carm.get_joint_pos()
#    for _ in range(nsteps):
#        carm.track_joint(cur_joints, gripper_pos=pos)
#        carm.step()
#    print(f"  夹爪目标: {pos:.4f} m, 当前: {carm.get_gripper_pos():.4f} m")

def set_gripper_gap(carm, pos: float, nsteps: int):
    pos = float(np.clip(pos, 0.0, 0.0746))
    for _ in range(nsteps):
        carm.set_gripper(pos, tau=10)
        carm.step()


def reset_sim(carm, cube_xy=None):
    """重置仿真、重放置方块、设置 arm 到 home 并张开夹爪。"""
    mujoco.mj_resetData(carm.model, carm.data)
    carm.gripper_err_int = 0.0   # 清零夹爪 PI 积分，避免上一 episode 夹持时的积分残留
    carm._gripper_pending = None

    if cube_xy is not None:
        jid = mujoco.mj_name2id(carm.model, mujoco.mjtObj.mjOBJ_JOINT, "pick_object_joint")
        adr = carm.model.jnt_qposadr[jid]
        carm.data.qpos[adr:adr + 3] = [cube_xy[0], cube_xy[1], CUBE_REST_Z]
        carm.data.qpos[adr + 3:adr + 7] = [1.0, 0.0, 0.0, 0.0]

    carm.data.qpos[:6] = HOME_JOINTS
    carm.data.qpos[6] = GRIPPER_OPEN/2  
    carm.data.qpos[7] = GRIPPER_OPEN/2
    mujoco.mj_forward(carm.model, carm.data)

    carm.set_control_mode(1)

    # 立住保持目标：之后每步 _update_traj_control 会自动保持机械臂在 HOME，
    # 避免无轨迹期间（如 set_gripper 循环）机械臂零力矩下垂；
    # 同时覆盖上一 episode 残留的 _hold_target
    carm.track_joint(HOME_JOINTS)
    carm._hold_target = np.array(HOME_JOINTS)


def print_state(carm, label=""):
    print(f"{label} pose={np.round(carm.get_cart_pose(), 4).tolist()}, "
          f"gripper={carm.get_gripper_pos():.4f}")


@contextlib.contextmanager
def record_episode(carm, writer: LeRobotWriter = None, fps: int = DATASET_FPS, display: bool = False):
    """
    上下文管理器：把 carm.step() 替换为采样版。
    调用方需要在退出后自行 dataset.save_episode()。
    """
    renderer = mujoco.Renderer(carm.model, height=IMAGE_HEIGHT, width=IMAGE_WIDTH)
    sampler = StepSampler(carm, writer=writer, renderer=renderer, fps=fps, display=display)

    carm.step = sampler.step

    try:
        yield sampler
    finally:
        carm.step = sampler.original_step
        renderer.close()   # 立即释放 GL 上下文，避免泄漏到解释器退出阶段（glfw 已 terminate）再析构导致段错误
        print(f"  本 episode 采集 {sampler.frame_count} 帧。")


# ── 抓取流程 ─────────────────────────────────────────────────────
def grasp_cube(carm, randomize=False, rng=None, writer=None, display=False):
    """完整抓取-放置流程。若提供 writer，则同步采样并异步写入 LeRobot。"""
    if randomize and rng is not None:
        cube_xy = CUBE_HOME_XY + rng.uniform(-CUBE_RANDOM_RANGE, CUBE_RANDOM_RANGE, size=2)
    else:
        cube_xy = CUBE_HOME_XY.copy()
    reset_sim(carm, cube_xy=cube_xy)
    print(f"cube_xy (world): {cube_xy.round(3)}")

    cm = record_episode(carm, writer=writer, fps=DATASET_FPS, display=display) if (writer is not None or display) else contextlib.nullcontext()
    with cm:
        print("Step 1: 张开夹爪")
        set_gripper_gap(carm, GRIPPER_OPEN, GRIPPER_OPEN_STEPS)
        print_state(carm)

        print("Step 2: 读取方块位置")
        cube_id = carm.model.body("pick_object").id
        cube_pos = carm.data.xpos[cube_id].copy()
        # move_pose 的解析 IK 在基座坐标系下求解（root 在世界系 z=0.8 处），
        # xpos 是世界坐标，需转换为相对基座的坐标
        base_pos = carm.model.body("root").pos
        x, y, z = cube_pos - base_pos
        print(f"  方块位置(world) = {cube_pos},  相对基座 = [{x:.4f}, {y:.4f}, {z:.4f}]")

        pre_grasp = [x, y, z + PRE_GRASP_OFFSET] + QUAT_DOWN
        grasp = [x, y, z + GRASP_OFFSET] + QUAT_DOWN
        lift = [x, y, z + LIFT_OFFSET] + QUAT_DOWN
        pre_place = PLACE_XY + [z + PRE_GRASP_OFFSET] + QUAT_DOWN
        place = PLACE_XY + [z + GRASP_OFFSET] + QUAT_DOWN
        retract = PLACE_XY + [z + PRE_GRASP_OFFSET] + QUAT_DOWN

        print(f"  pre_grasp = {pre_grasp}")
        print(f"  grasp     = {grasp}")
        print(f"  lift      = {lift}")
        print(f"  pre_place = {pre_place}")
        print(f"  place     = {place}")

        print("Step 3: 移动到 pre_grasp")
        ret = carm.move_pose(pre_grasp, desire_time=2.0, is_sync=True)
        print_state(carm)
        if ret == 0:
            print("  [警告] move_pose 失败（IK 无解或模式错误），目标 =", np.round(pre_grasp, 4))

        print("Step 4: 下降到 grasp")
        carm.move_pose(grasp, desire_time=2.0, is_sync=True)
        print_state(carm)

        print("Step 5: 闭合夹爪")
        set_gripper_gap(carm, GRIPPER_CLOSED, GRIPPER_CLOSE_STEPS)
        print_state(carm)

        print("Step 6: 提起")
        carm.move_pose(lift, desire_time=2.0, is_sync=True)
        print_state(carm)
        print(f"  方块位置: {carm.data.xpos[cube_id]}")

        print("Step 7: 移动到 pre_place")
        carm.move_pose(pre_place, desire_time=2.0, is_sync=True)
        print_state(carm)

        print("Step 8: 下降到 place")
        carm.move_pose(place, desire_time=2.0, is_sync=True)
        print_state(carm)

        print("Step 9: 张开夹爪")
        set_gripper_gap(carm, GRIPPER_OPEN, GRIPPER_OPEN_STEPS)
        print_state(carm)

        print("Step 10: retract")
        carm.move_pose(retract, desire_time=2.0, is_sync=True)
        print_state(carm)

    print(f"\n最终方块位置: {carm.data.xpos[cube_id]}")
    print("抓取流程完成")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--xml", type=str, default=str(XML_PATH), help="MJCF 场景文件路径")
    p.add_argument("--no-render", action="store_true", help="不打开 MuJoCo viewer")
    p.add_argument("--randomize", action="store_true", help="每次运行时随机化方块位置")
    p.add_argument("--count", type=int, default=1, help="连续抓取次数")
    p.add_argument("--seed", type=int, default=42, help="随机种子")
    p.add_argument("--save-dataset", action="store_true", help="保存 LeRobot 数据集")
    p.add_argument("--root", type=str, default=None,
                   help="数据集保存根目录，默认为 $HF_LEROBOT_HOME/repo_id（与 lerobot_record.py 一致）")
    p.add_argument("--repo-id", type=str, default="carm_a3_mujoco/carm_a3_pick_place",
                   help="数据集标识：最终保存路径 = root/repo-id。"
                        "LeRobot 约定格式为 {用户名}/{数据集名}")
    p.add_argument("--fps", type=int, default=DATASET_FPS, help="采集帧率")
    p.add_argument("--display", action="store_true", help="显示双相机实时预览窗口")
    args = p.parse_args()

    rng = np.random.default_rng(args.seed)
    carm = CArmSingleCol(args.xml, render=False)
    if not args.no_render:
        carm.viewer = mujoco.viewer.launch_passive(
            carm.model, carm.data,
            show_left_ui=False,
            show_right_ui=False,
        )

    dataset = None
    if args.save_dataset:
        if not LEROBOT_AVAILABLE:
            raise ImportError("未安装 lerobot，无法保存数据集。请安装 lerobot。")
        dataset_dir = Path(args.root) / args.repo_id if args.root else HF_LEROBOT_HOME / args.repo_id
        if dataset_dir.exists():
            shutil.rmtree(dataset_dir)
        dataset = LeRobotDataset.create(
            repo_id=args.repo_id,
            fps=args.fps,
            features=FEATURES,
            robot_type="Carm_A3",
            use_videos=True,
            root=args.root,
        )
        print(f"数据集将保存到: {dataset_dir}")

    writer = None
    if dataset is not None:
        writer = LeRobotWriter(dataset, fps=args.fps)
        writer.start()

    # 注意：不要和 MuJoCo viewer 同时用 cv2.startWindowThread()，否则退出时容易段错误
    if args.display:
        cv2.namedWindow("LeRobot Recorder", cv2.WINDOW_NORMAL)

    try:
        with VideoEncodingManager(dataset) if dataset is not None else contextlib.nullcontext():
            for i in range(args.count):
                print(f"\n{'#' * 55}\nRun {i + 1} / {args.count}\n{'#' * 55}")
                grasp_cube(carm, randomize=args.randomize, rng=rng, writer=writer, display=args.display)
                if dataset is not None:
                    writer.pause()
                    dataset.save_episode()
                    writer.resume()
                    print(f"  episode {i + 1} 已保存。")
    finally:
        if writer is not None:
            writer.stop()
            writer.join(timeout=10.0)
        # 先关闭 MuJoCo/GLFW viewer，再销毁 OpenCV 窗口，避免两套 GUI 在退出时冲突
        carm.close()
        if args.display:
            cv2.destroyAllWindows()

    # 绕过解释器退出阶段的对象析构：GLFW/SVT-AV1 编码器线程在 teardown 时
    # 会互相踩踏导致段错误。所有资源（数据、viewer、窗口）已在 finally 中清理完毕。
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
