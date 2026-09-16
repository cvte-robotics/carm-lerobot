# CARM MuJoCo 仿真与 LeRobot 数据采集、训练与推理

## 简介
本仓库包含两部分内容：

1. **CARM 仿真交互式测试程序**：提供 CARM A3 与 CARM D3 两代机械臂的 MuJoCo 仿真接口程序和演示程序：
   - **A3**：单臂，仿真接口程序为 `carm_single_col.py`；
   - **D3**：7 自由度双臂 + 夹爪，仿真接口程序为 `carm_dual_bot.py`。
2. **LeRobot 数据采集、训练与推理**：在 MuJoCo 仿真环境中采集数据，并基于 LeRobot 完成策略的训练与推理。


---

## 第一部分：CARM 仿真交互式测试程序

### 环境依赖
- Python >= 3.8.10
- mujoco >= 3.2.3
- numpy >= 1.24.4
- 自定义模块 `carm_mujoco`（提供 `CArmSingleCol`、`CArmDualBot` 类）

### 文件说明

#### 仿真接口程序（`carm_mujoco` 模块）
- `carm_mujoco/carm_single_col.py`：**A3 机械臂的 MuJoCo 仿真接口程序**，封装了 `CArmSingleCol` 类，提供关节运动、笛卡尔运动、正逆运动学求解、夹爪控制等接口，对应 A3 模型 `models/carm_a3_mjcf/carm_a3.xml`。
- `carm_mujoco/carm_dual_bot.py`：**D3 机械臂的 MuJoCo 仿真接口程序**，封装了 `CArmDualBot` 类（7 自由度双臂 + 夹爪），提供左右臂的关节/笛卡尔运动、正逆运动学求解等接口，对应 D3 模型 `models/carm_d3_mjcf/carm_d3.xml`。

#### 演示程序
- `test_carm_api.py`：A3 交互测试主程序（基于 `CArmSingleCol`），对应 C++ SDK 中的 `test_carm_api.cpp`。用户可以通过命令行输入不同指令，实时控制仿真环境中的机械臂完成关节运动、笛卡尔运动、正逆运动学求解、夹爪控制等操作。
- `test_dual_api.py`：D3 双臂交互测试主程序（基于 `CArmDualBot`），支持左右臂同时进行关节运动、笛卡尔运动、直线运动、多点轨迹运动、正逆运动学测试、夹爪控制和循环测试。
- `null_space_control.py`：**D3 零空间控制仿真演示程序**（基于 `CArmDualBot`），演示末端位姿保持的同时利用冗余自由度进行零空间运动。

#### 模型文件
- `models/carm_a3_mjcf/carm_a3.xml`：CARM A3 机械臂的 MuJoCo 场景描述文件。
- `models/carm_d3_mjcf/carm_d3.xml`：CARM D3 机械臂的 MuJoCo 场景描述文件。

#### 逆运动学注意事项

`carm_dual_bot.py` 中的 `inverse_kine_left` 和 `inverse_kine_right` 函数基于**阻尼最小二乘**数值迭代求解，返回的是**最小二乘意义下的一个逆解**。

### 快速开始
在终端中执行以下命令启动 A3 仿真：
```bash
python3 test_carm_api.py ./models/carm_a3_mjcf/carm_a3.xml
```

启动后，在交互提示符 `>>` 中先输入 `cm` 设置控制模式，再输入其他控制命令。例如：

```text
>> cm
请输入mode (0-4): 0 空闲 1 位置 2 MIT 3 拖动 4 力矩限制: 1
>> p
>> mh
```

可输入 `help` 查看全部控制命令，输入 `q` 退出程序。

启动 D3 双臂交互测试：
```bash
python3 test_dual_api.py ./models/carm_d3_mjcf/carm_d3.xml
```

如果不需要打开 MuJoCo viewer，可添加 `--no-render` 参数：
```bash
python3 test_dual_api.py ./models/carm_d3_mjcf/carm_d3.xml --no-render
```

启动后，在交互提示符 `>>` 中输入 `help` 查看全部命令。常用命令如下：

```text
>> cm       # 设置控制模式
>> mh       # 左右臂回零位
>> mj       # 左右臂测试关节移动
>> mp       # 左右臂测试笛卡尔移动
>> mlj      # 左右臂关节直线移动
>> mlp      # 左右臂笛卡尔直线移动
>> sgg      # 同时设置左右夹爪
>> ik       # 左右臂逆运动学测试
>> fk       # 左右臂正运动学测试
>> pvtj     # 左右臂关节多点运动
>> pvtp     # 左右臂笛卡尔多点运动
>> p        # 打印左右臂状态
>> q        # 退出程序
```

执行 `cm` 后，根据提示输入控制模式（`0` 空闲、`1` 位置、`2` MIT、`3` 拖动、`4` 力矩限制）。执行 `ct` 和 `sgg` 时，还需要根据提示输入循环次数，或输入夹爪目标开合距离和夹持力矩。

---

## 第二部分：LeRobot 数据采集、训练与推理

### LeRobot 环境安装

1. 安装 Miniforge
```bash
wget "https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-$(uname)-$(uname -m).sh"
bash Miniforge3-$(uname)-$(uname -m).sh
```

2. 创建环境
```bash
conda create -y -n lerobot python=3.12
conda activate lerobot
```

3. 安装 ffmpeg
```bash
conda install ffmpeg -c conda-forge
```

4. 安装 LeRobot
```bash
pip install -e .
```
注意：此命令需要在 **LeRobot 源码根目录**下执行（即包含 `pyproject.toml` 的目录）。

5. 安装 tensorboard
```bash
pip install tensorboard
```

### MuJoCo 数据采集

`examples/carm-mujoco/tutorials/carm_a3/tutorial_01/collect.py` 用于在 MuJoCo 仿真环境中自动执行抓取-放置流程，并可选保存为 LeRobot 数据集格式。

#### 基本用法

```bash
python examples/carm-mujoco/tutorials/carm_a3/tutorial_01/collect.py \
--save-dataset \
--randomize \
--count 50 \
--display \
--repo-id my_mujoco/my_test
```

注：`--display` 预览窗口依赖 OpenCV。如果运行时报 OpenCV 相关错误，通常是安装的 `opencv-python-headless`（无界面版本）导致的，需重新安装为完整版。
```bash
pip uninstall -y opencv-python-headless opencv-python
pip install "opencv-python>=4.9.0,<4.14.0"
```


#### 参数说明

| 参数 | 类型 / 默认值 | 含义 |
|---|---|---|
| `--xml` | str，默认内置场景路径 | MJCF 场景文件路径 |
| `--no-render` | 开关 | 不打开 MuJoCo viewer（无界面运行） |
| `--randomize` | 开关 | 每次运行时随机化方块位置，增加数据多样性 |
| `--count` | int，默认 1 | 连续抓取次数（即采集的 episode 数量） |
| `--seed` | int，默认 42 | 随机种子，控制 `--randomize` 的随机结果 |
| `--save-dataset` | 开关 | 将采集的数据保存为 LeRobot 数据集格式 |
| `--root` | str，默认 None | 数据集保存根目录，默认为 `$HF_LEROBOT_HOME/repo_id`（与 `lerobot_record.py` 一致） |
| `--repo-id` | str，默认 `carm_a3_mujoco/carm_a3_pick_place` | 数据集标识，最终保存路径 = `root/repo-id`，LeRobot 约定格式为 `{用户名}/{数据集名}` |
| `--fps` | int，默认 30 | 采集帧率 |
| `--display` | 开关 | 显示双相机实时预览窗口 |

### 模型训练

#### 基本用法

```bash
lerobot-train \
  --policy.type=act \
  --policy.push_to_hub=false \
  --policy.optimizer_lr=4e-5 \
  --policy.optimizer_lr_backbone=4e-5 \
  --dataset.repo_id=my_mujoco/my_test \
  --batch_size=32 \
  --steps=20000 \
  --output_dir=/home/user/result/my_mujoco/my_test
```

#### 参数说明

| 参数 | 含义 |
|---|---|
| `--policy.type=act` | 策略类型，这里使用 ACT（Action Chunking Transformer） |
| `--policy.push_to_hub=false` | 训练完成后是否上传模型到 HuggingFace Hub，`false` 表示仅保存在本地 |
| `--policy.optimizer_lr=4e-5` | 策略网络主干（除 backbone 外）的学习率 |
| `--policy.optimizer_lr_backbone=4e-5` | 视觉 backbone 部分的学习率 |
| `--dataset.repo_id=my_mujoco/my_test` | 训练使用的数据集标识，需与采集时的 `--repo-id` 一致 |
| `--batch_size=32` | 训练批大小 |
| `--steps=20000` | 总训练步数 |
| `--output_dir=...` | 训练输出目录，保存 checkpoint 和训练日志 |

### 模型推理

`examples/carm-mujoco/tutorials/carm_a3/tutorial_01/infer.py` 用于在构建的 MuJoCo 仿真环境上，加载训练好的 LeRobot ACT 策略并执行推理。

#### 基本用法

```bash
python examples/carm-mujoco/tutorials/carm_a3/tutorial_01/infer.py \
--policy-dir /home/user/result/my_mujoco/my_test/checkpoints/020000/pretrained_model \
--display \
--randomize \
--num-episodes 3
```

#### 参数说明

| 参数 | 类型 / 默认值 | 含义 |
|---|---|---|
| `--policy-dir` | Path，必填 | 训练好的策略 checkpoint 目录（`output_dir/checkpoints/xxxxxx/pretrained_model`） |
| `--xml` | str，默认内置场景路径 | MJCF 场景文件路径 |
| `--num-episodes` | int，默认 1 | 推理运行的 episode 数量 |
| `--max-steps` | int，默认 300 | 每个 episode 的最大步数，超过则强制结束 |
| `--device` | str，默认自动检测 | 推理设备，可选 `"cuda"`、`"mps"`、`"cpu"` |
| `--fps` | int，默认 20 | 推理控制频率 |
| `--task` | str | 任务描述文本，需与训练数据中的 task 一致 |
| `--randomize` | 开关 | 每个 episode 随机化方块位置 |
| `--no-render` | 开关 | 不打开 MuJoCo viewer |
| `--save-video` | 开关 | 保存推理过程录像 |
| `--video-path` | Path，默认 `infer_output.mp4` | 录像保存路径（配合 `--save-video` 使用） |
| `--display` | 开关 | 实时显示双相机图像窗口 |
