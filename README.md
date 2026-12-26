# lerobot revised MAXHUB

## Lerobot安装
```
1. 安装 Miniforge
wget "https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-$(uname)-$(uname -m).sh"
bash Miniforge3-$(uname)-$(uname -m).sh

2. 创建环境
conda create -y -n lerobot python=3.12
conda activate lerobot

3. 安装 ffmpeg
conda install ffmpeg -c conda-forge

4. 安装Lerobot
pip install -e .

5. 安装tensorboard
pip install tensorboard
```

## 机械臂a3 sdk安装
```
pip install carm
```

## 数据采集

可通过下面命令采集数据，其中：
* `--robot.type` #代表机械臂a3
* `--teleop.type` #代表手柄遥操作，通过网页端，连接好手柄即可。
* `--dataset.repo_id` #数据集名称
* `--dataset.num_episodes` #代表想采集的数据条数，
* `--dataset.single_task` #任务描述
* `--dataset.push_to_hub` #数据集上传到hf
* `--robot.enable_action` #使能机械臂a3，采集数据需要为false，只有推理的时候为true（默认为true）
* `--robot.cameras` #相机设置，相机名称(left或hand)务必和训练集保持一致
* `--display_data=true` # 可视化
* `--robot.move_mode` # 机械臂控制模式，“joint”,"pose",“both”。该决定了采集的数据保存为关节形式，或末端Pose形式，或同时两种形式。
* `--teleop.move_mode` # 需和robot.move_mode保持一致

注：

(1) 相机默认是 `auto_white_balance` 和 `auto_exposure` 为 `True`。可以手动设置，如 `"auto_white_balance": False, "white_balance_temperature": 5000, "auto_exposure": False, "exposure_value": 300, "gain": 1`

(2) 相机的 `"index_or_path"` 可以通过 `qv4l2` 查看对应 id 号

(3) 数据默认保存在：`~/.cache/huggingface/lerobot/`

(4) 若 `robot.move_mode` 和 `teleop.move_mode` 设置为 `both`，可以通过 `examples/extract_joint_and_pose.py` 把数据集分别提取为 joint 和 pose 

```
lerobot-record \
 --robot.type=a3_follower \
 --robot.addr='{"right":"10.42.0.101"}' \
 --robot.move_mode="joint" \
 --teleop.type=a3_leader \
 --teleop.addr='{"right":"10.42.0.101"}' \
 --teleop.move_mode="joint" \
 --dataset.repo_id=test/pick_and_place \
 --dataset.num_episodes=50 \
 --dataset.single_task="Pick up the block and place it." \
 --dataset.push_to_hub=false \
 --robot.enable_action=false \
 --robot.cameras='{right: {"type": "opencv", "index_or_path": "/dev/video0", "width": 640, "height": 480, "fps": 30, "auto_white_balance": False, "white_balance_temperature": 5000, "auto_exposure": False, "exposure_value": 300, "gain": 1}}' \
 --display_data=true
 ```

## 数据回放
可通过下面命令进行数据回放，其中：
* `--dataset.repo_id` #要回放的数据集
* `--dataset.episode` #回放数据集中的第几个 episode
* `--robot.move_mode` #机器人控制模式，要与数据集采集的类型保持一致

```
lerobot-replay \
  --robot.type=a3_follower \
  --robot.addr='{"right":"10.42.0.101"}' \
  --dataset.repo_id=test/pick_and_place \
  --dataset.episode=0 \
  --robot.move_mode="joint"
```


## 模型训练及其推理

### Imitation Learning

#### 1. ACT
 可通过下面命令进行模型训练，其中：
* `--policy.type` #模型类型
* `--policy.push_to_hub` #训练完成的模型上传到hub
* `--dataset.repo_id` #数据集路径
* `--batch_size` #一步所输入的数据量(若显存不足，可以尝试调小)
* `--steps` #训练步数
* `--output_dir` #模型保存的路径（tensorboard也保存在该路径了）

```
lerobot-train \
  --policy.type=act \
  --policy.push_to_hub=false \
  --policy.optimizer_lr=1e-5 \
  --policy.optimizer_lr_backbone=1e-5 \
  --dataset.repo_id=test/pick_and_place \
  --batch_size=8 \
  --steps=100000 \
  --output_dir=/home/user/result/act 
```

可通过下面命令进行模型推理，其中：
* `--dataset.repo_id` #推理数据的路径
* `--policy.pretrained` #已训练完成的模型的路径
* `--robot.move_mode` #要与数据集采集的类型保持一致
* `--dataset.episode_time_s` #每个 episode 的推理时长（秒），默认60
* `--dataset.num_episodes` #总共跑多少个 episode，默认50
* `--dataset.reset_time_s` #每个 episode 之间 reset 阶段的时长（秒），默认60

```
lerobot-record 
  --robot.type=a3_follower \
  --robot.addr='{"right":"10.42.1.102"}' \
  --dataset.repo_id=eval/pick_and_place \
  --dataset.push_to_hub=false \
  --dataset.single_task="Pick up the block and place it." \
  --policy.type=act \
  --policy.pretrained_path=/home/user/result/act/checkpoints/100000/pretrained_model \
  --robot.cameras='{right: {"type": "opencv", "index_or_path": "/dev/video0", "width": 640, "height": 480, "fps": 30, "auto_white_balance": False, "white_balance_temperature": 5000, "auto_exposure": False, "exposure_value": 300, "gain": 1}}' \
  --display_data=true \
  --robot.move_mode="joint"   
 ```

#### 2. Diffusion
可通过下面命令进行模型训练，其中：
* `--policy.type` #模型类型
* `--policy.push_to_hub` #训练完成的模型上传到hub
* `--dataset.repo_id` #数据集路径
* `--batch_size` #一步所输入的数据量(若显存不足，可以尝试调小)
* `--steps` #训练步数
* `--output_dir` #模型保存的路径（tensorboard也保存在该路径了）
* `--dataset.streaming` #是否以流式方式加载数据集（训练更快但占内存更多）
* `--dataset.image_transforms.enable` #是否启用图像数据增强
* `--policy.num_inference_steps` #推理时的去噪步数
* `--policy.drop_n_last_frames` #每个 episode 末尾丢弃多少帧
* `--policy.vision_backbone` #视觉编码器的骨干网络

 ```
lerobot-train \
  --dataset.repo_id=test/pick_and_place \
  --dataset.streaming=false \
  --dataset.image_transforms.enable=true \
  --policy.type=diffusion \
  --policy.device=cuda \
  --policy.push_to_hub=false \
  --steps=60000 \
  --batch_size=32 \
  --policy.optimizer_lr=16e-4 \
  --policy.num_inference_steps=10 \
  --policy.drop_n_last_frames=2 \
  --policy.use_separate_rgb_encoder_per_camera=true \
  --policy.vision_backbone=resnet34 \
  --output_dir=/home/user/result/diffusion 
```

可通过下面命令进行模型推理，其中：
* `--dataset.repo_id` #推理数据的路径
* `--policy.pretrained` #已训练完成的模型的路径
* `--robot.move_mode` #要与数据集采集的类型保持一致
* `--dataset.episode_time_s` #每个 episode 的推理时长（秒），默认60
* `--dataset.num_episodes` #总共跑多少个 episode，默认50
* `--dataset.reset_time_s` #每个 episode 之间 reset 阶段的时长（秒），默认60

```
 lerobot-record \
    --robot.type=a3_follower \
    --robot.addr='{"right":"10.42.0.101"}' \
    --dataset.repo_id=eval/eval_pickandplace \
    --dataset.single_task="Pick up the block and place it." \
    --dataset.push_to_hub=false \
    --policy.type=diffusion \
    --policy.pretrained_path=/home/user/result/diffusion/checkpoints/060000/pretrained_model \
    --robot.cameras='{right: {"type": "opencv", "index_or_path": "/dev/video0", "width": 640, "height": 480, "fps": 30, "auto_white_balance": False, "white_balance_temperature": 5000, "auto_exposure": False, "exposure_value": 300, "gain": 1}}' \
    --display_data=true \
    --robot.move_mode="joint" \
    --policy.num_inference_steps=5 
```

### VLAs Models
#### 1. SmolVLA

可通过下面命令进行模型训练，其中：
* `--policy.type` #模型类型
* `--policy.push_to_hub` #训练完成的模型上传到hub
* `--dataset.repo_id` #数据集路径
* `--batch_size` #一步所输入的数据量(若显存不足，可以尝试调小)
* `--steps` #训练步数
* `--output_dir` #模型保存的路径（tensorboard也保存在该路径了）
* `--policy.load_vlm_weights` #是否加载预训练的 VLM 权重
* `--policy.train_expert_only` #是否只训练专家网络部分
* `--policy.freeze_vision_encoder` #是否冻结视觉编码器参数

 ```
lerobot-train \
  --dataset.repo_id=test/pick_and_place \
  --policy.type=smolvla \
  --policy.push_to_hub=false \
  --policy.load_vlm_weights=true \
  --policy.train_expert_only=false \
  --policy.freeze_vision_encoder=false \
  --policy.device=cuda \
  --policy.optimizer_lr=1e-4 \
  --batch_size=16 \
  --steps=60000 \
  --output_dir=/home/user/result/smolvla
 ```

可通过下面命令进行模型推理，其中：
* `--dataset.repo_id` #推理数据的路径
* `--policy.pretrained` #已训练完成的模型的路径
* `--robot.move_mode` #要与数据集采集的类型保持一致
* `--dataset.episode_time_s` #每个 episode 的推理时长（秒），默认60
* `--dataset.num_episodes` #总共跑多少个 episode，默认50
* `--dataset.reset_time_s` #每个 episode 之间 reset 阶段的时长（秒），默认60

```
lerobot-record \
  --robot.type=a3_follower \
  --robot.addr='{"right":"10.42.0.101"}' \
  --dataset.repo_id=eval/eval_pickandplace \
  --dataset.single_task="Pick up the block and place it." \
  --dataset.push_to_hub=false \
  --policy.type=smolvla \
  --policy.pretrained_path=/home/user/result/smolvla/checkpoints/060000/pretrained_model \
  --robot.cameras='{right: {"type": "opencv", "index_or_path": "/dev/video0", "width": 640, "height": 480, "fps": 30, "auto_white_balance": False, "white_balance_temperature": 5000, "auto_exposure": False, "exposure_value": 300, "gain": 1}}' \
  --display_data=true \
  --robot.move_mode="joint" 
```  

#### 2. Pi0
可通过下面命令进行模型训练，其中：
* `--policy.type` #模型类型
* `--policy.push_to_hub` #训练完成的模型上传到hub
* `--dataset.repo_id` #数据集路径
* `--batch_size` #一步所输入的数据量(若显存不足，可以尝试调小)
* `--steps` #训练步数
* `--output_dir` #模型保存的路径（tensorboard也保存在该路径了）
* `--policy.freeze_vision_encoder` #是否冻结视觉编码器参数
* `--policy.train_expert_only` #是否只训练专家网络部分

```
lerobot-train \
  --dataset.repo_id=test/pick_and_place \
  --policy.type=pi0 \
  --policy.push_to_hub=false \
  --policy.pretrained_path=lerobot/pi0_base \
  --policy.compile_model=false \
  --policy.gradient_checkpointing=true \
  --policy.dtype=bfloat16 \
  --policy.freeze_vision_encoder=false \
  --policy.train_expert_only=false \
  --policy.device=cuda \
  --batch_size=8 \
  --steps=20000 \
  --output_dir=/home/user/result/pi0
```

可通过下面命令进行模型推理，其中：
* `--dataset.repo_id` #推理数据的路径
* `--policy.pretrained` #已训练完成的模型的路径
* `--robot.move_mode` #要与数据集采集的类型保持一致
* `--dataset.episode_time_s` #每个 episode 的推理时长（秒），默认60
* `--dataset.num_episodes` #总共跑多少个 episode，默认50
* `--dataset.reset_time_s` #每个 episode 之间 reset 阶段的时长（秒），默认60

```
lerobot-record \
  --robot.type=a3_follower \
  --robot.addr='{"right":"10.42.0.101"}' \
  --dataset.repo_id=eval/eval_pickandplace \
  --dataset.single_task="Pick up the block and place it." \
  --dataset.push_to_hub=false \
  --policy.type=pi0 \
  --policy.pretrained_path=/home/user/result/pi0/checkpoints/20000/pretrained_model \
  --robot.cameras='{right: {"type": "opencv", "index_or_path": "/dev/video0", "width": 640, "height": 480, "fps": 30, "auto_white_balance": False, "white_balance_temperature": 5000, "auto_exposure": False, "exposure_value": 300, "gain": 1}}' \
  --display_data=true \
  --robot.move_mode="joint" 
```

#### 3. Pi0.5
可通过下面命令进行模型训练，其中：
* `--policy.type` #模型类型
* `--policy.push_to_hub` #训练完成的模型上传到hub
* `--dataset.repo_id` #数据集路径
* `--batch_size` #一步所输入的数据量(若显存不足，可以尝试调小)
* `--steps` #训练步数
* `--output_dir` #模型保存的路径（tensorboard也保存在该路径了）
* `--policy.freeze_vision_encoder` #是否冻结视觉编码器参数
* `--policy.train_expert_only` #是否只训练专家网络部分

```
lerobot-train \
  --dataset.repo_id=test/pick_and_place \
  --policy.type=pi05 \
  --policy.push_to_hub=false \
  --policy.pretrained_path=lerobot/pi05_base \
  --policy.compile_model=false \
  --policy.gradient_checkpointing=true \
  --policy.dtype=bfloat16 \
  --policy.freeze_vision_encoder=false \
  --policy.train_expert_only=false \
  --policy.device=cuda \
  --batch_size=8 \
  --steps=20000 \
  --output_dir=/home/user/result/pi05
```

可通过下面命令进行模型推理，其中：
* `--dataset.repo_id` #推理数据的路径
* `--policy.pretrained` #已训练完成的模型的路径
* `--robot.move_mode` #要与数据集采集的类型保持一致
* `--dataset.episode_time_s` #每个 episode 的推理时长（秒），默认60
* `--dataset.num_episodes` #总共跑多少个 episode，默认50
* `--dataset.reset_time_s` #每个 episode 之间 reset 阶段的时长（秒），默认60

```
lerobot-record \
  --robot.type=a3_follower \
  --robot.addr='{"right":"10.42.0.101"}' \
  --dataset.repo_id=eval/eval_pickandplace \
  --dataset.single_task="Pick up the block and place it." \
  --dataset.push_to_hub=false \
  --policy.type=pi05 \
  --policy.pretrained_path=/home/user/result/pi05/checkpoints/020000/pretrained_model \
  --robot.cameras='{right: {"type": "opencv", "index_or_path": "/dev/video0", "width": 640, "height": 480, "fps": 30, "auto_white_balance": False, "white_balance_temperature": 5000, "auto_exposure": False, "exposure_value": 300, "gain": 1}}' \
  --display_data=true \
  --robot.move_mode="joint" 
```

#### 4. WALL-OSS
可通过下面命令进行模型训练，其中：
* `--policy.type` #模型类型
* `--policy.push_to_hub` #训练完成的模型上传到hub
* `--dataset.repo_id` #数据集路径
* `--batch_size` #一步所输入的数据量(若显存不足，可以尝试调小)
* `--steps` #训练步数
* `--output_dir` #模型保存的路径（tensorboard也保存在该路径了）

```
lerobot-train \
  --dataset.repo_id=test/pick_and_place \
  --policy.push_to_hub=false \
  --policy.type=wall_x \
  --policy.pretrained_name_or_path=x-square-robot/wall-oss-flow \
  --policy.prediction_mode=diffusion \
  --policy.attn_implementation=eager \
  --policy.device=cuda \
  --batch_size=8 \
  --steps=20000 \
  --output_dir=/home/user/result/wall-oss 
```

可通过下面命令进行模型推理，其中：
* `--dataset.repo_id` #推理数据的路径
* `--policy.pretrained` #已训练完成的模型的路径
* `--robot.move_mode` #要与数据集采集的类型保持一致
* `--dataset.episode_time_s` #每个 episode 的推理时长（秒），默认60
* `--dataset.num_episodes` #总共跑多少个 episode，默认50
* `--dataset.reset_time_s` #每个 episode 之间 reset 阶段的时长（秒），默认60

```
lerobot-record \
  --robot.type=a3_follower \
  --robot.addr='{"right":"10.42.0.101"}' \
  --dataset.repo_id=eval/eval_pickandplace \
  --dataset.single_task="Pick up the block and place it." \
  --dataset.push_to_hub=false \
  --policy.type=wall_x \
  --policy.pretrained_path=/home/user/result/wall-oss/checkpoints/020000/pretrained_model \
  --robot.cameras='{right: {"type": "opencv", "index_or_path": "/dev/video0", "width": 640, "height": 480, "fps": 30, "auto_white_balance": False, "white_balance_temperature": 5000, "auto_exposure": False, "exposure_value": 300, "gain": 1}}' \
  --display_data=true \
  --robot.move_mode="joint" 
``` 

## D3 双臂数据采集

D3 为双臂机型，机械臂类型为 `d3_follower`，遥操类型为 `d3_leader`。与 A3 的区别：
* `--robot.addr` / `--teleop.addr` # 直接填控制器 IP（双臂共用一个控制器，默认端口 8090），不需要写成字典
* `--robot.left_arm.enable_action` / `--robot.right_arm.enable_action` # 分臂使能，采集数据需要为 false，推理时保持默认 true
* `--robot.cameras` # 相机设置，相机名称（left/top/right）务必和训练集保持一致
* `--dataset.fps` # 采集帧率，需与训练、推理保持一致
* `--dataset.episode_time_s` # 每条数据的录制时长（秒），默认60
* `--dataset.reset_time_s` # 每条之间 reset 阶段的时长（秒），默认60
* `--robot.enable_reset_collision_detection` # 回初始位置过程中开启碰撞检测（默认 true），回零完成自动关闭
* `--robot.reset_collision_sensitivity` # 碰撞灵敏度 0~2，默认 1
* `--robot.reset_timeout_s` # 回零超时时间（秒），超时判定为碰撞/受阻并中止，默认 15

```
lerobot-record \
 --robot.type=d3_follower \
 --robot.addr="10.42.0.101" \
 --robot.move_mode="joint" \
 --teleop.type=d3_leader \
 --teleop.addr="10.42.0.101" \
 --teleop.move_mode="joint" \
 --dataset.repo_id=test/pick_and_place \
 --dataset.num_episodes=1 \
 --dataset.single_task="Pick and place." \
 --dataset.push_to_hub=false \
 --dataset.fps=20 \
 --dataset.episode_time_s=100 \
 --dataset.reset_time_s=100 \
 --robot.left_arm.enable_action=false \
 --robot.right_arm.enable_action=false \
 --robot.cameras='{left: {type: "opencv", index_or_path: "/dev/video10", width: 640, height: 480, fps: 30, "fourcc": "MJPG", "backend": 200}, top: {type: "opencv", index_or_path: "/dev/video12", width: 640, height: 480, fps: 30, "fourcc": "MJPG", "backend": 200}, right: {type: "opencv", index_or_path: "/dev/video8", width: 640, height: 480, fps: 30, "fourcc": "MJPG", "backend": 200}}' \
 --display_data=true
```

注（安全）：

(1) 运行 `lerobot-record` / `lerobot-replay` 时，程序连接机械臂后会**先自动回 init 初始位置**（双臂 + 夹爪）。回零前请确认双臂运动范围内没有人员和障碍物，并手扶急停以防万一。

(2) init 位置的关节数值硬编码在 `src/lerobot/robots/carm_d3/robot_d3.py` 的 `reset_to_initial_position()` 方法中（`init_joint_pos_left` / `init_joint_pos_right` 两个数组），如需更换初始位姿请修改这两组数值。

(3) 回零过程默认开启碰撞检测（碰撞触发或超时未到位会中止并报错），相关参数见上面 `--robot.enable_reset_collision_detection` / `--robot.reset_collision_sensitivity` / `--robot.reset_timeout_s` 的说明。

## D3 模型训练及其推理

### ACT

训练命令与 A3 一致，只需把 `--dataset.repo_id` 换成 D3 采集的数据集：

```
lerobot-train \
  --policy.type=act \
  --policy.push_to_hub=false \
  --policy.optimizer_lr=1e-5 \
  --policy.optimizer_lr_backbone=1e-5 \
  --dataset.repo_id=test/pick_and_place \
  --batch_size=8 \
  --steps=100000 \
  --output_dir=/home/user/result/act_d3 
```

推理命令，其中：
* `--dataset.repo_id` #推理数据的路径，必须以 eval_ 开头
* `--policy.pretrained_path` #已训练完成的模型的路径
* `--policy.temporal_ensemble_coeff` #时序融合系数，开启后每步都重新推理，动作更平滑
* `--policy.n_action_steps` #开启时序融合时必须为 1
* `--dataset.fps` #需与训练数据集采集的 fps 保持一致

```
lerobot-record \
 --robot.type=d3_follower \
 --robot.addr="10.42.0.101" \
 --robot.move_mode="joint" \
 --policy.type=act \
 --policy.pretrained_path=/home/user/result/act_d3/checkpoints/100000/pretrained_model \
 --policy.temporal_ensemble_coeff=0.01 \
 --policy.n_action_steps=1 \
 --dataset.repo_id=eval/eval_d3_pick_and_place \
 --dataset.single_task="Pick and place." \
 --dataset.push_to_hub=false \
 --dataset.fps=20 \
 --robot.cameras='{left: {type: "opencv", index_or_path: "/dev/video10", width: 640, height: 480, fps: 30, "fourcc": "MJPG", "backend": 200}, top: {type: "opencv", index_or_path: "/dev/video12", width: 640, height: 480, fps: 30, "fourcc": "MJPG", "backend": 200}, right: {type: "opencv", index_or_path: "/dev/video8", width: 640, height: 480, fps: 30, "fourcc": "MJPG", "backend": 200}}' \
 --display_data=true
```

## D3 数据回放

```
lerobot-replay \
  --robot.type=d3_follower \
  --robot.addr="10.42.0.101" \
  --robot.move_mode="joint" \
  --dataset.repo_id=test/pick_and_place \
  --dataset.episode=0
```
