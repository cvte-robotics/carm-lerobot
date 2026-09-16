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
 --robot.cameras=--robot.cameras='{right: {"type": "opencv", "index_or_path": "/dev/video0", "width": 640, "height": 480, "fps": 30, "auto_white_balance": False, "white_balance_temperature": 5000, "auto_exposure": False, "exposure_value": 300, "gain": 1}}' \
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
  --robot.cameras=--robot.cameras='{right: {"type": "opencv", "index_or_path": "/dev/video0", "width": 640, "height": 480, "fps": 30, "auto_white_balance": False, "white_balance_temperature": 5000, "auto_exposure": False, "exposure_value": 300, "gain": 1}}' \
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
    --robot.cameras=--robot.cameras='{right: {"type": "opencv", "index_or_path": "/dev/video0", "width": 640, "height": 480, "fps": 30, "auto_white_balance": False, "white_balance_temperature": 5000, "auto_exposure": False, "exposure_value": 300, "gain": 1}}' \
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
  --robot.cameras=--robot.cameras='{right: {"type": "opencv", "index_or_path": "/dev/video0", "width": 640, "height": 480, "fps": 30, "auto_white_balance": False, "white_balance_temperature": 5000, "auto_exposure": False, "exposure_value": 300, "gain": 1}}' \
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
  --robot.cameras=--robot.cameras='{right: {"type": "opencv", "index_or_path": "/dev/video0", "width": 640, "height": 480, "fps": 30, "auto_white_balance": False, "white_balance_temperature": 5000, "auto_exposure": False, "exposure_value": 300, "gain": 1}}' \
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
  --robot.cameras=--robot.cameras='{right: {"type": "opencv", "index_or_path": "/dev/video0", "width": 640, "height": 480, "fps": 30, "auto_white_balance": False, "white_balance_temperature": 5000, "auto_exposure": False, "exposure_value": 300, "gain": 1}}' \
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
  --robot.cameras=--robot.cameras='{right: {"type": "opencv", "index_or_path": "/dev/video0", "width": 640, "height": 480, "fps": 30, "auto_white_balance": False, "white_balance_temperature": 5000, "auto_exposure": False, "exposure_value": 300, "gain": 1}}' \
  --display_data=true \
  --robot.move_mode="joint" 
``` 