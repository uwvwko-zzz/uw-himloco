# 00000JQG HIMLoco 训练、二次开发与 Sim2Real 部署指南

> 本文面向使用本项目进行策略训练、机器人适配和真机部署的开发人员。文中统一使用 `<HIMLOCO_ROOT>` 表示客户克隆后的 `himloco_gym` 根目录，使用 `<JQGDOG_ROOT>` 表示客户自己放置真机部署工程的目录。这两个名称都不是需要创建的固定绝对路径。

## 1. 交付范围与总体流程

整套链路分为四层：

```text
JQG URDF / STL / 关节参数
              │
              v
Isaac Gym + Legged Gym 并行环境
              │  4096环境、PPO/HIM、46维观测×6帧
              v
       PyTorch checkpoint (.pt)
              │  导出并对齐输出
              v
          ONNX policy
              │
       ┌──────┴──────┐
       v             v
  MuJoCo sim2sim   JQG 真机 Sim2Real
                    IMU + 12电机 + 遥控/键盘
```

推荐的交付验收顺序为：模型静态检查 → Isaac Gym 训练 → Isaac Gym 回放 → ONNX 一致性检查 → MuJoCo sim2sim → 真机悬空测试 → 低速落地测试 → 扩大指令范围。

## 2. 项目框架

### 2.1 训练仓库的关键目录

```text
<HIMLOCO_ROOT>/
├── legged_gym/
│   ├── envs/
│   │   ├── base/
│   │   │   ├── base_task.py
│   │   │   ├── legged_robot.py
│   │   │   └── legged_robot_config.py
│   │   ├── 00000JQG/
│   │   │   ├── jqg_config.py
│   │   │   └── README.md
│   │   └── __init__.py
│   ├── scripts/
│   │   ├── train.py
│   │   ├── play.py
│   │   ├── 46/
│   │   └── onnx/46/pt_to_onnx.py
│   └── utils/
│       ├── task_registry.py
│       ├── terrain.py
│       └── helpers.py
├── resources/robots/00000JQG/
│   ├── urdf/00000JQG.urdf
│   ├── meshes/
│   └── jqg.xml
├── mujoco/jqg/
│   ├── config.yaml
│   ├── config_terrain.yaml
│   ├── play_onnx.py
│   └── play_onnx_terrain.py
├── logs/jqg_rough/                 # 运行后生成
└── rsl_rl/                        # PPO/HIM 算法库，可能作为同级包安装
```

各部分职责：

- `jqg_config.py` 只覆盖 JQG 与通用基类不同的机器人参数、PD参数、指令范围、域随机化和奖励权重。
- `legged_robot_config.py` 是全局基类，定义环境数、观测维度、地形、噪声、PPO 参数等。修改它会影响所有继承该基类的机器人。
- `legged_robot.py` 实现 Isaac Gym 环境、观测构造、PD 扭矩、奖励计算、reset、指令采样、地形课程和域随机化。
- `envs/__init__.py` 将 `jqg` 任务注册到 `task_registry`。
- `task_registry.py` 根据 `--task=jqg` 创建环境、算法 runner 和日志目录。
- `train.py` 是训练入口；`play.py` 用于加载 checkpoint、回放和导出 TorchScript。
- `onnx/46/pt_to_onnx.py` 将 46 维版本 checkpoint 中的 estimator + actor 封装为一个 ONNX。
- `mujoco/jqg` 用第二物理引擎验证观测、关节顺序、动作和动力学参数。

### 2.2 运行时调用链

```text
train.py
  └── import legged_gym.envs
      └── task_registry.register("jqg", LeggedRobot, JQGRoughCfg, JQGRoughCfgPPO)
          ├── make_env()        -> LeggedRobot + Isaac Gym
          └── make_alg_runner() -> HIMOnPolicyRunner + HIMPPO
                                      └── learn()
```

JQG 没有重写环境类，而是复用 `LeggedRobot`，通过 `JQGRoughCfg` 作配置差异化。新机器人二开时，优先新建配置子类，不要直接在基类里硬编码机型判断。

## 3. JQG 当前训练规格

### 3.1 机器人与控制

| 项目 | 当前值 |
|---|---:|
| 自由度 | 12，每条腿 hip/thigh/calf |
| 任务名 | `jqg` |
| 实验名 | `jqg_rough` |
| Isaac Gym 仿真步长 | `0.005 s` / 200 Hz |
| 策略周期 | `decimation=4`，即 `0.02 s` / 50 Hz |
| 控制方式 | P 位置控制 |
| KP / KD | `120.0 / 3.0` |
| 动作缩放 | `0.25 rad` |
| 目标角 | `q_target = q_default + 0.25 * action` |
| 初始基座高度 | `0.45 m` |
| 每回合时长 | `20 s` |
| 并行环境数 | 基类默认 `4096`，可用 `--num_envs` 覆盖 |

关节策略张量顺序必须在训练、MuJoCo、ONNX 和真机中完全一致：

```text
0  FL_hip_joint       3  FR_hip_joint       6  RL_hip_joint       9  RR_hip_joint
1  FL_thigh_joint     4  FR_thigh_joint     7  RL_thigh_joint    10  RR_thigh_joint
2  FL_calf_joint      5  FR_calf_joint      8  RL_calf_joint     11  RR_calf_joint
```

URDF 默认站立角（rad）：

```text
FL: [ 0.0, -0.8,  1.5]
FR: [ 0.0,  0.8, -1.5]
RL: [ 0.0, -0.8,  1.5]
RR: [ 0.0,  0.8, -1.5]
```

`collapse_fixed_joints=False` 不能随意改为 `True`。JQG 的 `foot_Link` 通过 fixed joint 与 calf 连接，折叠后可能导致 `feet_indices` 为空，足端接触、腾空时间和终止逻辑失效。

### 3.2 指令空间

仿真内部保存 5 维指令：

| 索引 | 含义 | JQG 范围 |
|---:|---|---:|
| 0 | 机身 x 方向线速度 | `[-1.0, 1.0] m/s` |
| 1 | 机身 y 方向线速度 | `[-1.0, 1.0] m/s` |
| 2 | yaw 角速度 | `[-3.14, 3.14] rad/s` |
| 3 | heading | `[-3.14, 3.14] rad` |
| 4 | 机身高度 | `[0.35, 0.55] m` |

指令每 `10 s` 重采样。`heading_command=True` 时，环境根据 heading 误差重新计算 yaw 角速度；`play.py` 测试时会关闭 heading 模式，直接使用 yaw 指令。

### 3.3 Actor 观测空间

单帧 46 维，6 帧历史共 276 维。历史顺序是最新帧在前：

```text
[current_t, current_t-1, current_t-2, ..., current_t-5]
```

| 索引 | 维度 | 内容 | 缩放/公式 |
|---:|---:|---|---|
| `[0:3]` | 3 | `vx, vy, wz` 指令 | `*[2.0, 2.0, 0.25]` |
| `[3:6]` | 3 | 机身坐标系角速度 | `*0.25` |
| `[6:9]` | 3 | 世界重力在机身系的单位投影 | 水平时应接近 `[0,0,-1]` |
| `[9:21]` | 12 | 关节位置偏差 | `(q-q_default)*1.0` |
| `[21:33]` | 12 | 关节速度 | `dq*0.05` |
| `[33:45]` | 12 | 上一步策略 action | 无量纲 |
| `[45]` | 1 | 高度指令 | `(h-0.45)/0.10` |

高度 `0.35/0.45/0.55 m` 对应观测 `-1/0/+1`。实机或其他仿真器不应把高度直接以米填入第 45 维。

Actor 不直接观测真实基座线速度。HIM estimator 根据 276 维历史估计 3 维速度和 16 维 latent，再与当前 46 维观测拼接后送入 actor。

### 3.4 Critic 特权观测

单步特权观测为 239 维：

```text
46 actor单帧 + 3真实基座线速度 + 3外扰 + 187地形高度点
```

这些仿真特权信息只用于训练 critic/estimator，真机不需要地形高度图或基座线速度传感器。

### 3.5 奖励与终止

JQG 的主要正奖励是线速度跟踪 `1.5`、角速度跟踪 `0.8`、基座高度 `0.5`、足端腾空时间 `1.0` 和外扰恢复 `1.0`。主要惩罚包括竖直速度、机身倾斜、碰撞、动作变化、平滑性、关节功率、扭矩限制、对角腿同步和左右对称。

基座接触地面会终止 episode；thigh/calf/base 接触会进入碰撞或特权接触计算。更改 link 名时必须同步修改 `foot_name`、`penalize_contacts_on`、`terminate_after_contacts_on` 和 `privileged_contacts_on`。

### 3.6 域随机化和抗扰

JQG 继承基类中的质量、质心、摩擦、电机强度、KP/KD、初始关节位置和控制延迟等随机化。JQG 关闭旧的速度瞬移 `push_robots` 和单步 `disturbance`，改为有持续时间的随机外力/外力矩：

- 水平外力 `30–100 N`；
- 三轴外力矩 `5–30 N·m`；
- 间隔 `3–8 s`；
- 持续 `0.10–0.30 s`；
- 恢复奖励窗 `2 s`；
- 前 `200000` 个环境步按课程从 `0.25` 强度逐步提高。

二开时不要只追求仿真中的最高速度。域随机化范围应基于真机测量，过宽会降低性能，过窄会增大 sim-to-real gap。

## 4. 安装与环境检查

本项目依赖 NVIDIA Isaac Gym，具体 Python、PyTorch、CUDA 和显卡驱动版本必须与交付的 Isaac Gym 版本匹配。不建议不加验证地升级环境。

在已准备好 Isaac Gym 的 Python 环境中：

```bash
cd <HIMLOCO_ROOT>
pip install -e .
```

确认任务已注册、URDF 可读：

```bash
python -c "from legged_gym.envs import *; from legged_gym.utils import task_registry; print(task_registry.get_cfgs('jqg')[0].asset.file)"
test -f resources/robots/00000JQG/urdf/00000JQG.urdf
```

训练前先做静态模型检查：

```bash
python legged_gym/scripts/test_angle.py --robot=jqg --height=0.45
```

应确认：12 个可控关节均存在；顺序为 FL/FR/RL/RR；默认角没有穿模；足端 link 和碰撞体存在；重力方向、转轴和关节限位正确。

## 5. JQG 训练流程

### 5.1 首次训练

```bash
cd <HIMLOCO_ROOT>
python legged_gym/scripts/train.py --task=jqg --headless
```

小显存 GPU 先减少并行环境：

```bash
python legged_gym/scripts/train.py --task=jqg --headless --num_envs=1024
```

限制迭代次数用于烟雾测试：

```bash
python legged_gym/scripts/train.py --task=jqg --headless --num_envs=256 --max_iterations=10
```

默认每轮每个环境采样 100 步，最大 4500 迭代，每 100 迭代保存一次。输出目录：

```text
<HIMLOCO_ROOT>/logs/jqg_rough/<MonDD_HH-MM-SS_run_name>/
├── model_100.pt
├── model_200.pt
└── ...
```

### 5.2 监控训练

可用 TensorBoard 监控 reward、episode length、算法 loss 和课程进度：

```bash
tensorboard --logdir logs/jqg_rough
```

训练期间至少关注：

- episode length 是否从很短逐渐增长；
- `tracking_lin_vel` / `tracking_ang_vel` 是否改善；
- 碰撞、扭矩限制、动作变化和功率惩罚是否异常；
- 低速、零速、横移、旋转和不同高度指令是否都被学到；
- 是否出现依靠关节限位、脚尖拖地、高频抖动或躯干碰地的“奖励钻空子”行为。

### 5.3 续训注意事项

`helpers.py` 支持 `--resume --load_run --checkpoint`，但当前 `train.py` 在 `train()` 中显式执行了：

```python
args.resume = False
```

因此当前版本直接传 `--resume` 会被覆盖，不能真正续训。二开时应先删除该行，再执行：

```bash
python legged_gym/scripts/train.py --task=jqg --headless \
  --resume --load_run <RUN_DIRECTORY_NAME> --checkpoint <CHECKPOINT_NUMBER>
```

`<RUN_DIRECTORY_NAME>` 是 `logs/jqg_rough/` 下的目录名，不是完整路径。使用 `-1` 表示最新 run/checkpoint。续训前必须保证网络结构和观测维度与 checkpoint 一致；45 维模型不能直接作为 46 维模型续训。

### 5.4 Isaac Gym 回放

加载指定 checkpoint：

```bash
python legged_gym/scripts/play.py --task=jqg \
  --model logs/jqg_rough/<RUN_DIRECTORY_NAME>/model_<N>.pt \
  --x-vel 0.3 --y-vel 0.0 --yaw-vel 0.0 --height 0.45
```

不传 `--model` 时会尝试加载最新模型。当前 `play.py` 的默认 `height_cmd=0.25`，低于 JQG 训练范围 `[0.35,0.55]`，因此测试 JQG 时必须显式传 `--height 0.45` 或先修改脚本默认值。

验收不应只看前进。建议至少测试以下组合：

```text
站立:   vx=0.0, vy=0.0, yaw=0.0, h=0.45
前后:   vx=±0.3，再逐步扩大
横移:   vy=±0.2
转向:   yaw=±0.4
高度:   h=0.40 / 0.45 / 0.50
混合:   小幅 vx + vy + yaw
扰动:   从小外力开始，观察恢复而非仅不倒
```

## 6. ONNX 导出和一致性验证

### 6.1 导出 46 维版本

```bash
cd <HIMLOCO_ROOT>
python legged_gym/scripts/onnx/46/pt_to_onnx.py \
  --model logs/jqg_rough/<RUN_DIRECTORY_NAME>/model_<N>.pt \
  --output artifacts/jqg_model_<N>.onnx
```

该脚本的 ONNX 内已包含：

```text
276D history -> HIM estimator -> vel(3) + latent(16)
             -> concat(current 46D, vel, normalized latent)
             -> actor -> 12D action
```

它不包含观测缩放、历史维护、`action_scale`、PD控制或真机坐标转换；这些由部署程序完成。

导出脚本会对比 PyTorch 原模型和 wrapper，安装 `onnxruntime` 后还会对比 ONNX 输出。验收时应保存最大误差、ONNX opset、输入名和输出名。当前预期：

```text
input : obs_history, float32, [batch, 276]
output: actions,     float32, [batch, 12]
```

### 6.2 不要混用 45/46 维脚本

本 JQG 策略使用 46D×6=276D。仓库仍保留 `scripts/45` 和 `scripts/onnx/45` 作为历史版本，不得用它们导出当前 JQG checkpoint。`helpers.py` 中通用 TorchScript exporter 仍有截取 45 维的历史逻辑，因此客户以 ONNX 部署时应使用上述 `onnx/46/pt_to_onnx.py`。

## 7. MuJoCo Sim2Sim

MuJoCo 用于发现“策略在 Isaac Gym 中能跑，但因关节顺序、坐标、时序或动力学差异无法迁移”的问题。它不是可以跳过的展示环节。

安装相关 Python 包后，运行平地验证：

```bash
cd <HIMLOCO_ROOT>
python mujoco/jqg/play_onnx.py \
  --config mujoco/jqg/config.yaml \
  --onnx artifacts/jqg_model_<N>.onnx
```

如果脚本当前命令行定义与上述不同，以实际帮助为准：

```bash
python mujoco/jqg/play_onnx.py --help
```

关键配置位于 `mujoco/jqg/config.yaml`：`timestep=0.005`、`decimation=4`、`kp=120`、`kd=3`、`action_scale=0.25`、高度范围 `[0.35,0.55]`。这些值必须与训练配置一致。

Sim2Sim 应检查：

- MJCF 是 `6-DoF floating base + 12 joints`，预期 `nq=19, nv=18, nu=12`；
- actuator 关节顺序是 FL/FR/RL/RR，每腿 hip/thigh/calf；
- 水平初始状态的 projected gravity 接近 `[0,0,-1]`；
- 单帧观测 46 维，历史 276 维，新帧在前；
- 第一步 previous action 为 0，后续为上一次 ONNX 输出；
- PD 更新率和策略更新率区分正确；
- 零指令站立稳定，正负速度、横移、yaw 和高度指令的方向正确；
- action 、扭矩、关节速度、足端打滑和接触力没有持续异常。

当前 `mujoco/jqg/play_onnx.py` 在第一次推理时用当前帧填充全部 6 帧历史；Isaac Gym reset 和真机 `policy_runner` 则从零历史开始，再将当前帧推入最前方。这只影响启动后最初几个策略周期，但做严格数值对齐时应统一为训练时的零历史行为。

若 Isaac Gym 正常而 MuJoCo 立即倒地，先查顺序、默认角、转轴方向、角速度所在坐标系、重力投影和控制周期，不要先调奖励或盲目重训。

## 8. 真机部署工程

### 8.1 部署目录结构

下面的 `<JQGDOG_ROOT>` 为客户自行选择的工作空间，不应在代码中写死为交付方电脑的路径。

```text
<JQGDOG_ROOT>/src/
├── dog_motor/
│   ├── config/dog.yaml
│   ├── policy/model_<N>.onnx
│   ├── src/
│   │   ├── policy_runner.cpp
│   │   ├── joint_coordinate_transform.hpp
│   │   ├── motor_state_service.cpp
│   │   ├── motor_udp_client.cpp
│   │   ├── read_motor_states.cpp
│   │   └── *_udp_protocol.hpp
│   ├── systemd/
│   ├── CMakeLists.txt
│   └── README.md
├── dog_hardware_services_arm64/
│   └── dog-hardware-services-arm64/
├── dm_imu/
└── motor-sdk/
```

真机数据流：

```text
键盘 / ELRS ──> vx, vy, yaw, height ─┐
IMU UDP:55200 ─> gyro, orientation ───┤
电机UDP:55202 ─> 12×(q,dq) ───────┼─> 46D×6 ─> ONNX ─> 12 actions
                                           │                         │
                                           │                         v
                                           └─< motor_state_service <─ 坐标转换+PD目标
                                                       │
                                                       v
                                                  CAN0..CAN3 / 12电机
```

组件频率：IMU 服务约 1000 Hz；电机服务 200 Hz；`policy_runner` 50 Hz；ELRS 持续刷新最新通道。

### 8.2 真机坐标转换

策略张量顺序与 Isaac Gym 一致，不是 YAML 文件的书写顺序，也不是 CAN ID 从小到大的顺序。

当前硬件标定中，电机逆时针为正，URDF 顺时针为正，12 个关节全部取反：

```text
q_urdf = q_urdf_default - (q_motor - q_motor_default)
dq_urdf = -dq_motor

delta_q_urdf  = action_scale * action
delta_q_motor = -delta_q_urdf
q_motor_cmd   = q_motor_default + delta_q_motor
```

DM-J10010-2EC 在当前机构中按直驱处理，不得沿用其他机型的小腿减速比乘除。物理电机 default、软件限位和坐标转换编译在 `joint_coordinate_transform.hpp`，并与 `dog.yaml` 启动时互相校验。换电机、重置电零位、改 CAN ID 或改机构后必须重新标定，不能只改其中一处。

### 8.3 真机安全状态机

```text
PRONE --O/中档--> GO_DEFAULT --> DEFAULT --Y/高档--> RL
  ^                                      │               │
  └── P/低档 <── GO_PRONE <─────── X/中档 <──┘
                                                        │
                                              倾倒/通信故障
                                                        v
                                                  DAMPING（锁存）
```

- 启动后不会自动进入 RL。
- 起立和趴下按关节组分阶段平滑运动，避免 12 台电机同时突跳。
- 超过倾角阈值并持续设定时间后，进入 MIT 阻尼模式：`kp=0, dq=0, tau=0, kd=damping_kd`。
- DAMPING 是锁存状态，排除故障并重启服务后才能恢复。
- 策略与电机服务中断超过看门狗时间时，电机服务进入阻尼锁存。

### 8.4 编译真机程序

边缘计算机安装 C++17 编译工具、yaml-cpp 和与 CPU 架构一致的 ONNX Runtime：

```bash
sudo apt update
sudo apt install -y build-essential cmake libyaml-cpp-dev
test -f /opt/onnxruntime/include/onnxruntime_cxx_api.h
test -f /opt/onnxruntime/lib/libonnxruntime.so
```

ARM64 板必须使用 ARM64 ONNX Runtime，不能复制 x86_64 电脑上的动态库。

```bash
cd <JQGDOG_ROOT>/src/dog_motor
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

成功后应生成：

```text
build/read_motor_states
build/motor_state_service
build/motor_udp_client
build/policy_runner
```

### 8.5 替换策略模型

```bash
cp <HIMLOCO_ROOT>/artifacts/jqg_model_<N>.onnx \
   <JQGDOG_ROOT>/src/dog_motor/policy/
```

然后修改：

```yaml
# <JQGDOG_ROOT>/src/dog_motor/config/dog.yaml
policy:
  model: ../policy/jqg_model_<N>.onnx
  action_scale: 0.25
```

模型路径相对 `dog.yaml` 所在目录解析，不受启动终端当前目录影响。替换后先用 ONNX Runtime 或启动日志确认输入 `[1,276]`、输出 `[1,12]`。

### 8.6 真机首次上电流程

> **危险：下列程序会真实使能并驱动 12 台电机。首次运行必须用可靠吊架将四足完全离地，人员远离腿部扫过区，准备能直接切断电机主电的硬件急停。软件限位、Ctrl+C、UDP 和 systemd 都不能代替硬件急停。**

1. 核对机械安装、电机 ID、零位、关节方向和限位。
2. 禁用策略自启动，机身悬空，电机主电急停可随时触发。
3. 启动 IMU，确认水平时映射后重力接近 `[0,0,-1]`。
4. 配置 CAN，只读检查 12 电机的位置、速度和驱动状态。
5. 启动唯一电机服务，再启动策略程序。
6. 只进入 default，核对每条腿的运动方向；有一个方向错误就立即急停。
7. 悬空进入 RL，先用零速和默认高度，检查 action、目标角、实际角、倾角与数据年龄。
8. 小幅正负指令悬空验证，再以低增益/小指令落地。
9. 确认落地站立、退出 RL、趴下和看门狗均正常后，才逐步扩大速度。

启动命令示例：

```bash
# IMU必需；仅use_remote=true时ELRS必需
sudo systemctl restart dog-imu.service
sudo systemctl restart dog-elrs.service

cd <JQGDOG_ROOT>/src/dog_motor
./can.sh
ip -brief link show type can

# 电机服务启动前的独占式只读检查
./build/read_motor_states --once

# 终端1：唯一直连CAN的常驻服务
./build/motor_state_service --timeout-ms 100

# 终端2：策略
./build/policy_runner --config config/dog.yaml
```

不要同时运行 `read_motor_states`、其他直连 CAN 脚本和 `motor_state_service`，多个进程会抢读 CAN 反馈。

### 8.7 键盘/遥控操作

键盘模式：

| 按键 | 功能 |
|---|---|
| `O` | 从趴姿分阶段进入 default |
| `Y` | 从 default 进入 RL |
| `X` | 退出 RL 并回到 default |
| `P` | 从 default 分阶段趴下并失能 |
| `W/S` | 前进/后退 |
| `A/D` | 左移/右移 |
| `Q/E` | 左转/右转 |
| `N/M` | 高/低机身高度，松开回默认高度 |
| `R` | 清空策略历史 |
| `Ctrl+C` | 退出 |

ELRS 模式中，通道、方向、最大指令和死区在 `dog.yaml/policy.remote` 配置。三档开关为低档趴下、中档站立、高档 RL。遥控方向错误时修改 `vx_sign/vy_sign/yaw_sign`，不要为了修正遥杆方向去改电机坐标符号。

### 8.8 正常停机

1. 先让机器人退出 RL，返回 default，再趴下。
2. 先在策略终端 `Ctrl+C` 停止 `policy_runner`。
3. 再停止 `motor_state_service`。
4. 最后根据需要停止 IMU/ELRS 服务和电机主电。

不要在 RL 运行时先停电机服务。策略崩溃或失联后看门狗会锁存阻尼，检查原因并重启电机服务后位置命令才会重新接受。

## 9. 二次开发指南

### 9.1 换机械结构或 URDF

建议依次完成：

1. 在独立机型目录放置 URDF/mesh，保留清晰、稳定的 joint/link 命名。
2. 核对质量、惯量、质心、碰撞体、转轴、关节限位和默认姿态。
3. 新建配置子类并在 `envs/__init__.py` 注册新 task，避免破坏已验证的 JQG 配置。
4. 使用静态角度脚本验证序号、方向和 default。
5. 同步 MuJoCo MJCF、执行器顺序和真机坐标中间层。
6. 网络输入维度、动作维度或关节顺序一旦改变，原 checkpoint 通常不能直接续训或部署。

### 9.2 改观测

观测不是只改 `num_one_step_observations` 一个数字。必须同步：

- `legged_robot_config.py` 的 actor/privileged 维度；
- `legged_robot.py::compute_observations()` 和终止观测；
- HIM actor/estimator 创建参数；
- ONNX exporter 的模型维度和 current-observation 截取；
- MuJoCo 观测构造；
- 真机 `policy_runner.cpp` 的单帧维度、历史长度和拼接顺序；
- 旧 checkpoint 兼容性和自动化对齐测试。

推荐将观测定义作为单一规格文件或至少编写 Python/C++ 对照测试，防止训练与部署各自演化。

### 9.3 改动作、PD 或频率

以下值属于同一套控制接口，需同步更改并重新验证：

```text
sim.dt
control.decimation
control.action_scale
control.stiffness / damping
MuJoCo timestep / decimation / kp / kd
policy_runner period / action_scale
motor service update rate / kp / kd
```

在真机上临时改 KP/KD 可用于低风险调试，但如果与训练差异过大，应把差异加入域随机化并重新训练。只降 `action_scale` 会改变策略的实际动作含义，并不等价于一般意义上的“安全降增益”。

### 9.4 改奖励和课程

调整顺序建议为：

1. 先定义可量化验收指标，例如速度 RMSE、倒地率、能耗、滑移率、恢复时间。
2. 每次只改少量奖励项，保留 seed、Git commit、配置快照和对照组。
3. 先平地、小指令、弱扰动，再扩展地形、速度和扰动课程。
4. 检查奖励的量纲和计算频率；权重不能脱离 `dt` 和实际数值范围单独比较。
5. 通过 Isaac Gym 多 seed 评估和 MuJoCo 对照后再上真机。

## 10. 常见问题排查

| 现象 | 优先检查 |
|---|---|
| `Task jqg was not registered` | `envs/__init__.py` 是否导入并注册 JQG，当前 Python 是否加载了此工作区 |
| URDF 加载失败 | `asset.file`、相对 mesh 路径、文件名大小写、权限 |
| `feet_indices` 为空 | `foot_name` 和 link 命名；JQG 是否错开 `collapse_fixed_joints` |
| checkpoint 加载 shape mismatch | 45/46 维版本混用，历史长度或 actor/critic 结构变化 |
| `--resume` 仍从头训练 | `train.py` 中 `args.resume=False` 尚未删除 |
| `play.py` 姿态异常偏低 | 未显式传 `--height 0.45`，脚本默认 0.25 m |
| ONNX 输入维度错误 | JQG 需要 `[batch,276]`，不是 270 |
| Isaac Gym 正常、MuJoCo 反向或倒地 | joint order/default/axis、gravity、body angular velocity frame、decimation |
| 只有 MuJoCo 启动前几帧与其他端不一致 | MuJoCo 首帧复制到 6 帧，而训练/真机使用零历史后推入当前帧 |
| MuJoCo 正常、真机腿向反方向运动 | 电机零位与 `joint_coordinate_transform.hpp`，不是奖励 |
| 真机持续高频抖动 | dq 单位/符号、角速度坐标系、延迟、PD、历史顺序、previous action |
| 策略对指令无响应 | command 索引和缩放、ELRS 通道、死区、是否已进入 RL |
| 高度指令反常 | 第 45 维应填归一化值，而不是原始米数 |
| 运行一段时间后遥控延迟 | UDP 队列是否排空并取最新 ELRS 包，检查 data age |
| 通信短暂中断后不恢复位置控制 | 看门狗已进入锁存阻尼，排障后重启电机服务 |
