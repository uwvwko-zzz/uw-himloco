# UW HIMLoco · 轮足机器人

基于 Isaac Gym 和 HIMLoco 的轮足机器人强化学习训练框架，支持复杂地形课程学习、ONNX 导出与 MuJoCo sim2sim 验证，并提供浏览器控制面板和地形编辑工具。

仓库：<https://github.com/uwvwko-zzz/uw-himloco>。本说明对应 **`wheel` 分支**。

## 获取代码

```bash
git clone --branch wheel https://github.com/uwvwko-zzz/uw-himloco.git
cd uw-himloco
```

以下命令均在仓库根目录运行。本地目录名可以是 `himloco_wu`。

## 当前任务

以 [任务注册文件](legged_gym/envs/__init__.py) 为准：

| 任务名 | 功能 | 配置 | 日志目录 |
| --- | --- | --- | --- |
| `w1w` | W1W 轮足机器人复杂地形行走 | [W1W 配置](legged_gym/envs/w1w/w1w_config.py) | `logs/w1w_rough/` |
| `w1w_2` | W1W 楼梯落脚课程实验 | [W1W_2 配置](legged_gym/envs/w1w_2/w1w_2_config.py) | `logs/w1w_2_rough/` |

## 演示视频

### W1W

[![W1W 演示画面](assert/w1w_1_preview.gif)](assert/w1w_1.mp4)

[观看原视频](assert/w1w_1.mp4)

### W1W_2

[![W1W_2 演示画面](assert/w1w_2_preview.gif)](assert/w1w_2.mp4)

[观看原视频](assert/w1w_2.mp4)

上方为无声动态演示，点击画面或链接可查看原视频。

## 安装环境

### Isaac Gym 训练环境

训练需要支持 Isaac Gym 的 Linux / NVIDIA GPU 环境。先准备 Isaac Gym 及其配套的 Python、PyTorch 和 CUDA 依赖，再安装算法库与本项目。

**本仓库未包含 `rsl_rl/`。** 需要另行准备 HIMLoco 版本的算法库，包含 `HIMActorCritic` 和 `HIMOnPolicyRunner` 接口。

```bash
# 替换为实际目录
pip install -e /path/to/isaacgym/python
pip install -e /path/to/HIMLoco/rsl_rl
pip install -e .

# ONNX 导出依赖
pip install onnx onnxruntime
```

如果保留原 HIMLoco 多目录布局，算法库在项目同级目录，可使用 `pip install -e ../rsl_rl`。

### MuJoCo 环境

ONNX sim2sim 可以在独立 Python 环境运行，无需启动 Isaac Gym。安装内置工具包会同时安装 MuJoCo、ONNX Runtime、NumPy、Pillow 和 PyYAML 等依赖：

```bash
pip install -e ./mujoco/mujoco-gui
```

详细说明见 [MuJoCo GUI README](mujoco/mujoco-gui/README.md)。

## 训练

```bash
python legged_gym/scripts/train.py --task=w1w --headless
python legged_gym/scripts/train.py --task=w1w_2 --headless
```

`w1w_2` 使用独立的楼梯地形和训练逻辑，详情见 [W1W_2 说明](legged_gym/envs/w1w_2/README.md)。

模型与日志保存在 `logs/<experiment_name>/<run>/`。以下命令中的 `YOUR_RUN` 和 `model_XXXX` 是占位符，请替换为实际训练目录和模型名称。

## Isaac Gym 策略测试

显式指定 checkpoint 与机身高度：

```bash
python legged_gym/scripts/play.py --task=w1w \
  --model logs/w1w_rough/YOUR_RUN/model_XXXX.pt --height 0.45
```

## ONNX 导出

导出脚本从 checkpoint 推断网络维度。虽然位于 `onnx/46/`，也支持轮足策略的 58 维单步观测、348 维历史观测与 16 维动作。

```bash
python legged_gym/scripts/onnx/46/pt_to_onnx.py \
  --model logs/w1w_rough/YOUR_RUN/model_XXXX.pt \
  --output logs/w1w_rough/YOUR_RUN/model_XXXX.onnx
```

将模型路径替换为实际 checkpoint 路径。不指定 `--output` 时，输出到 checkpoint 同目录的同名 `.onnx` 文件。

## MuJoCo sim2sim

使用与机器人和训练任务匹配的 ONNX 模型：

```bash
# W1W 浏览器控制面板
bash mujoco/w1w/start_gui.sh \
  --onnx logs/w1w_rough/YOUR_RUN/model_XXXX.onnx

# W1W_2 参考模型与浏览器 GUI
bash mujoco/w1w_2/start_gui.sh
```

浏览器面板默认地址为 `http://127.0.0.1:8765`。

常用控制：`W/S` 前后移动，`A/D` 侧移，`Q/E` 转向。高度调节、复位与外力扰动等按键以各播放器说明为准：

- [W1W 仿真说明](mujoco/w1w/README.md)

### 地形与模型工具

```bash
# W1W 地形编辑器
bash mujoco/w1w/start_editor.sh

# 查看 W1W 模型、关节和碰撞体
python -m runtime_control.preview mujoco/w1w/w1w.xml

# URDF 转换工具
bash mujoco/mujoco-gui/start_urdf_converter.sh
```

## 策略接口

W1W 使用混合控制：12 个腿关节目标位置与 4 个轮关节目标速度，最终转换为关节力矩。

| 项目 | 当前配置 |
| --- | --- |
| 单步观测 | 58 维 |
| 历史长度 | 6 步 |
| 策略输入 | 348 维 |
| 策略输出 | 16 维 |
| 物理步长 | 0.005 s |
| 控制间隔 | 4 个物理步，策略频率 50 Hz |

单步观测包含速度指令（3）、机身角速度（3）、重力投影（3）、关节位置特征（16）、关节速度（16）、上一时刻动作（16）和高度指令（1）。

连续轮关节的位置处理、关节顺序、轮子方向、动作缩放和控制增益必须与训练配置一致。部署时应使用与训练配置对应的 adapter。

## 奖励函数解析与设计

以下数值来自当前 `w1w` 和 `w1w_2` 的配置类，`0` 表示关闭该项；历史模型实际使用的参数以其 `config_snapshot/` 为准。两个任务的基础奖励权重相同，`w1w_2` 额外加入楼梯落脚进度、停滞惩罚和地形相关的姿态约束调整。

实现入口：[基础奖励](legged_gym/envs/base/legged_robot.py)、[W1W 轮足奖励](legged_gym/envs/w1w/wheeled_legged_robot.py)、[W1W_2 轮足奖励](legged_gym/envs/w1w_2/wheeled_legged_robot.py)和 [W1W_2 楼梯课程](legged_gym/envs/w1w_2/stair_course.py)。

### 总奖励与时间缩放

每个奖励函数先返回未加权特征 `f_i`，再乘以配置权重 `w_i` 与控制步长 `Δt`。当前控制步长为 `0.02 s`：

```text
r_regular = Δt × Σ(w_i × f_i)
r_total   = max(r_regular, 0) + Δt × w_termination × I(非超时终止)
```

两个任务均启用 `only_positive_rewards=True`。裁剪作用于普通奖励之和，负项仍会降低正项形成的收益；终止惩罚在裁剪后添加，因此总奖励仍可为负。代码记录的各项 `episode_sums` 是裁剪前的加权累积值，不能直接相加当作最终回报。

权重不是单步实际奖励，需要结合特征值与控制步长理解。

### 基础行走：跟踪、稳定与能耗

| 奖励项 | 两任务权重 | 特征与设计目的 |
| --- | --- | --- |
| `tracking_lin_vel` | 3 | `exp(-‖v_xy-v_cmd‖²/0.25)`，鼓励平面速度跟踪 |
| `tracking_ang_vel` | 2 | `exp(-(ω_z-ω_cmd)²/0.25)`，鼓励转向跟踪 |
| `lin_vel_z` | -0.5 | 机身坐标系竖直速度平方，抑制弹跳 |
| `ang_vel_xy` | -0.1 | 横滚、俯仰角速度平方和，抑制摇晃 |
| `orientation` | -0.5 | 重力投影水平分量平方和，鼓励机身保持水平 |
| `base_height` | -2 | 相对地形的机身高度与高度指令之间的平方误差 |
| `height_tracking` | 1.5 | `exp(-高度误差²/0.0025)`，强化目标高度附近的精细跟踪 |
| `torques` | -5e-6 | 所有执行器力矩平方和，限制持续大力矩 |
| `joint_power` | -2e-6 | `Σ∣关节速度 × 力矩∣`，减少机械功率消耗 |
| `leg_dof_acc` | -1e-7 | 12 个腿关节加速度平方和，抑制腿部抖动 |
| `wheel_dof_acc` | -2.5e-9 | 4 个轮关节加速度平方和，约束轮速突变 |
| `action_rate` | -0.005 | `‖a_t-a_(t-1)‖²`，限制相邻动作变化 |
| `smoothness` | -0.005 | `‖a_t-2a_(t-1)+a_(t-2)‖²`，限制动作二阶差分 |
| `collision` | -0.5 | 配置中的非轮部位接触力超过 0.1 N 的数量，减少机身、腿部碰撞 |
| `termination` | -0.5 | 非超时终止事件惩罚，普通超时不触发 |

高度采用“平方误差惩罚 + 指数跟踪奖励”：偏差较大时仍有误差代价，接近目标时指数项提供更明显的收益。W1W 默认站立高度为 0.45 m；实际高度目标读取高度指令。

腿和轮的速度尺度不同，因此关闭通用 `dof_acc`，分别设置加速度惩罚。各项特征的单位和大小不同，不能仅凭权重绝对值判断贡献大小。

### 轮足专用：平地滚动、越障抬腿与零指令站立

| 奖励项 | 两任务权重 | 生效方式与设计目的 |
| --- | --- | --- |
| `stand_still` | -2 | 低速度指令下惩罚腿关节默认姿态的 L1 偏差，带直立程度缩放 |
| `joint_pos_penalty` | -0.5 | 腿关节默认姿态偏差的 L2 范数；判为静止时乘以 5，并按直立程度缩放 |
| `moving_hip_default` | -1 | 移动且基本直立时，惩罚髋关节偏离各自默认角度，限制轮端异常姿态 |
| `zero_command_leg_default` | 0 | 接近零指令且直立时，惩罚腿关节默认姿态的 L1 偏差 |
| `wheel_speed` | -2e-4 | `Σmax(∣轮速∣-45,0)²`，仅惩罚超速部分 |
| `wheel_vel_penalty` | -0.01 | 移动状态惩罚离地轮空转，静止状态惩罚全部轮速 |
| `wheel_contact_loss` | -0.2 | 有移动指令时惩罚离地轮数量，使用一步接触滞回过滤接触抖动 |
| `zero_command_wheel_action` | 0 | 接近零指令且直立时，惩罚轮动作绝对值和 |
| `zero_command_wheel_velocity` | 0 | 接近零指令且直立时，惩罚实际轮速绝对值和，减少漂移 |
| `foot_clearance` | 0 | 轮心在机身坐标系中的高度误差平方，乘以相对机身的水平运动速度 |

轮足设计以“容易地形保持滚动，必要时主动抬腿”为目标，因此关闭 `feet_air_time`、`diagonal_sync`、`hip_mirror_symmetry`、`stand_four_feet`、`stand_orientation` 和 `default_pos_linear` 等项。没有强制传统四足对角小跑接触时序，也没有持续奖励腾空。

### 两种任务的地形和训练区别

| 配置 | `w1w` | `w1w_2` |
| --- | --- | --- |
| 目标 | 复杂地形上的速度、姿态与高度跟踪 | 在相同基础运动目标上学习稳定上下楼梯 |
| 地形等级 | 10 级，初始最高等级 5 | 7 级，初始最高等级 1 |
| 楼梯阶高 | 0.05–0.30 m | 0.05–0.20 m，按 0.005 m 高度网格取整 |
| 楼梯课程 | 按常规地形课程规则 | 单独统计落脚和完整进度，使用专门的升降级规则 |
| 每环境每轮采样 | 100 步 | 24 步 |
| 默认训练轮数 | 4500 | 10000 |

两者的 `terrain_proportions` 配置相同，依次为平滑斜坡 0.05、粗糙斜坡 0.05、上下楼梯 0.35/0.30、离散障碍 0.15、碎石 0.05、碎木 0.05，其余类型为 0。课程模式按固定地形列采样，所以实际列数以离散分配结果为准。

### W1W_2：楼梯落脚奖励

| 新增项 | 配置权重 | 生效方式与目的 |
| --- | ---: | --- |
| `supported_stair_progress` | 0.5 | 在楼梯上有平移指令且姿态稳定时，记录每个轮子首次落到更高进度台阶的增量，鼓励真实落脚 |
| `stair_stall` | -0.5 | 在楼梯附近、累计有运动指令超过 1 秒后，如果沿指令方向的速度低于目标的一半，按速度缺口给出 0–1 的代价 |

**落脚奖励按轮子分别累计，而不是要求四轮同一时刻同时着地。** 每个轮子需要接触力大于 1 N、轮心高度接近地面，并处于对应台阶区域；机器人还需要基本直立且角速度小于 1.5 rad/s。单轮首次前进一级的特征增量是四轮平均值的 `1/4`；实现中再除以 `Δt`，因此乘回权重和时间步后，未受总奖励裁剪影响时贡献 `0.5 / 4 = 0.125`。同一轮已经记过的台阶不会重复给进度奖励；单步跨越多个台阶时按新增级数计算。

课程升级使用比单轮奖励更严格的**整机完成进度**：四个轮子都曾到达相应级数，当前轮子高度也达到该级数，机身达到相应高度，且稳定时至少三个轮子受支撑。这样交替落轮有学习信号，但一次抬轮或短暂碰到高处不能单独满足整机课程要求。

| 等级 | 阶高 | 要求完成的整机台阶数 |
| ---: | ---: | ---: |
| 0 | 5 cm | 3 |
| 1 | 7.5 cm | 4 |
| 2 | 10 cm | 6 |
| 3 | 12.5 cm | 7 |
| 4 | 15 cm | 8 |
| 5 | 17.5 cm | 9 |
| 6 | 20 cm | 9 |

楼梯回合的期望平移距离达到 2 m、完成当前等级要求、回合经过至少 80% 的时长且没有失败时升级；有足够尝试但失败，或未完成且连一级整机进度都没有时降级。部分完成但不满足上述条件的回合保持等级；没有足够平移指令的回合也保持等级。楼梯之外的地形仍使用距离和失败情况进行课程调整。

### W1W_2：越障时的姿态约束

`w1w_2` 保留相同的 `joint_pos_penalty`、`moving_hip_default` 和 `wheel_contact_loss` 权重，但在有运动指令、身体稳定且至少三轮接地的起伏地形上，会根据轮下地面高度差，或靠近楼梯边缘的情况计算 0–1 的 `relief`。前两项乘以 `1 - 0.5 × relief`；轮子接触丢失项只在恰好一轮离地时应用相同系数。因此满足条件时这些代价最多减半，多轮离地不会因此获得同样的接触惩罚减免。`w1w` 不做这项地形相关调整。

这一设计给必要的抬腿和腿部姿态变化留出空间，同时保留速度跟踪、碰撞、能耗与动作平滑等约束。楼梯高度和轮下地形用于训练阶段的奖励与课程计算；它们不作为独立的楼梯高度或边缘位置直接输入 actor 的 58 维单步观测。

### 调参原则与验证

先保证速度跟踪和任务阶段能产生有效收益，再逐步增加稳定、能耗和动作平滑约束。若策略一直滚动顶住台阶，应检查抬腿动作是否被姿态、接触丢失和加速度代价压制；若高频抖腿，应检查腿加速度、动作差分、轮空转与关节速度超限项。

调参应结合每项加权日志、最终回报、地形通过率和实际动作观察。`w1w_2` 可重点查看 `stair_landed_wheel_risers`、`stair_supported_risers`、`stair_full_flight_rate`、`stair_promotion_rate`、`stair_demotion_rate` 和 `stair_failure_rate`；其中升降级等比率基于达到尝试距离的楼梯回合。正奖励裁剪会让多个较差动作都得到零回报，因此要结合全程完成率、耗时和实际轨迹判断，不能仅以训练回报升高认定有效。

## 项目结构

```text
.
├── legged_gym/
│   ├── envs/
│   │   ├── base/          # 环境与配置基类
│   │   ├── w1w/           # 轮足环境与 W1W 配置
│   │   └── w1w_2/         # 独立楼梯课程与配置
│   ├── scripts/          # 训练、测试与 ONNX 导出
│   └── utils/            # 任务注册、地形与辅助工具
├── mujoco/
│   ├── w1w/              # W1W GUI 播放器与机器人模型
│   ├── w1w_2/            # W1W_2 参考模型 GUI
│   ├── mujoco-gui/       # 浏览器面板、地形编辑与模型工具
│   └── scripts/          # 模型转换工具
├── resources/robots/    # URDF、网格与 MJCF 资源
├── setup.py
├── LICENSE
└── README.md
```

训练运行和模型保存在 `logs/`；当前 `.gitignore` 只排除了指定的本地任务日志，W1W 日志是否上传取决于 Git 暂存内容。

## 来源与许可证

本项目基于 HIMLoco 与 legged_gym 相关工作修改，保留原有版权声明。许可证见 [LICENSE](LICENSE)，第三方组件以各自声明为准。
