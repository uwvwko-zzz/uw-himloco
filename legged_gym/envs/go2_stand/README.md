# Go2 后足端双足站立与行走

本目录是新的 `go2_stand`，与已有 `go2_sit` 分开。

## 当前任务：原地起身与恢复（2026-10-09）

`--task=go2_stand` 现在使用 `Go2StandStaticCycleCfg`，演示和验收从四足 default 姿态开始，
在同一回合内执行：四足保持 2 秒 → 起身 4 秒 → 双足原地保持 8 秒 → 回落 4 秒 → 四足恢复 6 秒。
所有速度指令范围固定为零；去掉迈步/摆脚奖励，增加姿态追踪，仅在稳定保持阶段奖励低水平速度和低转向速度。
策略始终输出全部关节的目标残差，显式 PD 在物理步执行；没有脚本接管或手写动作插值覆盖 actor。
参考姿态插值用于观测、关节目标基准和奖励，RL 输出目标残差。原地双足保持期间仍允许 RL 调整关节维持平衡。

保留地面摩擦、质量、质心、关节摩擦、PD 增益、控制延迟和观测噪声随机化。
接触提前量和接触求解刚度/阻尼没有随机化；现有 Isaac/MuJoCo 接触及速度约束差异仍需验证。
旧的 `go2_stand_track`、`go2_stand_cycle` 继续用于既有移动模型；`retrain_pd_dr.py` 是旧的移动训练管线，不用于本次任务。

从零训练，无需加载旧移动模型：

```bash
CUDA_VISIBLE_DEVICES=0 python train.py --task=go2_stand --algo=PPO \
  --num_envs=4096 --max_iterations=3000 \
  --output_name=go2_stand_static_cycle_v3 --headless
```

V3 使用 4096 环境：所有阶段限制小腿/膝部/机身等非足端支撑，双足阶段只允许两个后足。
最终判定为接触阈值 0.5 N、持续 40 ms 失败；双足稳定后高度低于 0.50 m 失败，
回落稳定 2 秒后 default 平均角误差大于 0.15 rad 失败。
训练前 1000 轮逐渐收紧姿态、高度、接触持续时间和恢复误差的限制，并逐渐增加负奖励权重。
稳定保持以外允许水平重心运动，增加抬升和重心转移奖励。

`static_motion.json` 是经 IK 和碰撞净空检查的参考：先保持四脚落地、后移重心，再抬前脚和机身；回落反向执行。
81 个参考点的最大 IK 误差小于 1e-5 m，非足端最小净空约 14 mm；这是运动学检查，不能作为动态稳定证明。
可使用 `build_static_motion.py` 重新生成。
训练初期约 35% 回合从 default 开始，40% 从双足保持开始，15% 从起身中段开始，10% 从回落开始；
逐渐变为 70% default、15% 双足、10% 起身、5% 回落。同一个 actor/PPO 学全部相位，没有第二个教师模型。
训练重置按相位同时设置物理状态、参考、延迟目标队列和历史观测；验收和演示关闭相位采样，强制最终课程限制。
新训练 actor 残差输出初始为零、探索标准差 0.3，仍由策略输出全部关节动作。
3000 是首次训练预算，不是已证实的收敛轮数。使用 `eval_cycle.py --velocity 0 0 0` 检查完整往返，
导出后在 MuJoCo 使用零速度验证。验收需要检查双足保持、初始/最终四足 default 角误差以及跌倒和漂移，不能只看奖励。

MuJoCo 严格验收使用 `mujoco/go2/stand/validate_static_cycle.py --onnx <模型路径>`，
它只增加测量和判定，不改变策略动作、PD 控制或演示脚本。

单次训练后自动验证 Isaac 名义/随机化和 MuJoCo 足端支撑、站立高度、default 恢复：

```bash
CUDA_VISIBLE_DEVICES=0 python legged_gym/envs/go2_stand/retrain_static_cycle.py \
  --output go2_stand_static_cycle_v3 --num-envs 4096 --iterations 3000
```

状态和日志在 `outputs/go2_stand_static_cycle_v3_pipeline/`。
MuJoCo 读取检查点内的参考数据，按原有 RL+PD 路径运行；没有添加控制接管。
目标是仅用两只后脚足端支撑，前脚、小腿、大腿和机身不接触地面，
在此基础上跟踪前后、侧向及转向速度指令。运动时允许后脚交替摆动和双支撑。

从参考项目 `bipedal_locomotion_for_quadrupedal_robots` 迁移的是历史本体观测估计
线速度与 COM–COP、非对称 critic、PPO 辅助监督和速度跟踪思路。
没有复制其缺失的入口、维度不一致及重复 encoder 优化器。
本任务进一步明确了后足端支撑、禁止小腿触地、水平速度坐标系和交替步态。

**实现与效果的区别：** 已验证几何、观测、梯度、GPU 仿真训练、阶段初始化和推理链路。
短时冒烟测试模型尚未经过充分训练，不能作为已经可靠站立或行走的模型。
往返轨迹同样需要训练和动态验证，几何可行不代表起身过程自然稳定。

## 1. 文件与任务

| 文件 | 职责 |
| --- | --- |
| [go2_stand.py](go2_stand.py) | 足端站立/行走环境、指令采样、参考、历史、COM/COP、奖励和终止 |
| [go2_stand_config.py](go2_stand_config.py) | 三阶段任务配置与 PPO 参数 |
| [math_utils.py](math_utils.py) | 水平航向变换、步态、质量正确的 COM 和接触加权 COP |
| [geometry.py](geometry.py) | 不启动 Isaac Gym 的 URDF 关节限位与碰撞净空检查 |
| [train.py](train.py) | 初始化、跨阶段 actor 迁移、断点续训 |
| [rl/Stand](../../../rl/Stand) | 历史 actor、辅助监督 PPO 与 runner |
| [play_stand.py](../../scripts/go2/play_stand.py) | Isaac Gym 播放与速度控制 |
| [ONNX 导出](../../../mujoco/go2/stand/pt2onnx.py) | 将历史 encoder 和 actor 一起导出 |
| [MuJoCo 验证](../../../mujoco/go2/stand/sim2sim.py) | 同一历史输入和位置控制目标的跨仿真检查 |

| task | 初始姿态 | 任务 |
| --- | --- | --- |
| `go2_stand_balance` | 后足端站立候选姿态 | 全部速度指令为零，先练站稳 |
| `go2_stand` | 四足 default 姿态 | 零速度指令，原地起身、双足保持、回落并恢复 default |
| `go2_stand_track` | 后足端站立候选姿态 | 从零训练单轴前后、侧移、转向和静止指令 |
| `go2_stand_cycle` | 四足姿态 | 四足等待 → 起身 → 站立/行走 → 回到四足 |

环境复用 `Go2BipedSit` 的状态刷新和复位工具，但重写观测、控制目标、奖励及终止，
不使用坐姿参考。原有 sit 任务的类、配置和播放入口保持独立。

## 2. 足端站立参考的几何依据

新的候选参考：pitch=-1.4 rad、root 高度 0.59 m，hip 角为零。
前腿 thigh=1.5、calf=-2.4；后腿 thigh=1.8、calf=-1.0。

按仓库内 Go2 URDF 的全部原始 primitive 碰撞体解析，候选姿态中：

- 后足端球形碰撞体下表面距地面约 4.3 mm，随后由重力落到地面。
- 最近的非足端碰撞体为后小腿末段，净空约 37 mm。
- 质心 x 投影与后脚中点相差约 2 mm，左右方向对称。
- 所有关节角均在 URDF 限位内。

可以重新检查配置对应的姿态：

```bash
python legged_gym/envs/go2_stand/geometry.py
```

程序读取配置中的常量，使用真实 URDF 的关节变换、局部质心和碰撞体几何。
这项检查不包含驱动动态、接触求解器、动作探索或外力，所以不能代替长时间保持测试。
修改关节角、倾角或高度后应先重新检查，再训练。

## 3. 坐标系、动作和步态

### 水平航向坐标系

速度指令 `[vx, vy, yaw_rate]` 分别表示水平航向的前进、左移和绕世界竖直轴的转向。
线速度由世界速度只消去 yaw 得到，不用完整机身逆旋转；yaw 跟踪取世界角速度 z 分量。
观测中的角速度仍用机身坐标系，重力方向也仍用机身坐标系。
默认 pitch 离 ±90° 奇异位置有余量；若改到极端姿态，需重新审查航向定义。

默认采样范围：vx `[-0.3,0.5] m/s`，vy `[-0.2,0.2] m/s`，yaw `[-0.5,0.5] rad/s`。
每 4 秒重新采样；静态任务始终为零。
播放时 `set_commands()` 关闭随机重采样，显式速度被限制到训练范围内。

### 残差位置控制

```text
q_target = clamp(q_reference + 0.35 × clip(action, -3, 3), soft_joint_limits)
```

PhysX 位置驱动 Kp=40、Kd=1，URDF effort 限制保留。
默认仿真步长 5 ms、decimation=4，策略 50 Hz。
本任务没有配置动作延迟，也不使用执行器网络或后空翻力矩包络。

stand/balance 中 `q_reference` 是固定站立角；cycle 中按 smoothstep 从四足角插值到站立角再返回。
行走的关节运动由策略残差产生，步态参考不直接输出预设关节摆动轨迹。

### 后脚步态

运动判据是有效指令的范数大于 0.05。
运动时左右后脚相位相差半周期，频率 1.5 Hz，支撑占空比 0.65；
超过半周期的支撑占比使两脚之间有双支撑，不要求跳跃式同时腾空。
摆脚参考高度为足端半径 0.022 m 加上最多 0.06 m 的正弦净空。
停止时两脚都应支撑，观测步态时钟归零。

这是当前版本的固定步频辅助奖励，未实现步频自适应或从示范数据模仿步态。

## 4. 观测和网络

每帧 49 维，历史按最旧到最新排列：

| 索引 | 内容 |
| --- | --- |
| `[0:3]` | 缩放后的机身角速度 |
| `[3:6]` | 机身重力方向 |
| `[6:9]` | 有效速度指令，cycle 的非行走阶段为零 |
| `[9:21]` | 相对当前参考角的关节位置，乘位置观测缩放 |
| `[21:33]` | 缩放后的关节速度 |
| `[33:45]` | 上一拍经过裁剪的策略动作 |
| `[45:47]` | 步态时钟 sin/cos，停止时均为零 |
| `[47:48]` | 站立混合系数，stand/balance 恒为 1 |
| `[48:49]` | episode 时间 / 最大 episode 时间，限制到 1 |

传感噪声只加到角速度、重力、关节位置和速度；指令、动作和阶段变量不加噪声。
actor 输入为四帧拼接的 **196 维**。复位时四帧均填入当前新观测，不带上次 episode 的历史。

```text
196 维历史 → encoder [256,128] → 6 维状态估计
当前 49 维 + 6 维估计 → actor [256,128,64] → 12 维动作
```

6 维估计为水平航向系线速度 3 维与 COM–COP 偏移 3 维。
encoder 使用 ReLU，actor/critic 使用 ELU；推理只需要 196 维历史。

critic 为 **58 维**：

| 索引 | 内容 |
| --- | --- |
| `[0:49]` | 当前无噪声帧 |
| `[49:52]` | 真实水平航向线速度 |
| `[52:55]` | 真实水平航向 COM–COP |
| `[55:56]` | root 世界高度 |
| `[56:58]` | 两后脚非负竖直接触力 / 100 |

辅助监督为两个 MSE 的和，与 PPO loss 在一次 backward 中相加。
encoder、actor、critic 使用同一个优化器，避免参考工程中“额外 optimizer 指向另一个 encoder”的问题。

### COM/COP 标签

每个环境分别保存随机化后的各刚体质量与局部质心；把局部质心按刚体姿态转到世界，
再按各环境实际质量求平均，得到世界 COM。
COP 只用两只后脚、竖直力大于 3 N 的接触做加权平均。
无接触时用两后脚位置均值回退，避免除零；此时静态 balance 奖励关闭。

复位当步刚体状态还未随新的 root/DOF 状态刷新，COM–COP 标签临时置零、后脚力置零，
避免把上次 episode 的状态作为新 episode 的监督标签。
COM–COP 的高度分量也是状态信息；静态平衡奖励只约束其水平两维。

## 5. 奖励与禁止小腿支撑

通用汇总为 `r_step = dt × Σ(weight_i × raw_i)`，不裁剪为非负。
以下权重是初始配置，尚未经过充分训练调优。

| 项 | 权重 | 原始公式 / 设计 |
| --- | ---: | --- |
| orientation_tracking | 6 | `exp(-4 × ||g-g_ref||²)`，明确后仰方向，避免不区分方向的竖起奖励 |
| height_tracking | 3 | `exp(-40 × (h-h_ref)²)` |
| tracking_lin_vel | 3 | `exp(-||v_xy-cmd_xy||²/0.16) × blend` |
| tracking_yaw | 1.5 | `exp(-(world_omega_z-cmd_yaw)²/0.16) × blend` |
| support | 3 | 静止要求双后脚接触；运动要求至少一后脚接触；站立支撑项还要求没有任何禁用刚体接触 |
| gait_contacts | 1.5 | 两后脚实际接触与预期支撑标志匹配的比例，乘 blend |
| swing_clearance | 1 | 摆脚高度跟踪 `exp(-400 × height_error²)`，只对摆脚计算，乘 blend |
| front_clearance | 1 | 前脚高度相对 0.15 m 的饱和奖励，乘 blend |
| forbidden_contacts | -8 | 除两后脚之外所有刚体接触力范数 >5 N 的数量，乘 blend |
| foot_slip | -0.2 | 有接触的后脚世界水平速度平方和，乘 blend |
| balance | 0.5 | `exp(-80 × ||COM–COP_xy||²)`，仅零指令且 COP 有效时开启，乘 blend |
| nominal_pose | 0.2 | `exp(-2 × mean((q-q_ref)²))`，软约束以允许行走 |
| quad_pose | 2 | 四足角误差的指数奖励，乘 `1-blend`，主要用于 cycle |
| action_rate | -0.02 | 相邻残差动作差平方和 |
| dof_vel | -0.001 | 关节速度平方和 |
| termination | -4 | 非超时失败步惩罚 |

“禁用刚体”包含前脚、前后腿 hip/thigh/calf、固定小腿末段、机身和头部。
因此“两后脚也接触，但小腿一起贴地”会失去站立 support 奖励、被额外扣分，并触发持续接触终止。
前脚净空奖励不能替代上述严格接触约束。

### 终止

- episode 达到 20 秒为正常超时。
- 方向误差 `||g-g_ref|| > 0.9` 或站立时 root 高度 <0.25 m。
- 机身或头部接触力超过 5 N，立即终止。
- 完全站立阶段 `blend>0.95`、复位已超过 0.3 秒后，禁用刚体连续接触至少 0.12 秒即终止。

cycle 的过渡阶段允许前脚支撑；禁用刚体奖励随 blend 渐进生效，严格持续接触终止只在完全站立时开启。
这不是对小腿触地的长期豁免，起身末端仍必须转成足端支撑。

## 6. 分阶段训练

在配置好 Isaac Gym 的环境中，从仓库根目录运行。参数中的轮数与环境数是示例，
按显存和验证结果调整；不要以达到固定轮数作为成功标准。

先训练足端静态平衡：

```bash
python train.py --task=go2_stand_balance --algo=PPO \
  --num_envs=2048 --max_iterations=4000 \
  --output_name=go2_stand_balance_v1 --headless
```

通过长期保持检查后，迁移到速度条件行走：

```bash
python train.py --task=go2_stand --algo=PPO \
  --num_envs=2048 --max_iterations=6000 --output_name=go2_stand_walk_v1 \
  --checkpoint_model=outputs/go2_stand_balance_v1/stage1_nn/last.pt --headless
```

如果要让速度跟踪任务从随机初始化重新训练，不传 `--checkpoint_model`：

```bash
python train.py --task=go2_stand_track --algo=PPO \
  --num_envs=2048 --max_iterations=6000 \
  --output_name=go2_stand_track_scratch_v3 --headless
```

`go2_stand_track` 从零训练时先给约 400 轮零速指令，然后在约 800 轮内逐步增加运动指令比例；
每次仅采样一个运动轴（或零速），非零指令有最低幅度。
除指数跟踪奖励外，速度绝对误差提供持续的优化信号；
运动中的步态奖励按实际指令方向进展缩放，原地踩步不再获得完整奖励。
先验证正反向、侧移和转向的实际速度及跌倒率，再决定是否进入往返阶段。
可用 `python legged_gym/scripts/go2/eval_stand.py --model=outputs/go2_stand_track_scratch_v3/stage1_nn/model_1500.pt`
在 16 个环境中测量六组速度指令。评测会在每组指令前复位环境。

行走可靠后，迁移到四足往返：

```bash
python train.py --task=go2_stand_cycle --algo=PPO \
  --num_envs=2048 --max_iterations=6000 --output_name=go2_stand_cycle_from_track_v2 \
  --checkpoint_model=outputs/go2_stand_track_scratch_v3/stage1_nn/model_6000.pt --headless
```

跨阶段不加 `--resume`：只加载 actor（含 encoder），重新初始化 critic、探索标准差和优化器。
往返阶段沿用第二阶段的单轴速度采样与跟踪奖励；速度奖励仅在双足行走阶段生效，
起身和回落阶段重点优化姿态、支撑及接触。
往返阶段将行走速度跟踪奖励加权，并在行走相位用第二阶段 actor 的动作均值作监督，
避免学习起身/回落时遗忘已经学会的前进和侧移。教师 actor 随 checkpoint 保存，
断点续训会恢复相同监督。
四足阶段的策略残差位置幅度为双足阶段的 15%，过渡时随站立混合系数平滑增加；
策略仍输出全部关节动作。这使迁移来的双足动作不会在训练初始的四足阶段立即破坏支撑。
同阶段继续训练加 `--resume`：恢复完整网络、优化器和迭代计数；`max_iterations` 是本次额外迭代数。
checkpoint 保存姿态、控制、观测缩放与阶段元数据，resume 恢复相关配置；
新任务不接受旧 sit 的 56 维 checkpoint 或参考工程的 checkpoint 直接初始化。

cycle 默认时间为四足等待 1 秒、起身 2.5 秒、站立/行走 10 秒、回落 2.5 秒，余下时间四足恢复。
所有阶段在同一 episode 中连续执行，不在切换处重置物理状态。
当前是固定时序往返，不是手柄事件触发的完整部署状态机。

## 7. 播放、导出与评估

```bash
python legged_gym/scripts/go2/play_stand.py \
  --model=outputs/go2_stand_walk_v1/stage1_nn/last.pt --velocity 0.2 0 0
```

W/S 增减前进速度，A/D 增减侧向速度，Q/E 增减转向速度，空格停止。
按键更新后的指令保持到下一次修改；不是松开按键自动停止。
零指令验证用 `--velocity 0 0 0`，无界面添加 `--headless --steps=1000`。
播放 cycle 检查点时添加 `--cycle` 运行往返；不加时从站立姿态开始。

```bash
python mujoco/go2/stand/pt2onnx.py \
  outputs/go2_stand_walk_v1/stage1_nn/last.pt

python mujoco/go2/stand/sim2sim.py \
  --onnx=outputs/go2_stand_walk_v1/stage1_nn/last_actor.onnx \
  --velocity 0.2 0 0 --duration=20
```

导出包含 encoder 和 actor，一张 ONNX 图接收 `[batch,196]`，输出 `[batch,12]`。
同时生成同名 JSON 元数据，MuJoCo 验证需要两者。导出时自动比较 PyTorch 与 ONNX 输出。
MuJoCo 使用现有 `go2_isaac.xml`，其中部分碰撞几何经过转换，与 Isaac Gym 原始 URDF 不完全相同。
跨仿真结果必须独立检查；此版本没有新增真机双足部署控制器。

评估应覆盖零速保持、正反向、侧向、左右转向、运动后停止，以及完整往返。
检查非足端接触率、后脚支撑、跟踪误差和失败次数，不能只看平均回报。
Isaac 播放在失败时自动复位；MuJoCo 报告首次低位或禁用接触时间，后续仍继续仿真。

TensorBoard：`Estimator/velocity_mse`、`Estimator/com_cop_mse`、各项 `Episode/rew_*`。
`Stand/*` 为该迭代末步的环境接触与速度指标，不是整轮或整段动作平均值。
零指令任务里 balance 和双后脚接触是重点；行走任务里应同时观察速度和交替支撑。

## 8. 验证命令与当前范围

```bash
python -m unittest discover -s tests -p test_go2_stand.py -v
python tests/check_go2_stand_runtime.py --headless
```

单元测试不需要 Isaac Gym，覆盖真实 URDF 净空、航向坐标系、步态双支撑、随机质量 COM、
COP 无接触回退、encoder 梯度、PPO 更新及旧 PPO 默认辅助损失为零。
运行时检查需要 Isaac Gym，覆盖 196/58 维、复位历史、足端奖励与小腿接触终止。

若直接调用 Conda 环境中的 Python 而未激活环境，需要让 PATH 包含该环境的 bin，
并让动态库搜索路径包含其 lib；否则 Isaac Gym 可能报缺少 Ninja 或 libpython。

当前从平面、小范围速度和温和摩擦/质量随机化开始，没有迁移楼梯任务、
自适应步频、视觉输入或多机器人训练，也未执行大规模收敛训练。
先达到足端站稳与行走的评估标准，再扩大指令范围与随机化。

### 本次实际验证记录（2026-09-29）

- 7 项单元测试通过，包含嵌套配置恢复回归测试。
- 4 环境 GPU PhysX 下，balance、walk、cycle 均完成短时 PPO 更新。
- balance checkpoint 向 walk 初始化通过；walk 完整断点续训通过。
- Isaac Gym 指定速度播放完成 100 步，环境历史复位、持续小腿接触终止和 cycle 指令门控检查通过。
- ONNX 导出与 PyTorch 随机批量输出比对通过，MuJoCo 无界面执行通过。

上述检查点只训练了 1–2 轮。Isaac Gym 的 100 步播放仍发生 2 次失败，
MuJoCo 短时播放也检测到禁用接触。这些结果证明链路和检测工作，**没有证明站稳或行走收敛**。
# 2026-10-09：PD 与域随机化重训

新训练使用显式 PD：每个 5 ms 物理步计算关节目标误差和力矩，按 URDF 额定力矩
限幅，策略仍输出位置残差。MuJoCo 读取 checkpoint 的控制类型，以同一公式计算力矩。
旧 POSE checkpoint 按保存的配置播放。

新增/补齐的随机化：

| 项目 | 范围 |
|---|---|
| 地面摩擦 | 0.5～1.25 |
| 基座质量 | ±0.5 kg |
| 三轴质心偏移 | 每轴 ±0.015 m |
| 关节库仑摩擦 | 每关节 0～0.25 Nm |
| 关节粘性摩擦 | 每关节 0～0.05 Nm/(rad/s) |
| Kp 乘数 | 每关节 0.85～1.15 |
| Kd 乘数 | 每关节 0.8～1.2 |
| 目标控制延迟 | 0～3 个物理步，即 0～15 ms |

电机参数、关节摩擦、延迟在每次复位时重新采样。延迟作用于完整关节目标，复位
时队列填充初始参考角，避免上一回合的目标进入下一回合。
`stand_config.json` 与 checkpoint 现在保存随机化、噪声、机器人和仿真参数。

从头训练行走，通过 Isaac（标称与随机化）和 MuJoCo 六指令检查后，再启动完整切换：

```bash
python legged_gym/envs/go2_stand/retrain_pd_dr.py \
  --track-output go2_stand_track_pd_dr_v1 \
  --cycle-output go2_stand_cycle_pd_dr_v1 \
  --num-envs 2048 --iterations 6000
```

管线状态与各阶段日志：`outputs/go2_stand_track_pd_dr_v1_pipeline/`。
验证不通过会记录 `validation_failed` 并停止后续阶段，不会把完成训练当作通过验证。
# V8：实机起身振荡后的训练调整

当前 `go2_stand` 从零训练配置增加以下内容（历史 checkpoint 按其自身元数据恢复）：

- 50 Hz 策略周期内对完整位置目标做 20 ms 一阶滤波，最大变化率 12 rad/s，
  即每个 20 ms 周期最多改变 0.24 rad；1 kHz 物理子步持续用最新 q/dq 计算 PD。
- 起身和回落阶段增加轻量动作变化、目标变化及未限幅力矩超出 URDF effort 的惩罚；
  原有姿态、高度、起身进度奖励及双足保持阶段约束保留。
- 新增反馈延迟随机化 0/20/40 ms；只延迟 IMU 和关节反馈，参考相位与上一拍策略动作保持当前值。
  critic 使用当前真实状态。复位时清除延迟队列，避免读取上一个 episode 的数据。
- nominal armature 为 0.002 kg·m²，训练时各关节随机为 0.001–0.01 kg·m²。
  这些数值是敏感性检查后的训练扰动范围，不是实机参数标定结果。

`go2_stand_control.py` 是训练、MuJoCo 和实机共用的目标整形函数；迁移训练代码时需要一并复制。
`control.target_update_unit=policy` 区分该版本与旧的物理子步滤波 checkpoint。
部署仍为完整 RL 位控；目标整形不生成独立起身轨迹。

```bash
python legged_gym/envs/go2_stand/check_static_control.py --num_envs=4096 --headless
python legged_gym/envs/go2_stand/retrain_static_cycle.py \
  --output go2_stand_static_cycle_v8 --num-envs 4096 --iterations 3000
```

完成后流水线执行 Isaac 标称/随机化验证，以及 MuJoCo 标称、20/40 ms 反馈延迟、
高传动惯量和两端摩擦系数的完整往返验证；仿真通过仍不代表真机已验证。
