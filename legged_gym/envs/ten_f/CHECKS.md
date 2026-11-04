# 10f 配置检查

检查日期：2026-10-10。检查对象包括实例化后的配置、基类运行逻辑、原始/简化 URDF，以及此前 Isaac Gym CPU 加载得到的关节和刚体顺序。未运行 GPU 训练。

## 继承

`TenFRoughCfg` 和所有覆盖的嵌套配置类均继承 `LeggedRobotCfg` 对应类；`scales` 也继承基类，不会丢失未写出的权重。PPO 的 policy/algorithm 配置全部继承，runner 只覆盖实验名和运行名。

环境继承值：4096 环境，12 动作，46 维单步观测，276 维历史观测，239 维特权观测（46+3+3+187），20 秒 episode。仿真 dt=0.005，decimation=4，控制周期 0.02 秒。

## 最终奖励权重

| 项目 | 权重 | 来源 |
| --- | ---: | --- |
| tracking_lin_vel | 1.5 | ten_f |
| tracking_ang_vel | 0.8 | ten_f |
| base_height | 0.5 | ten_f |
| feet_air_time | 0.5 | ten_f |
| lin_vel_z | -1.0 | ten_f |
| orientation | -0.2 | ten_f |
| collision | -0.5 | ten_f |
| termination | -2.0 | ten_f |
| foot_clearance | -0.03 | ten_f |
| torques | -0.00001 | ten_f |
| smoothness | -0.01 | ten_f |
| default_pos_linear | -0.1 | ten_f |
| ang_vel_xy | -0.05 | 基类 |
| dof_acc | -0.00000025 | 基类 |
| action_rate | -0.01 | 基类 |

以上非零项都有对应奖励函数。运行时权重乘以控制周期 0.02。`only_positive_rewards=False`，负奖励保留。

以下最终权重为零：dof_vel、feet_stumble、stand_still、diagonal_sync、hip_mirror_symmetry、disturbance_recovery。`joint_power`、stand_four_feet、stand_orientation、feet_contact_forces 和关节限位奖励没有配置权重，因此不参与奖励。`max_contact_force=250` 目前没有启用对应接触力奖励，不能当作硬接触力限制。

高度奖励是正的指数跟踪奖励，目标使用第 5 个命令（0.34–0.42 m），不是固定的 base_height_target。足端间隙目标 -0.30 m 是相对机身坐标的高度。default_pos_linear 会惩罚偏离默认关节角，存在与大幅蹲起命令竞争的可能，需训练观察。

## 随机化实际状态

质量、质心、连杆质量、摩擦、恢复系数、电机强度、Kp、Kd、旧扰动力、推机器人、外力/力矩和动作延迟均显式关闭；对应范围仍从基类继承。

仍存在的随机性：

- randomize_initial_joint_pos=True；专用环境读取 initial_joint_pos_range（默认 [0.5,1.5]）；关闭开关后使用默认角，并裁剪到位置限位。
- 初始线速度和角速度直接采样 [-0.5,0.5]，没有配置开关。
- 速度/高度命令随机采样；速度课程学习继承开启，平地地形课程关闭。
- noise.add_noise=True，noise_level=1.3，但实际噪声路径见下面的问题。

## 轴方向和动作顺序

Isaac Gym 已确认自由度顺序：FL 三关节、FR 三关节、RL 三关节、RR 三关节；每条腿内依次 hip、thigh、calf。髋部动作索引 [0,3,6,9] 正确。足端顺序 LF、RF、LB、RB，对角同步函数的配对正确。左右髋部的物理镜像对应角度互为相反数，基类 hip_mirror_symmetry 的求和方式适用；当前权重保持零。

| 腿 | hip 轴 / 默认角 | thigh 轴 / 默认角 | calf 轴 / 默认角 |
| --- | --- | --- | --- |
| FL | -X / -0.05 | -Y / -0.8 | -Y / +1.5 |
| FR | -X / +0.05 | +Y / +0.8 | +Y / -1.5 |
| RL | +X / +0.05 | -Y / -0.8 | -Y / +1.5 |
| RR | +X / -0.05 | +Y / +0.8 | +Y / -1.5 |

所有关节 origin 的 rpy 都为零，无额外坐标旋转；轴均为单位向量。保留原导出名称 RL_htigh_joint，PD 的 joint 子串能匹配全部 12 个关节。默认角与 [0.5,1.5] 倍重置范围均满足限位。髋/大腿力矩上限 120 Nm、速度上限 21 rad/s；小腿 240 Nm、10.5 rad/s。扭矩计算按 URDF 力矩上限裁剪；动作目标位置没有按关节位置限位裁剪。

正运动学得到默认足端相对 BASE 原点位置：

| 足端 | x | y | z |
| --- | ---: | ---: | ---: |
| LF | 0.289664 | 0.210033 | -0.357170 |
| RF | 0.289664 | -0.210033 | -0.357170 |
| LB | -0.250336 | 0.210033 | -0.357170 |
| RB | -0.250336 | -0.210033 | -0.357170 |

四足同高、左右对称。计入足球半径，静态接地的 BASE 高度约 0.38367 m；初始化 z=0.42 m 时足底离地约 0.03633 m。初始化不是完全接地状态。

## ten_f 内的修复

新增 `ten_f_robot.py` 中的 `TenFRobot` 子类，修复以下问题：

1. `_reset_dofs` 读取 randomize_initial_joint_pos 和 initial_joint_pos_range；关闭时恢复默认角，重置结果按位置限位裁剪。
2. `_compute_torques` 在最终力矩限幅前应用 motor_strength_factors；开关关闭时不应用随机系数。
3. 普通和终止观测都在拼接历史前添加传感器噪声；高度扫描噪声也受 add_noise 控制，命令和高度命令保持无噪声。
4. 增加 `_reward_feet_stumble` 别名，调用基类 `_reward_stumble`，该奖励可配置非零权重。

`ten_f/__init__.py` 为任务类字典增加仅针对 `10f` 的注册路由，使共享初始化文件已有的注册语句使用 TenFRobot；其他任务保持原环境类。没有修改共享注册文件或基类，也没有给 LeggedRobot 添加/替换方法。

默认奖励权重和域随机化开关保持原配置；初始根速度依旧使用基类的 [-0.5,0.5] 随机采样。动作目标角未新增限位裁剪，力矩仍受 URDF 上限约束。

验证：`tests/test_runtime.py` 的 5 项 CPU 回归测试通过，覆盖任务路由范围、重置开关/自定义范围/限位、力矩随机化和饱和顺序、观测及终止观测噪声与维度、绊脚奖励别名。测试使用真实 PyTorch 和提取的基类观测/奖励方法，模拟 Isaac Gym 张量提交；未验证 GPU 仿真或训练收敛。
