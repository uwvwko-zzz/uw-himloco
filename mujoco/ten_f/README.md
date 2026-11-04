# 10f 楼梯策略的 MuJoCo sim2sim 验证

验证日期：2026-10-11。最终 Isaac Gym 检查点已经下载，并放在 `policies/checkpoint_5000.pt`；MuJoCo 直接使用导出的 `policies/policy_5000.pt`，运行时不依赖 Isaac Gym。

环境：`/home/zhou/miniconda3/envs/gym/bin/python`，MuJoCo 3.2.3、PyTorch 2.4.1。录像使用 EGL 离屏渲染和 imageio_ffmpeg；交互窗口使用 MuJoCo viewer。

## 结果

每种地形采用 3 个随机种子，每个种子 16 次独立初始状态，共 48 次。初始关节位置乘数为 0.8–1.2，初始侧向位置在 ±0.2m 内随机，根速度为零。

| 地形 | 前进 2.8m 成功 | 跌倒 | 未完成 |
| --- | ---: | ---: | ---: |
| 平地 | 48/48 | 0 | 0 |
| 5cm 台阶 | 48/48 | 0 | 0 |
| 10cm 台阶 | 48/48 | 0 | 0 |
| 15cm 台阶 | 48/48 | 0 | 0 |
| 20cm 台阶 | 27/48 | 9 | 12 |

这个标准与此前 Isaac Gym 评估对应：10 秒内前进至少 2.8m、爬升至少四级台阶高度减 0.12m、侧偏小于 0.75m、机身保持直立且此前未跌倒。成功即停止，所以不能将它当作整段楼梯通过率。

额外测试连续前进到 3.7m，接近九级楼梯末端，每种高度 3 个种子、每个种子 4 次，共 12 次：

| 台阶高度 | 连续爬升成功 | 跌倒 | 未完成 |
| --- | ---: | ---: | ---: |
| 15cm | 11/12（91.7%） | 1 | 0 |
| 20cm | 2/12（16.7%） | 2 | 8 |

按训练时传感器噪声幅度额外测试，每种地形 12 次：平地、5cm 均 12/12；10cm、15cm 均 11/12；20cm 为 6/12。样本规模不同，不宜直接比较噪声开启前后的百分点。

15cm 迁移表现较好，20cm 在 MuJoCo 中尚不稳定。此前 Isaac Gym 的 100% 成功率不能视为已经通过 sim2sim 或实机验收。未对策略重新训练，也未调整 PD、动作幅度或力矩上限来提高结果。

## 模型与接口

- `10f.xml` 使用训练时 `resources/robots/10f/urdf/10f_collision.urdf` 的 17 个刚体和碰撞几何；保留完整惯性张量，包括非对角项。总质量 40.317343kg，与 URDF 一致。
- 按关节名字映射 qpos、qvel 和 actuator，顺序 FL、FR、RL、RR，每腿 hip/thigh/calf；保留原名称 `RL_htigh_joint`。
- 观测顺序：缩放后的三轴命令、机身角速度、机身坐标下重力、12 个关节位置偏差、12 个关节速度、12 个上一帧动作、归一化高度命令。单帧 46 维，6 帧共 276 维，新帧在最前。
- 方向命令沿用训练环境：目标 heading 为零，yaw 命令为 `clip(0.5*wrap(-heading), -2, 2)`。前进速度 0.6m/s，高度命令 0.39m，归一化范围 0.37–0.41m。
- actor 使用 HIM estimator 的速度估计和归一化 16 维 latent；不使用地形扫描。导出策略与原 HIMActorCritic 对 256 组输入的最大误差为 0。
- 仿真 dt=0.005s，decimation=4，控制周期 0.02s。PD 为 80/2，动作幅度 0.35。髋和大腿限矩 120Nm，小腿 240Nm。每个仿真子步重新计算 PD 力矩。
- 关闭自碰撞，保留机器人与地形接触。MuJoCo 使用 Newton、implicitfast；接触解算器与 PhysX 不同。
- 地形使用宽 4m 的直线台阶，第一台阶从 x=1.3m 开始，踏面 0.30m，九级后接顶平台；与训练地形的前进截面对应，但未测试金字塔楼梯的侧边和转角。

质量、惯性、力矩和顺序核对见 `results/model_audit.json`。三项接口回归覆盖旋转坐标、heading 命令、本体角速度、归一化高度、历史顺序、上一帧动作和关节映射。

## 运行

从仓库根目录打开 15cm 楼梯交互窗口，播放约 10 秒：

```bash
/home/zhou/miniconda3/envs/gym/bin/python mujoco/ten_f/sim2sim.py --heights 0.15 --seeds 2 --trials 1 --viewer --output mujoco/ten_f/results/viewer.json
```

无窗口重跑完整短程验证：

```bash
/home/zhou/miniconda3/envs/gym/bin/python mujoco/ten_f/sim2sim.py
```

重跑整段楼梯测试：

```bash
/home/zhou/miniconda3/envs/gym/bin/python mujoco/ten_f/sim2sim.py --heights 0.15 0.20 --goal-distance 3.7 --trials 4 --output mujoco/ten_f/results/validation_full_flight.json
```

录制一个样例：

```bash
/home/zhou/miniconda3/envs/gym/bin/python mujoco/ten_f/sim2sim.py --heights 0.15 --seeds 2 --trials 1 --video mujoco/ten_f/results/mujoco_15cm_success.mp4 --output mujoco/ten_f/results/video_15cm_success.json
```

模型转换和接口回归：

```bash
/home/zhou/miniconda3/envs/gym/bin/python mujoco/ten_f/prepare.py
/home/zhou/miniconda3/envs/gym/bin/python mujoco/ten_f/test_interface.py
```

## 产物

- `policies/checkpoint_5000.pt`：下载的完整训练检查点。
- `policies/policy_5000.pt`：包含 estimator 和 actor 的 TorchScript 推理策略。
- `config.json`、`10f.xml`：专用运行参数和机器人模型。
- `results/validation.json`：修正 heading 接口后的 240 次短程验证。
- `results/validation_noise.json`：60 次含传感器噪声的验证。
- `results/validation_full_flight.json`：24 次连续爬升验证。
- `results/mujoco_15cm_success.mp4`、`results/mujoco_15cm.gif`：15cm 成功录像，原速。
- `results/mujoco_15cm.mp4`：15cm 在越过短程目标后继续爬升并跌倒的样例。
- `results/mujoco_20cm_failure.mp4`：20cm 未在 10 秒内完成的样例。
- `results/initial_interface/`：复核 heading 接口前的早期产物，不作为最终验证结果。

录像对应的轨迹和单次结果保存在同目录。每段录像使用一个确定的 seed/trial，不是整组通过率的替代品。


## ONNX 推理与 v2（2026-10-11 补充）

前述验证使用 TorchScript。现在 `export_checkpoint.py` 同时输出 `.pt` 和 `.onnx`，均包含 HIM estimator 和 actor，输入 `history[batch,276]`，输出 `actions[batch,12]`，动态 batch、opset 13。ONNX 图检查和 ONNX Runtime CPU 输出对照在导出时执行；零输入、正常/小幅/十倍幅度随机输入的误差保存在同名 `.export.json`。大幅度人工输入允许 1e-4 绝对误差，其余为 1e-5，相对误差均为 1e-5。正常随机输入 v2 最大绝对误差约 5.3e-6。

```bash
/home/zhou/miniconda3/envs/gym/bin/python mujoco/ten_f/export_checkpoint.py mujoco/ten_f/policies/v2/checkpoint_4000.pt mujoco/ten_f/policies/v2/policy_4000.onnx
/home/zhou/miniconda3/envs/gym/bin/python mujoco/ten_f/sim2sim.py --policy mujoco/ten_f/policies/v2/policy_4000.onnx --heights 0.15 0.20 --goal-distance 4.5 --trials 16 --output mujoco/ten_f/results/v2_onnx_top_landing.json
```

`.onnx` 由 ONNX Runtime 推理，`.pt` 由 TorchScript 推理，JSON 报告包含实际后端和模型 SHA256。五项接口测试覆盖动态 batch 和真实仿真历史输入的 ONNX/TorchScript 动作一致性；数值近似并不保证接触系统的整段轨迹或通过率完全相同。

v2 已完成 5000 次训练并下载 `policies/v2/checkpoint_4000.pt`（服务器选择的最佳检查点）及 `checkpoint_5000.pt`（最终检查点）；各自对应 `.pt` 和 `.onnx` 推理模型。服务器原验收使用 TorchScript，结果 **未通过**：所选 4000 检查点 15cm 38/48、20cm 2/48；含噪声分别 4/12、1/12。原始报告见 `analysis/v2_job_status.json` 和 `analysis/v2_scoreboard.json`。

本地 ONNX 验收使用相同 4.5m/九级/10秒标准，报告为 `results/v1_onnx_top_landing.json`、`v2_onnx_top_landing.json` 和 `v2_5000_onnx_top_landing.json`。本地 TorchScript 对照另存 `v1_torchscript_top_landing_local.json`、`v2_torchscript_top_landing_local.json`。不能把“已导出 ONNX”当作“已解决 20cm 稳定性”。新版服务器监督脚本已改为以 ONNX 进行未来检查点验收，此轮已完成的 TorchScript 报告保持原样。

本地最终对照（各高度 48 次，正常摩擦/PD、0.6m/s）：

| 模型/后端 | 15cm 成功 | 20cm 成功 |
| --- | --- | --- |
| v1 TorchScript | 40/48 | 7/48 |
| v1 ONNX | 37/48 | 3/48 |
| v2 4000 TorchScript | 38/48 | 1/48 |
| v2 4000 ONNX | 32/48 | 0/48 |
| v2 5000 ONNX | 35/48 | 0/48 |

本地与服务器、ONNX 与 TorchScript 的闭环通过率有差异；虽同输入动作误差很小，但接触/碰撞系统会累积数值扰动，不能声称两种格式整段轨迹等同。无论后端，这轮 v2 未改善高台阶稳定性，不能替代旧策略作为已验收模型。


## 可控制的浏览器 GUI

接入 [uwvwko-zzz/mujoco-gui](https://github.com/uwvwko-zzz/mujoco-gui) 的 `runtime_control` 2.1.0，使用 10f 专用 `TenFAdapter` 构建完整 HIM 观测。当前 gym 环境已经安装依赖。其他环境可执行 `python -m pip install 'mujoco-runtime-control @ git+https://github.com/uwvwko-zzz/mujoco-gui.git'`。

从仓库根目录启动（默认自动打开浏览器、平地、持续运行）：

```bash
python mujoco/ten_f/sim2sim.py --gui --onnx=mujoco/ten_f/policies/v2/policy_5000.onnx
```

也可直接使用专用入口：

```bash
python mujoco/ten_f/play_gui.py --onnx=mujoco/ten_f/policies/v2/policy_5000.onnx --map=stairs_10cm
```

浏览器地址默认 `http://127.0.0.1:8765`，可用 `--gui-port=8766` 换端口。`--no-open-browser` 仅启动服务，手动打开地址。

| 操作 | 控制 |
| --- | --- |
| 按住 W / S | 前进 / 后退 |
| 按住 A / D | 左 / 右横移 |
| 按住 Q / E | 左 / 右转向 |
| 松开方向键 | 速度命令归零 |
| T / 重置按钮 | 回到出生点，清空动作和观测历史 |
| X / 停止按钮 | 停止运动命令，保持速度滑块档位 |
| P / 暂停按钮 | 暂停或继续仿真 |
| 鼠标左拖 / 右拖 / 滚轮 | 旋转 / 平移 / 缩放相机 |

地图下拉框可选平地、5/10/15/20cm 九级楼梯、竞速赛道、坡道、崎岖地形；切换会自动重置机器人。支持 `--custom-map=/path/terrain.xml --map=custom` 接入参考项目编辑器导出的 terrain-only MJCF。

面板可实时修改速度档位、高度、Kp/Kd、力矩、电机强度/延迟、质量、摩擦、重力，支持随机化和随机推力。默认保留原始 PD 80/2、动作幅度 .35、5ms 物理步长、20ms 控制周期、髋/大腿 120Nm 与小腿 240Nm。手动转向使用 yaw 速度命令，不会被固定 heading=0 抵消。

GUI 控制命令已接通，但模型的训练数据以前进为主，后退/横移/大角度转向以及 20cm 楼梯的行为仍受策略能力限制；图形界面运行并不代表这些动作已通过训练验收。按停止键是速度命令归零，机器人惯性不会瞬间消失。

验证：`python mujoco/ten_f/test_gui.py`，覆盖六个方向的浏览器 HTTP 按键进入策略、停止保留速度档位、暂停、重置/历史清空、地图碰撞开关以及原始力矩限制；已检查真实 JPEG 仿真画面。


## 全程 RL 控制与速度优化（2026-10-11）

按用户要求，零命令、运动、松键停止都持续执行完整 HIM ONNX 策略；GUI 没有默认站姿切换、动作归零/混合或支撑力补偿。底层保留训练时的动作到关节目标映射和 PD：`target=default_angles+0.35*action`，PD 80/2，物理 dt=5ms、控制周期20ms，原始关节力矩上限。重置仅恢复初始状态与历史，随后第一个控制周期立即由 RL 输出动作。

v1/v2 楼梯训练未采样零前进命令，`stand_still` 奖励关闭，因此零命令下策略未学会保持 default；该行为需要训练修正。之前默认姿态支撑补偿的 0.02° 结果不属于 RL 模型能力，相关控制代码已经移除。

速度默认档位 1.0m/s，可调上限 1.2m/s。v2 平地三个初始状态各测12秒，实际速度约：0.8命令→0.77m/s，1.0→0.94m/s，1.2→1.13m/s，九次测试未跌倒。这些平地结果不能代表高台阶能力。

保留 640×360/20fps 渲染与按绝对时间截止点调度，预热后仿真倍率约1.00。面板显示 RL 控制、命令/实际速度与仿真倍率。

```bash
python mujoco/ten_f/sim2sim.py --gui --onnx=mujoco/ten_f/policies/v2/policy_5000.onnx --no-open-browser
```

`python mujoco/ten_f/test_gui.py` 覆盖零命令→行走→停止→转向的完整网络推理与动作/力矩一致性，以及按键、地图切换、重置、暂停。
