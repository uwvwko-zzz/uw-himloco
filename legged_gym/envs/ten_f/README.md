# 10f 训练接入

任务名：`10f`；实验目录：`logs/10f_rough`。

在已配置 Isaac Gym、PyTorch 和本项目依赖的环境中运行：

```bash
python legged_gym/scripts/train.py --task=10f --headless
```

先做小规模训练检查：

```bash
python legged_gym/scripts/train.py --task=10f --headless --num_envs=64 --max_iterations=2
```

训练完成后，指定实际权重路径播放（高度单位为米）：

```bash
python legged_gym/scripts/play.py --task=10f --model /absolute/path/model_100.pt --height 0.38
```

配置文件为 `ten_f_config.py`。采用 12 个动作、46 维单步观测、6 帧历史和 187 点高度扫描；默认平地训练，高度命令范围 0.34–0.42 m。默认关节姿态按原模型轴方向设置，保留原导出拼写 `RL_htigh_joint`。PD 参数 80/2 是初始训练参数，需结合训练表现调整。主要域随机化和推扰先关闭，稳定后可在本配置中开启。

训练使用 `resources/robots/10f/urdf/10f_collision.urdf`，原始 `10f.urdf` 保留：

采用 Go2 的局部接触体方式，不再使用整个 STL 包围盒：

| 部位 | 碰撞体尺寸（m） | 局部中心（m） |
| --- | --- | --- |
| 机身 | 盒体 0.36 × 0.18 × 0.12 | (0, 0, 0.005) |
| 髋部 | 圆柱半径 0.055、长 0.04，轴沿 Y | 前腿 (-0.009, 0, 0)，后腿 (0.009, 0, 0) |
| 大腿 | 盒体 0.055 × 0.035 × 0.16 | (-0.025, 0, -0.13) |
| 小腿 | 圆柱半径 0.014、长 0.225，轴沿 Z | (-0.005, 0, -0.13) |
| 足端 | 球体半径 0.0265 | (0, 0, 0) |

共 17 个碰撞体，无碰撞网格。禁止将圆柱自动转成胶囊，避免增加端部长度。视觉继续使用原始 STL；质量、惯量、关节原点、轴方向和限位保持原始数据。固定足端不合并，保证足端观测正确。

这些尺寸近似主要接触区域，并非完整外壳包络。大腿盒体体积约为上一版的 7.7%，小腿约为上一版的 13.3%；足端尺寸保持原样。仍需在 GPU 环境下观察落地及障碍物接触效果。

验证：配置和 XML 检查通过；Isaac Gym CPU 加载确认 12 自由度、17 刚体、4 足端和 17 碰撞体。当前 NVIDIA 驱动不可用，未运行 GPU 训练。

## ten_f 专用运行修复

`TenFRobot` 仅用于 `10f`，修复重置随机化配置、电机强度系数、观测噪声和绊脚奖励名称；详见 `CHECKS.md`。现有 `--task=10f` 命令无需改变。

CPU 回归检查：

```bash
python legged_gym/envs/ten_f/tests/test_runtime.py
```
