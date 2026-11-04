# DS006 MuJoCo sim2sim

默认使用：

- 策略：`logs/ds_rough/Aug27_00-52-43_/model_4500.onnx`
- 模型：`resources/robots/ds/ds006/urdf/ds006.xml`
- 配置：`mujoco/ds/config/ds.yaml`

在 `himloco_gym` 根目录运行：

```bash
./mujoco/ds/start_sim2sim.sh
```

默认前进速度为 `0.3 m/s`。也可以直接指定命令和持续时间：

```bash
./mujoco/ds/start_sim2sim.sh --vx 0.5 --vy 0 --wz 0 --height 0.25 --duration 60
```

窗口按键：`W/S` 调整前后速度，`A/D` 调整横向速度，`Q/E` 调整转向，`X` 停止，`R` 重置，`[` / `]` 调整高度。鼠标可直接拖动 MuJoCo 视角。

自动、无窗口验证：

```bash
./mujoco/ds/start_sim2sim.sh --headless --no-realtime --duration 20 --vx 0.5
```

如果未激活正确的 Conda 环境，可以显式指定 Python：

```bash
PYTHON_BIN=/home/uwvwko/miniconda3/envs/gym/bin/python ./mujoco/ds/start_sim2sim.sh
```

程序启动时会检查 ONNX 输入输出维度、XML 自由度、关节名称及执行器顺序。Isaac Gym 与 MuJoCo 的关节顺序不同，脚本会按关节名自动映射。
