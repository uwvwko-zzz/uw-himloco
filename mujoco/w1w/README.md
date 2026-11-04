# W1W MuJoCo GUI

在项目根目录启动：

```bash
bash mujoco/w1w/start_gui.sh
```

默认加载 `logs/w1w_rough/terrain_good_1/model_4500.onnx`。面板支持地图切换、键盘控制和运行时调参。运行时根据终端提示打开浏览器地址；端口被占用时会自动选择空闲端口。

```bash
# 更换 ONNX 模型
bash mujoco/w1w/start_gui.sh --onnx /path/to/model.onnx

# 楼梯地图和指定浏览器端口
bash mujoco/w1w/start_gui.sh --map stairs --gui-port 8768

# 无窗口检查
bash mujoco/w1w/start_gui.sh --headless --duration 3

# 打开地图编辑器
bash mujoco/w1w/start_editor.sh
```

腿部默认控制增益为髋/大腿 `Kp=60, Kd=2`、小腿 `Kp=80, Kd=2.5`，轮子速度环 `Kp=1.5`。这与 `w1w_2` 的 12 个腿关节 `Kp=80, Kd=2` 不同。运行时面板可单独调节各关节，参数预设保存于用户配置目录 `~/.config/himloco/w1w/runtime_preset.json`。

`play_gui.py` 包含 W1W 策略接口、控制与 GUI；`w1w.xml` 是该播放器使用的机器人模型。GUI 地图和控件来自公共的 `mujoco-gui` 工具包。旧的独立复杂地形播放器已移除，可以使用 GUI 地图或地图编辑器。
