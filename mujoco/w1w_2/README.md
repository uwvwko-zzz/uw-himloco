# W1W_2 MuJoCo GUI

在项目根目录启动：

```bash
bash mujoco/w1w_2/start_gui.sh
```

默认打开浏览器面板，使用 `logs/w1w_2_rough/terrain_good/policy_10000.onnx`。浏览器地址通常是 `http://127.0.0.1:8765/`；如果端口被占用，实际地址以终端显示为准。支持地图切换、键盘控制及运行时调参。

也可以在已安装依赖的 `gym` 环境中直接运行（兼容 Python 3.8 和 MuJoCo 3.2）：

```bash
cd mujoco
python w1w_2/play_gui.py --onnx ../logs/w1w_2_rough/terrain_good/policy_10000.onnx
```

训练模型的控制参数：12 个腿关节 `Kp=80, Kd=2`；4 个轮关节速度环 `Kp=1.5`；腿部动作倍率 `0.25`，轮速动作倍率 `1.5`。页面中的各关节默认增益与模型训练配置一致。旧 W1W GUI 有不同的逐关节默认增益，两个播放器的面板参数快照也各自保存。

```bash
# 从楼梯地图开始、指定端口
bash mujoco/w1w_2/start_gui.sh --map stairs --gui-port 8768

# 不自动打开浏览器
bash mujoco/w1w_2/start_gui.sh --no-open-browser

# 无窗口运行检查
bash mujoco/w1w_2/start_gui.sh --headless --duration 3

# 使用其他兼容 348 输入、16 输出的 ONNX
bash mujoco/w1w_2/start_gui.sh --onnx /path/to/model.onnx

# 自定义 Python，要求已安装 mujoco、onnxruntime、numpy 等依赖
W1W2_PYTHON=/path/to/python bash mujoco/w1w_2/start_gui.sh
```

播放器从 `resources/robots/w1w_urdf1` 的 URDF 构建 MuJoCo 机器人，复用项目公共 GUI 组件；生成的场景 XML 默认放在系统临时目录并在退出时清理。面板中手动保存参数时，参数文件写入用户配置目录 `~/.config/himloco/w1w_2/`。仿真地图、接触参数与 Isaac Gym 的训练环境并非完全相同。该脚本不会修改旧 W1W 播放器的参数或预设文件。
