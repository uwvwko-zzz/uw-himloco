# MuJoCo Runtime Control 2.1

面向机器人 MuJoCo 仿真的浏览器控制、地形编辑和 sim-to-sim 辅助工具。

项目提供可视化地图编辑器、实时仿真面板、参数化障碍、URDF 转 MJCF、地图合并以及可复用的机器人适配接口。默认附带一个可独立运行的 Dog + ONNX 演示，不依赖 HIMLoco 工程。

## 功能

障碍批量编辑支持 Shift / Ctrl 点击多选、Shift 拖动空白区域框选（按对象中心）、整体拖动、深拷贝复制和批量删除。支持世界坐标下的左 / 右 / 上 / 下边缘对齐、X / Y 中心对齐。网格吸附支持配置间距，作用于新建障碍、整体拖动和“吸附选中”按钮；整体拖动保留相对间距，对齐操作不额外吸附。快捷键：Ctrl+A 全选、Ctrl+D 复制、Esc 取消、Delete 删除。

地图右侧可切换“障碍 / 出生点 / 路线”编辑模式。出生点支持点击、拖动以及高度和朝向输入；路线支持添加、拖动、修改高度、排序与删除。路线和出生点保存在 `scene.json`，Dog 预览会读取出生点。路线目前是参考路径，不自动控制机器人。

出生朝向支持圆盘点击 / 拖动选择，右为 +X（0°）、上为 +Y（90°），也可输入角度。默认开启自动表面高度检测：出生 Z = 当前位置实际地形 / 障碍顶面 + 机身离表面高度（默认 0.45 m）；关闭后可手动设置绝对 Z。自动抬高不保证足端支撑和动态障碍安全，仍需预览检查。

自定义障碍通过 `register_obstacle(kind, label, builder, defaults, parameters)` 注册。`builder(worldbody, obstacle, index)` 添加 MJCF 元素；参数描述格式为 `[中文名称, 单位, 最小值, 最大值, 步长]`。插件只从用户明确指定的可信 Python 模块加载，不从地图文件执行代码。加载含自定义障碍的地图时，需要启动时再次加载对应插件。

```bash
PYTHONPATH="$PWD/eg${PYTHONPATH:+:$PYTHONPATH}" ./start_editor.sh --obstacle-plugin custom_obstacles
```

示例插件位于 `eg/custom_obstacles.py`，加载后左侧会增加“圆柱台”。

- 插件式障碍注册；路线点添加、拖动、排序、删除；出生位置与朝向编辑（用于 Dog 预览）。


- 在浏览器中创建、保存、载入、修改和删除地形；
- 平地、斜坡、楼梯、噪声地形和 16 种参数化障碍；
- MuJoCo 浏览器画面、鼠标旋转/平移/缩放和多档画质；
- 实时调整速度命令、Kp/Kd、力矩、摩擦、重力、电机延迟和随机推力；
- 实时曲线监控机身高度、线速度、角速度和最大控制量，支持暂停、清空和自定义指标；
- 使用内置 Dog + ONNX 直接验证编辑后的地图；
- URDF 转 MuJoCo MJCF，支持相对 mesh、ROS `package://` 和 DAE 自动转 OBJ；
- 可复用的 `RobotAdapter`、`PositionPDAdapter` 和 `RuntimeScene` 接口。

## 界面预览

### 地图编辑器

![MuJoCo 可视化地图编辑器](assert/createmap.png)

### MuJoCo 验证与实时调参

![Dog MuJoCo 验证与实时调参](assert/mujoco.png)

### URDF 转 MJCF

![URDF 转 MuJoCo MJCF](assert/urdf2xml.png)

## 环境要求

- Python 3.8+
- Linux 推荐安装 `zenity`，用于图形化选择文件；
- 原生 MuJoCo viewer 需要可用的 OpenGL/桌面环境。

Python 依赖会自动安装：MuJoCo、NumPy、Pillow、ONNX Runtime 和 PyYAML。

## 安装

```bash
git clone https://github.com/uwvwko-zzz/mujoco-gui.git
cd mujoco-gui
python -m pip install -e .
```

Linux 全局键盘监听是可选功能：

```bash
python -m pip install -e ".[keyboard]"
```

也可以安装构建好的 wheel：

```bash
python -m pip install mujoco_runtime_control-2.1.0-py3-none-any.whl
```

## 快速开始

### 机器人模型工作台

```bash
./start_model_workbench.sh
# 或指定模型
./start_model_workbench.sh --xml /path/to/robot.xml
# 也可直接加载 URDF
./start_model_workbench.sh --model /path/to/robot.urdf
# 安装后也可使用
mujoco-model-workbench
```

默认地址为 `http://127.0.0.1:8775/`。点击“选择 XML”加载 MJCF，左侧查看连杆层级、关节、几何和执行器；点击三维画面可选中并高亮连杆。右侧修改局部位置、四元数、质量、主惯量、关节范围与阻尼、几何尺寸与摩擦、碰撞位掩码、执行器范围与传动比。自由 / 球关节暂只读，mesh / hfield 尺寸不直接编辑。

工作台文件选择支持 XML / URDF。选择 URDF 后自动使用项目转换器生成 MJCF 并加载，原 URDF 不修改；转换中间文件和 DAE 转换资源保存在启动目录下的 `generated/workbench_imports/` 独立子目录中，避免覆盖同名文件。编辑结果仍另存为 XML，不反写 URDF。若复杂 ROS package 路径需要手动映射，可先使用 URDF 转换器配置后，再加载生成的 XML。

工作台为静态模型检查模式，不运行策略和物理步进。鼠标左键旋转、右键平移、滚轮缩放。每次应用先编译验证，失败不改变当前模型；成功后重置初始姿态。保存默认建议 `原名_edited.xml`，覆盖已有文件需显式确认。保存的是展开 include 的规范 MJCF，引用原 mesh / texture 的绝对资源目录，不复制资源，因此不应直接作为可移植资源包分发。

预览采用连续 MJPEG 视频流，支持流畅（960×720 / JPEG 88）、高清（默认，1440×1080 / JPEG 95）、超清（1920×1440 / JPEG 97），目标 60 FPS，界面显示实际服务端渲染帧率。实际帧率取决于网格复杂度、GPU 和画质档位，浏览器接收帧率可能更低。

左侧为每个旋转 / 移动关节提供姿态滑块，显示上下限和当前值（旋转显示 rad / 度，移动显示 m）。拖动实时改变静态预览姿态，不修改关节限位、不保存为模型默认姿态；可一键恢复初始姿态。无限位旋转关节默认预览 ±π，移动关节默认 ±1 m，界面明确标注为预览范围。自由 / 球关节暂只读。

文件选择需要 `zenity`。若本机 OpenGL 渲染失败，可尝试 `MUJOCO_GL=egl ./start_model_workbench.sh`。可使用 `MUJOCO_GUI_PYTHON=/path/to/python` 指定 Python。

启动地图编辑器：

```bash
./start_editor.sh
```

或使用安装后的命令：

```bash
mujoco-scene-editor --output generated/visual_course
```

默认地址为 <http://127.0.0.1:8765/>。点击“用演示机器人在 MuJoCo 展示”会使用包内 Dog、ONNX 策略和当前地图启动浏览器仿真。

启动 URDF 图形化转换器：

```bash
./start_urdf_converter.sh
```

或：

```bash
mujoco-urdf-converter-gui
```

默认地址为 <http://127.0.0.1:8770/>。

## 命令行工具

```bash
# 地图编辑器
mujoco-scene-editor --output generated/visual_course

# URDF 转 MJCF，并用 MuJoCo 编译验证
mujoco-urdf-to-mjcf robot.urdf robot.xml

# 带 ROS package 和 mesh 目录
mujoco-urdf-to-mjcf robot.urdf robot.xml \
  --mesh-dir ./meshes \
  --package-dir my_robot=/path/to/my_robot

# 查看已有 MJCF
mujoco-mjcf-viewer robot.xml
```

转换器支持 `fixed`、`revolute`、`continuous` 和 `prismatic` 关节。DAE 网格会自动转换到输出目录下的 `mujoco_meshes/*.obj`，生成的 XML 使用相对路径。

ASCII STL 和超过 MuJoCo STL 读取上限（200,000 面）的二进制 STL 也会自动转换为 OBJ，保留三角面，不修改原网格、不自动简化。首次导入大型模型耗时更长；转换同时适用于模型工作台和 URDF 转换器。

## Python 接入

```python
from runtime_control import (
    PositionPDAdapter,
    RuntimeScene,
    bundled_map_specs,
    make_runtime_config,
)
```

使用内置地图：

```python
from runtime_control import bundled_map_specs

maps = bundled_map_specs(("race_track", "stairs", "google_barkour"))
```

生成地形：

```python
from runtime_control import ObstacleSpec, SceneSpec, TerrainSpec, scene_map_spec

scene = SceneSpec(
    name="rough_course",
    terrain=TerrainSpec(kind="noise", seed=42, length=12, width=8),
    obstacles=[
        ObstacleSpec("stairs", x=2.0, params={"count": 6, "rise": 0.12}),
        ObstacleSpec("narrow_bridge", x=5.0, params={"length": 3.0}),
    ],
)
terrain = scene_map_spec(scene, "generated/rough_course")
```

机器人策略中的观测构造、关节顺序、动作缩放和控制频率由机器人项目负责；`runtime_control` 负责场景、界面、地图切换、相机和运行时参数，因此不会反向依赖具体训练框架。

## 项目结构

```text
src/runtime_control/
├── adapter.py              # 通用机器人接口
├── position_pd_adapter.py  # 位置 PD 适配器
├── runtime.py              # 运行时控制
├── session.py              # MuJoCo 场景生命周期
├── scene_builder.py        # 地形与障碍生成
├── scene_editor.py         # 浏览器地图编辑器
├── urdf_converter.py       # URDF/DAE 转换
├── urdf_gui.py             # URDF 图形界面
├── maps/                   # 随 wheel 安装的地图
└── demo/                   # 随 wheel 安装的 Dog 演示
```

## 开发与测试

```bash
python -m pip install -e ".[test,keyboard]"
python -m unittest discover -s tests -v
```

构建 wheel：

```bash
python -m pip wheel . --no-deps -w dist
```

生成文件默认保存在项目自己的 `generated/`，该目录不会提交到 Git。

## 致谢

本项目的早期设计参考了 [ArenaX](https://github.com/Lain-Ego0/ArenaX) 的 MuJoCo 地形编辑与机器人策略验证流程。感谢 ArenaX 项目提供的思路与开源实践，感谢lain。

## 第三方资源

Google Barkour 地图资源的原始 Apache-2.0 许可保存在 `src/runtime_control/maps/BARKOUR_LICENSE.txt`。


### 整体倍率与逐电机增益调节

位置 Kp/Kd 整体滑块显示倍率，默认 1。旁边的“展开电机调节”打开弹窗，展示所有位置控制电机的基础 Kp/Kd 滑块及乘倍率后的实际值。各电机独立调节。速度控制电机只展示速度环 Kp，Kd 标为不适用；其共享速度增益（如有）也按倍率显示。

实际位置增益 = 各电机基础增益 × 位置整体倍率。电机强度和力矩限幅继续独立生效。逐电机参数包含在“保存参数”“读取参数”“恢复标称”中。展开和关闭窗口不会修改任何控制值。

`PositionPDAdapter` 已接入逐电机控制。自定义适配器通过 `runtime_control.pd_gains.make_pd_gain_profile(joint_names, kp, kd, kp_reference, kd_reference)` 创建描述，并在 `compute_control` 中使用 `resolve_pd_gains(profile, runtime_state)` 取得实际数组。通过 `pd_gain_profile` 属性把描述交给 `RuntimeScene`；直接使用 `RuntimeControl` 时设置 `config["runtime_ui"]["pd_gains"]`。

混合控制机器人只将位置关节传入上述函数，速度关节逐个加入 `profile["velocity_gains"]`，例如 `dict(label="fl_foot_joint", kp=1.5, state_key="wheel_velocity_kp")`；固定参考速度增益可省略 `state_key`。使用 `resolve_velocity_gains(profile, runtime_state)` 取得速度环实际 Kp。此接口保留旧的全局参考值状态键用于兼容参数文件，面板将其换算成倍率。
