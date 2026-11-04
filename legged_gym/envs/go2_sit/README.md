# Go2 sit 任务（原 go2_stand）

目前只完成目录和任务名迁移。`go2_sit` 与原 `go2_stand` 使用相同的双足站立
姿态、参考轨迹、奖励和 56 维观测；它尚未训练“坐下”动作。

任务实现集中在这个目录：`go2_sit.py` 和 `go2_sit_config.py` 定义往返任务；
`biped_base.py` 和 `biped_base_config.py` 是它用到的双足基础类和配置。
迁移到另一份本项目框架时，复制整个 `go2_sit/` 目录，并在目标仓库的
`legged_gym/envs/__init__.py` 注册 `go2_sit`。训练入口是本目录的 `train.py`，
根目录 `train.py` 还需将 `go2_sit` 分发到这里。目标框架须保留兼容的
`go2/`、`base/` 环境实现、`rl/Backflip` runner 和 Go2 URDF/mesh 资源。
历史名称 `go2_biped_cycle` 和静态任务 `go2_biped_stand` 仍可用，
但两者的实现也已集中到本目录。`go2_stand` 现在指向独立的 196 维后足站立与行走任务。

`go2_sit` 使用这套四足、双足往返任务。训练时多数 episode 从四足站姿开始，少数从双足保持阶段开始，以练习回落；播放始终从四足站姿开始。训练会随机等待四足指令 0.5–4 秒，并随机保持双足 2–12 秒；保持期间相位停在与演示脚本相同的值。仿真 episode 最长 22 秒。以下是参考动作相位：

| 参考相位 | 目标 |
| --- | --- |
| 0–0.5 s | 四足默认站姿 |
| 0.5–2.0 s | 平滑起身到后腿双足姿态 |
| 2.0–4.0 s | 后腿双足保持 |
| 4.0–5.5 s | 平滑回到四足默认站姿 |
| 5.5–7.0 s | 四足保持与恢复高度，奖励关节角接近 default |

actor 的 56 维观测由原双足站立任务的 42 维本体观测（关节位置改为相对当前参考角度），加 12 维参考关节角偏移、1 维双足目标权重和 1 维相位组成。动作始终是参考关节角上的 12 维残差，`q_target = q_reference + 0.25 * action`，包括四足待命和回落后的保持阶段。训练奖励在这两个阶段加强对 default 关节角的追踪。起身阶段有一段短暂的前腿支撑和后腿推起参考。PhysX 使用位置驱动和 `Kp=40, Kd=1`，并保留 URDF effort 限值；没有使用后空翻的动态力矩剪裁。

建议用已验证能持续双足站立的 `go2_stand_v2` actor 初始化，再训练新增的随机保持时间和域随机化：

```bash
CUDA_VISIBLE_DEVICES=0 python train.py \
  --task=go2_sit --algo=PPO --num_envs=4096 \
  --max_iterations=1500 --output_name=go2_sit_v1 \
  --checkpoint_model=outputs/go2_stand_v2/stage1_nn/model_5000.pt \
  --headless
```

训练每 100 轮保存一次检查点。约 500–1000 轮开始检查长期双足保持和完整往返，按仿真验证选检查点，不要仅看平均回报或使用最后一轮。带 `--resume` 时，`--checkpoint_model` 必须指向本任务的 checkpoint。播放训练好的模型，按空格在四足和双足之间切换：

```bash
python legged_gym/scripts/go2/play_biped_stand.py \
  --model=outputs/go2_sit_v1/stage1_nn/model_1000.pt
```

现有 `go2_biped_stand` checkpoint 的 42 维输入与新任务的 56 维输入不同，不能直接传给播放脚本。
上述播放命令中的 `model_1000.pt` 仅作路径示例，请换成完成验证的检查点。`go2_stand_v3/model_5000.pt` 的训练回报已经收敛，但 MuJoCo 中长时间保持双足会跌倒，不适合按最终轮数直接选用。
