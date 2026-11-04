# W1W_2：楼梯落脚课程

`w1w_2` 整合自 2026-10-18 的 W1W landed stair course 实验。它有独立的机器人环境、地形生成器和任务配置；`w1w` 继续使用原有实现。

训练目标包含楼梯踏阶落脚、受支撑的完整阶梯进度和停滞惩罚。楼梯课程为 7 个等级，台阶高度 5–20 cm；默认 4096 个并行环境、每环境每轮采样 24 步、10000 轮。机器人资产与原 W1W 共用。

```bash
# 项目根目录，从零训练
python legged_gym/scripts/train.py --task=w1w_2 --headless

# 小规模运行检查
python legged_gym/scripts/train.py --task=w1w_2 --headless \
  --num_envs=32 --max_iterations=1 --run_name=smoke

# 播放自己的训练 checkpoint
python legged_gym/scripts/play.py --task=w1w_2 \
  --model logs/w1w_2_rough/YOUR_RUN/model_XXXX.pt --height 0.45
```

训练结果写入 `logs/w1w_2_rough/`。默认10000轮与历史运行时命令相同；通过 `--max_iterations` 可覆盖。

迁移时沿用实验的 W1W 配置和代码，地形文件独立保存在本目录；基础环境文件与现有框架相同，因此复用原文件。任务名与日志目录调整为 `w1w_2`、`w1w_2_rough`。历史参考模型、训练配置快照及来源记录在 `logs/w1w_2_rough/terrain_good/`；原实验完整快照仍在本机 `legged_gym/envs/w1w/other/w1w_landed_stairs_20261018/`，被 Git 忽略。

训练算法继续使用项目所安装的 HIMLoco `rsl_rl`。与实验快照自带的算法库相比，当前安装版本的 `him_on_policy_runner.py` 在训练轮次记录和续训计数上有差异；单独从零训练使用相同的策略、PPO 算法和环境，但无法声称两次训练逐位一致。

新训练的配置快照会记录在对应日志目录的 `config_snapshot/`。当前已通过 32 环境、1 轮 GPU 训练的接入检查，该检查不代表课程训练已收敛。
