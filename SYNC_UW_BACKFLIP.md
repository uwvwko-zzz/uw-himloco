# uw-backflip 同步

源：`zhou@192.168.31.188:/home/zhou/robot_data/uwvwko/uw-backflip`。

服务器的 `legged_gym`、`rl`、`resources`、`assets`、根目录 `train.py` 和 `go2_stand_control.py` 已复制到本地。源文件校验记录见 `uw_backflip_sync_manifest.json`。旧任务文件保留，但只注册服务器的 11 个任务以及本地 `10f`。

`10f` 保留原环境与 PPO 参数、机器人资源、实现和训练器。原来的基础环境、地形和工具保存为 `legged_gym/ten_f_compat`；10f 配置、实现及入口仅调整导入路径。全局注册额外接入 10f，并将其环境创建与训练器调用交回旧框架。

训练服务器任务使用 `python train.py --task=dog --headless` 等服务器命令；`legged_gym/scripts/train.py` 的非 10f 任务也转交该入口。前空翻专用入口为 `python -m legged_gym.envs.go2_frontflip.train`。10f 继续使用 `python legged_gym/scripts/ten_f/train.py --headless`。

同步前备份：`/home/uwvwko/10f_sync_backups/before_uw_backflip_20261102_105325/`。其中 `local_code.tar.gz` 为原代码，`overwritten_files.tar.gz` 包含所有被服务器文件替换的原文件（包括资源）。
