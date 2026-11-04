#!/usr/bin/env python3
"""Train or fine-tune the deployment-oriented Go2 front-flip policy."""

import os
import sys


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "..", "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import isaacgym  # noqa: F401,E402

from legged_gym import LEGGED_GYM_ROOT_DIR  # noqa: E402
from legged_gym.envs.go2_frontflip import (  # noqa: E402
    Go2Frontflip,
    Go2FrontflipCfg,
    Go2FrontflipCfgPPO,
)
from legged_gym.utils import get_args, task_registry  # noqa: E402
from legged_gym.utils.helpers import class_to_dict  # noqa: E402
from rl.Backflip import BackflipRunner  # noqa: E402


SUPPORTED_ALGORITHMS = {"ppo", "frontflip"}


def train(args):
    if args.algo.lower() not in SUPPORTED_ALGORITHMS:
        raise ValueError("Go2 frontflip supports --algo=PPO only")

    args.task = "go2_frontflip"
    env_cfg = Go2FrontflipCfg()
    train_cfg = Go2FrontflipCfgPPO()
    if args.seed is not None:
        train_cfg.seed = args.seed
    env_cfg.seed = train_cfg.seed
    if args.max_iterations is not None:
        train_cfg.runner.max_iterations = args.max_iterations

    task_registry.register(
        "go2_frontflip", Go2Frontflip, env_cfg, train_cfg
    )
    env, _ = task_registry.make_env(
        "go2_frontflip", args=args, env_cfg=env_cfg
    )
    log_dir = os.path.join(
        LEGGED_GYM_ROOT_DIR, "outputs", args.output_name
    )
    runner = BackflipRunner(
        env, class_to_dict(train_cfg), log_dir, device=args.rl_device
    )
    if args.resume:
        if not args.checkpoint_model:
            raise ValueError(
                "--resume requires --checkpoint_model=/path/to/model.pt"
            )
        runner.load(args.checkpoint_model, load_optimizer=True)
    runner.learn(
        train_cfg.runner.max_iterations,
        init_at_random_ep_len=not args.resume,
    )


def main():
    train(get_args())


if __name__ == "__main__":
    main()
