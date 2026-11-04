"""Train the four-feet / two-feet / four-feet task."""

import os

import torch

from legged_gym import LEGGED_GYM_ROOT_DIR
from legged_gym.envs.go2_sit import (
    Go2BipedCycleCfg, Go2BipedCycleCfgPPO,
    Go2BipedStandCfg, Go2BipedStandCfgPPO,
)
from legged_gym.utils import task_registry
from legged_gym.utils.helpers import class_to_dict
from rl.Backflip import BackflipRunner


def _initialize_actor(runner, path):
    """Copy a compatible Go2 actor into the phase-conditioned network."""
    checkpoint = torch.load(path, map_location=runner.device)
    source = checkpoint["model_state_dict"]
    target = runner.actor_critic.state_dict()
    for name in target:
        if name.startswith("critic.") or name == "std":
            continue
        if name not in source:
            continue
        old, new = source[name], target[name]
        if old.shape == new.shape:
            new.copy_(old)
        elif name == "actor.0.weight" and old.shape[0] == new.shape[0]:
            new.zero_()
            new[:, :old.shape[1]] = old
        else:
            raise ValueError(f"Source checkpoint has incompatible {name}: {old.shape}")
    runner.actor_critic.load_state_dict(target)
    print(f"Initialized cycle actor from: {path}")


def train(args):
    if args.algo.lower() != "ppo":
        raise ValueError("go2_sit supports --algo=PPO only")
    env_cfg = Go2BipedCycleCfg()
    env_cfg.motion.random_hold_training = True
    train_cfg = Go2BipedCycleCfgPPO()
    if args.seed is not None:
        train_cfg.seed = args.seed
    env_cfg.seed = train_cfg.seed
    if args.max_iterations is not None:
        train_cfg.runner.max_iterations = args.max_iterations
    env, _ = task_registry.make_env(args.task, args=args, env_cfg=env_cfg)
    output_name = "go2_sit_run" if args.output_name == "debug" else args.output_name
    log_dir = os.path.join(LEGGED_GYM_ROOT_DIR, "outputs", output_name)
    runner = BackflipRunner(env, class_to_dict(train_cfg), log_dir, device=args.rl_device)
    if args.resume:
        if not args.checkpoint_model:
            raise ValueError("--resume requires --checkpoint_model=cycle_checkpoint.pt")
        runner.load(args.checkpoint_model, load_optimizer=True)
    elif args.checkpoint_model:
        _initialize_actor(runner, args.checkpoint_model)
    runner.learn(train_cfg.runner.max_iterations, init_at_random_ep_len=False)


def train_static(args):
    """Keep the older 42-observation static task available for old runs."""
    if args.algo.lower() != "ppo":
        raise ValueError("go2_biped_stand supports --algo=PPO only")
    env_cfg = Go2BipedStandCfg()
    train_cfg = Go2BipedStandCfgPPO()
    if args.seed is not None:
        train_cfg.seed = args.seed
    env_cfg.seed = train_cfg.seed
    if args.max_iterations is not None:
        train_cfg.runner.max_iterations = args.max_iterations
    env, _ = task_registry.make_env(args.task, args=args, env_cfg=env_cfg)
    output_name = (
        "go2_biped_stand_run" if args.output_name == "debug" else args.output_name
    )
    log_dir = os.path.join(LEGGED_GYM_ROOT_DIR, "outputs", output_name)
    runner = BackflipRunner(env, class_to_dict(train_cfg), log_dir, device=args.rl_device)
    if args.resume:
        if not args.checkpoint_model:
            raise ValueError("--resume requires --checkpoint_model=/path/to/model.pt")
        runner.load(args.checkpoint_model, load_optimizer=True)
    runner.learn(train_cfg.runner.max_iterations, init_at_random_ep_len=False)
