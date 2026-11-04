"""Task-specific training entry; also dispatched by the repository train.py."""
import json
import os
import torch
from legged_gym import LEGGED_GYM_ROOT_DIR
from legged_gym.utils import task_registry
from legged_gym.utils.helpers import class_to_dict
from rl.Stand import StandRunner
from rl.Stand.config_utils import restore_stand_environment
from .go2_stand_config import (Go2StandCfg, Go2StandBalanceCfg, Go2StandTrackCfg,
                              Go2StandCycleCfg, Go2StandStaticCycleCfg, Go2StandCfgPPO)


CONFIGS = {"go2_stand": Go2StandStaticCycleCfg, "go2_stand_balance": Go2StandBalanceCfg,
           "go2_stand_track": Go2StandTrackCfg,
           "go2_stand_cycle": Go2StandCycleCfg}


def train(args):
    if args.algo.lower() != "ppo":
        raise ValueError("Go2 stand uses --algo=PPO")
    env_cfg = CONFIGS[args.task]()
    train_cfg = Go2StandCfgPPO()
    if env_cfg.curriculum.enabled:
        train_cfg.policy.init_noise_std = 0.3
        train_cfg.policy.zero_init_actor_output = True
    if args.seed is not None:
        train_cfg.seed = args.seed
    env_cfg.seed = train_cfg.seed
    if args.max_iterations is not None:
        train_cfg.runner.max_iterations = args.max_iterations
    checkpoint = None
    if args.resume and not args.checkpoint_model:
        raise ValueError("--resume requires --checkpoint_model")
    if args.checkpoint_model:
        checkpoint = torch.load(args.checkpoint_model, map_location="cpu")
        if "stand_config" not in checkpoint:
            raise ValueError("Expected a new go2_stand checkpoint; sit/reference checkpoints are incompatible")
        if args.resume:
            saved = checkpoint["stand_config"]
            if (saved["motion"]["cycle"] != env_cfg.motion.cycle or
                    saved["commands"]["balance_only"] != env_cfg.commands.balance_only):
                raise ValueError("Resume with the original task; omit --resume to transfer between stages")
            restore_stand_environment(env_cfg, saved)
            for name, value in saved["policy"].items():
                setattr(train_cfg.policy, name, value)
        elif checkpoint["stand_config"]["control"]["control_type"] != env_cfg.control.control_type:
            raise ValueError("Transfer requires the same control type; train the new PD walking stage from scratch")
    env, _ = task_registry.make_env(args.task, args=args, env_cfg=env_cfg)
    output = args.task + "_run" if args.output_name == "debug" else args.output_name
    log_dir = os.path.join(LEGGED_GYM_ROOT_DIR, "outputs", output)
    runner = StandRunner(env, class_to_dict(train_cfg), log_dir, device=args.rl_device)
    with open(os.path.join(log_dir, "stand_config.json"), "w") as stream:
        json.dump(runner.stand_config, stream, indent=2)
    if args.resume:
        runner.load(args.checkpoint_model, load_optimizer=True)
        env.common_step_counter = checkpoint.get("stand_training_state", {}).get("common_step_counter", 0)
        teacher = checkpoint.get("teacher_regularization")
        if teacher is not None:
            runner.alg.set_teacher(runner.actor_critic.actor,
                                   coefficient=teacher["coefficient"],
                                   phase_range=teacher["phase_range"],
                                   state_dict=teacher["actor_state_dict"])
    elif checkpoint is not None:
        # Preserve learned history encoder and actor, start a fresh critic/optimizer.
        actor_weights = {name[len("actor."):]: value for name, value in
                         checkpoint["model_state_dict"].items() if name.startswith("actor.")}
        runner.actor_critic.actor.load_state_dict(actor_weights, strict=True)
        if env_cfg.motion.cycle:
            walk_start = (env_cfg.motion.quad_hold_s + env_cfg.motion.rise_s) / env_cfg.env.episode_length_s
            walk_end = walk_start + env_cfg.motion.walk_s / env_cfg.env.episode_length_s
            runner.alg.set_teacher(runner.actor_critic.actor, coefficient=4.0,
                                   phase_range=(walk_start, walk_end))
    runner.learn(train_cfg.runner.max_iterations, init_at_random_ep_len=False)
