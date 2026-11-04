from rl.Backflip.runner import BackflipRunner
from .actor_critic import StandActorCritic
from .ppo import StandPPO


class StandRunner(BackflipRunner):
    actor_critic_class = StandActorCritic
    algorithm_class = StandPPO

    def __init__(self, env, train_cfg, log_dir, device="cpu"):
        from legged_gym.utils.helpers import class_to_dict
        self.stand_config = {
            "motion": class_to_dict(env.cfg.motion),
            "commands": class_to_dict(env.cfg.commands),
            "policy": train_cfg["policy"],
            "init_state": class_to_dict(env.cfg.init_state),
            "control": class_to_dict(env.cfg.control),
            "domain_rand": class_to_dict(env.cfg.domain_rand),
            "noise": class_to_dict(env.cfg.noise),
            "asset": class_to_dict(env.cfg.asset),
            "sim": class_to_dict(env.cfg.sim),
            "sim2sim": class_to_dict(env.cfg.sim2sim),
            "rewards": class_to_dict(env.cfg.rewards),
            "curriculum": class_to_dict(env.cfg.curriculum),
            "soft_dof_pos_limit": env.cfg.rewards.soft_dof_pos_limit,
            "obs_scales": class_to_dict(env.cfg.normalization.obs_scales),
            "clip_actions": env.cfg.normalization.clip_actions,
            "clip_observations": env.cfg.normalization.clip_observations,
            "episode_length_s": env.cfg.env.episode_length_s,
            "sim_dt": env.sim_params.dt,
        }
        super().__init__(env, train_cfg, log_dir, device=device)

    def checkpoint_metadata(self):
        metadata = {"stand_config": self.stand_config,
                    "stand_training_state": {"common_step_counter": self.env.common_step_counter}}
        if self.alg.teacher_actor is not None:
            metadata["teacher_regularization"] = {
                "actor_state_dict": self.alg.teacher_actor.state_dict(),
                "coefficient": self.alg.teacher_coef,
                "phase_range": self.alg.teacher_phase_range,
            }
        return metadata

    def _log_iteration(self, *args, **kwargs):
        super()._log_iteration(*args, **kwargs)
        for name, value in self.env.extras.get("stand_metrics", {}).items():
            self.writer.add_scalar("Stand/" + name, float(value),
                                   self.current_learning_iteration - 1)
        for name, value in self.alg.estimator_metrics.items():
            self.writer.add_scalar("Estimator/" + name, value,
                                   self.current_learning_iteration - 1)
