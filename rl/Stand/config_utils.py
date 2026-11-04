"""Restore serialized nested configuration instances without replacing them by dicts."""
from copy import deepcopy


def restore_config(target, values):
    for name, value in values.items():
        current = getattr(target, name, None)
        if isinstance(value, dict) and current is not None and not isinstance(current, dict) \
                and hasattr(current, "__dict__"):
            restore_config(current, value)
        else:
            setattr(target, name, deepcopy(value))


def restore_stand_environment(cfg, saved):
    """Restore the physics/control contract, including old POSE checkpoints."""
    # Missing optional fields describe legacy control, not the current training defaults.
    cfg.control.target_filter_tau_s = 0.0
    cfg.control.max_target_velocity = 0.0
    cfg.control.target_update_unit = 'physics'
    cfg.control.torque_change_reference_dt = saved["sim_dt"]
    cfg.asset.disable_joint_speed_constraint = False
    cfg.rewards.smoothness_holds_only = False
    cfg.rewards.scales.torque_change = 0.0
    cfg.rewards.scales.dof_acc = 0.0
    cfg.rewards.scales.stand_action_smoothness = 0.0
    cfg.rewards.scales.stand_joint_acceleration = 0.0
    cfg.rewards.scales.stand_torque_change = 0.0
    cfg.rewards.scales.transition_action_smoothness = 0.0
    cfg.rewards.scales.transition_target_change = 0.0
    cfg.rewards.scales.transition_torque_excess = 0.0
    for name in ('pitch_rate_tracking', 'pitch_overshoot', 'rear_hip_deviation', 'rear_load_imbalance'):
        setattr(cfg.rewards.scales, name, 0.0)
    cfg.curriculum.focus_rise = False
    cfg.domain_rand.low_friction_probability = 0.0
    cfg.domain_rand.randomize_armature = False
    cfg.domain_rand.randomize_observation_delay = False
    cfg.domain_rand.max_observation_delay_steps = 0
    for section in ("motion", "commands", "init_state", "control", "domain_rand",
                    "noise", "asset", "sim", "sim2sim", "rewards", "curriculum"):
        if section in saved:
            restore_config(getattr(cfg, section), saved[section])
    if "domain_rand" not in saved:
        # Earlier checkpoints used this configuration and did not serialize it.
        from legged_gym.envs.go2_sit.biped_base_config import Go2BipedStandCfg
        from legged_gym.utils.helpers import class_to_dict
        restore_config(cfg.domain_rand, class_to_dict(Go2BipedStandCfg.domain_rand))
        restore_config(cfg.asset, class_to_dict(Go2BipedStandCfg.asset))
    cfg.env.episode_length_s = saved["episode_length_s"]
    cfg.sim.dt = saved["sim_dt"]
    cfg.normalization.clip_actions = saved["clip_actions"]
    cfg.normalization.clip_observations = saved["clip_observations"]
    cfg.rewards.soft_dof_pos_limit = saved.get("soft_dof_pos_limit", 0.95)
    restore_config(cfg.normalization.obs_scales, saved["obs_scales"])
