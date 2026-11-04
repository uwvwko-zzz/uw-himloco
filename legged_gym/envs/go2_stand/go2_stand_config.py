"""Rear-foot-only Go2 standing, locomotion and optional rise/return curriculum."""
import math
import json
from pathlib import Path
from legged_gym.envs.go2_sit.biped_base_config import (
    Go2BipedStandCfg as Go2BipedSitCfg,
    Go2BipedStandCfgPPO as Go2BipedSitCfgPPO,
)

_STATIC_MOTION = json.loads(Path(__file__).with_name("static_motion.json").read_text())


class Go2StandCfg(Go2BipedSitCfg):
    class env(Go2BipedSitCfg.env):
        num_envs = 2048
        num_observations = 196  # four 49-D frames, oldest first
        num_privileged_obs = 58  # current frame + velocity + COM/COP + height + rear forces
        num_histroy_obs = 1  # stand manages its own four-frame buffer
        train_type = "stand_walk"
        episode_length_s = 20.0

    class init_state(Go2BipedSitCfg.init_state):
        pos = [0.0, 0.0, 0.59]
        rot = [0.0, -math.sin(0.7), 0.0, math.cos(0.7)]
        default_joint_angles = {
            "FL_hip_joint": 0.0, "FL_thigh_joint": 1.5, "FL_calf_joint": -2.4,
            "FR_hip_joint": 0.0, "FR_thigh_joint": 1.5, "FR_calf_joint": -2.4,
            "RL_hip_joint": 0.0, "RL_thigh_joint": 1.8, "RL_calf_joint": -1.0,
            "RR_hip_joint": 0.0, "RR_thigh_joint": 1.8, "RR_calf_joint": -1.0,
        }

    class control(Go2BipedSitCfg.control):
        control_type = "P"
        action_scale = 0.35
        max_delay_steps = 3
        delay_unit = "physics"  # 0..3 x 5 ms; delay the complete joint target

    class asset(Go2BipedSitCfg.asset):
        default_dof_drive_mode = 3  # DOF_MODE_EFFORT; task computes the PD torque

    class domain_rand(Go2BipedSitCfg.domain_rand):
        friction_range = [0.5, 1.25]
        added_mass_range = [-0.5, 0.5]
        randomize_center = True
        added_center_range = [-0.015, 0.015]  # additive x/y/z displacement in metres
        randomize_joint_friction = True
        joint_coulomb_range = [0.0, 0.25]  # Nm, independently for each joint
        joint_viscous_range = [0.0, 0.05]  # Nm / (rad/s)
        friction_velocity_scale = 0.1  # smooth Coulomb transition, rad/s
        randomize_motor_strength = True
        added_motor_strength = [0.85, 1.15]
        randomize_damping = True
        damping_multiplier_range = [0.8, 1.2]
        randomize_lag_timesteps = True
        added_lag_timesteps = 3

    class sim2sim:
        # Explicit torque is recomputed at each 5 ms step in both simulators.
        integrator = "Euler"
        contact_time_constant = 0.005

    class curriculum:
        enabled = False

    class normalization(Go2BipedSitCfg.normalization):
        clip_actions = 3.0

    class commands(Go2BipedSitCfg.commands):
        resampling_time = 4.0
        heading_command = False
        standing_probability = 0.35
        balance_only = False

        class ranges:
            lin_vel_x = [-0.3, 0.5]
            lin_vel_y = [-0.2, 0.2]
            ang_vel_yaw = [-0.5, 0.5]

    class motion:
        cycle = False
        quad_residual_scale = 1.0
        quad_hold_s = 1.0
        rise_s = 2.5
        walk_s = 10.0
        lower_s = 2.5
        quad_height = 0.32
        stand_height = 0.59
        stand_pitch = -1.4
        gait_frequency = 1.5
        duty_factor = 0.65  # overlap provides double support
        swing_clearance = 0.06  # above foot radius
        foot_radius = 0.022
        quad_joint_angles = {
            "FL_hip_joint": 0.0, "FL_thigh_joint": 0.8, "FL_calf_joint": -1.5,
            "FR_hip_joint": 0.0, "FR_thigh_joint": 0.8, "FR_calf_joint": -1.5,
            "RL_hip_joint": 0.0, "RL_thigh_joint": 1.0, "RL_calf_joint": -1.5,
            "RR_hip_joint": 0.0, "RR_thigh_joint": 1.0, "RR_calf_joint": -1.5,
        }

    class rewards(Go2BipedSitCfg.rewards):
        target_height = 0.59
        target_gravity_x = -math.sin(1.4)
        target_gravity_z = -math.cos(1.4)
        fall_height = 0.25
        max_tilt_error = 0.9
        tracking_sigma = 0.16
        front_clearance = 0.15
        contact_threshold = 3.0
        forbidden_threshold = 5.0
        forbidden_contact_grace_s = 0.3
        forbidden_contact_timeout_s = 0.12

        class scales:
            orientation_tracking = 6.0
            height_tracking = 3.0
            tracking_lin_vel = 3.0
            tracking_yaw = 1.5
            support = 3.0
            gait_contacts = 1.5
            swing_clearance = 1.0
            front_clearance = 1.0
            forbidden_contacts = -8.0
            foot_slip = -0.2
            balance = 0.5
            nominal_pose = 0.2
            quad_pose = 2.0
            action_rate = -0.02
            dof_vel = -0.001
            torques = -0.0001
            termination = -4.0


class Go2StandBalanceCfg(Go2StandCfg):
    class commands(Go2StandCfg.commands):
        balance_only = True


class Go2StandTrackCfg(Go2StandCfg):
    """Train command tracking from scratch with isolated movement commands."""

    class commands(Go2StandCfg.commands):
        standing_probability = 0.15
        axis_aligned = True
        min_command = (0.12, 0.10, 0.18)
        command_warmup_steps = 10000  # about 400 PPO iterations at 24 steps/iteration
        command_ramp_steps = 20000

    class rewards(Go2StandCfg.rewards):
        tracking_sigma = 0.05
        gate_gait_by_progress = True

        class scales(Go2StandCfg.rewards.scales):
            tracking_lin_vel = 10.0
            tracking_yaw = 4.0
            velocity_error = -4.0
            yaw_error = -1.5


class Go2StandCycleCfg(Go2StandTrackCfg):
    """Transfer the walking actor to rise, walk, lower and recover."""

    class motion(Go2StandCfg.motion):
        cycle = True
        quad_residual_scale = 0.15

    class rewards(Go2StandTrackCfg.rewards):
        class scales(Go2StandTrackCfg.rewards.scales):
            tracking_lin_vel = 15.0
            tracking_yaw = 6.0
            velocity_error = -6.0
            yaw_error = -2.0


class Go2StandStaticCycleCfg(Go2StandBalanceCfg):
    """Four-foot default stance -> stationary biped stance -> default stance."""

    class env(Go2StandCfg.env):
        num_envs = 4096
        episode_length_s = 28.0

    class control(Go2StandCfg.control):
        damping = {"joint": 1.0}
        decimation = 20  # policy remains 50 Hz; explicit PD is recomputed at 1 kHz
        max_delay_steps = 15  # preserve the previous 0..15 ms physical delay range
        target_filter_tau_s = 0.02
        max_target_velocity = 12.0
        target_update_unit = "policy"  # identical 50 Hz update in all three runtimes
        torque_change_reference_dt = 0.005

    class sim(Go2StandCfg.sim):
        dt = 0.001

    class asset(Go2StandCfg.asset):
        disable_joint_speed_constraint = True  # MuJoCo has no corresponding velocity constraint
        armature = 0.002  # nominal reflected joint inertia; not a calibrated motor measurement

    class domain_rand(Go2StandCfg.domain_rand):
        low_friction_probability = 0.35
        low_friction_range = [0.5, 0.65]
        added_lag_timesteps = 15
        randomize_armature = True
        armature_range = [0.001, 0.01]  # kg m^2, robustness envelope
        randomize_observation_delay = True
        max_observation_delay_steps = 2  # sensor feedback only: 0/20/40 ms

    class init_state(Go2StandCfg.init_state):
        default_joint_angles = dict(zip(_STATIC_MOTION["joint_names"], _STATIC_MOTION["joint_angles"][-1]))

    class curriculum(Go2StandCfg.curriculum):
        enabled = True
        ramp_steps = 24000  # 1000 PPO iterations, not separate training stages
        initial_penalty_factor = 0.4
        initial_tilt_limit = 1.5
        initial_min_stand_height = 0.38
        initial_contact_timeout_s = 0.20
        initial_quad_pose_error = 0.35
        focus_rise = True
        rise_reset_joint_velocity = 0.15
        rise_reset_pitch = 0.04
        rise_reset_pitch_velocity = 0.15

    class commands(Go2StandBalanceCfg.commands):
        standing_probability = 1.0

        class ranges:
            lin_vel_x = [0.0, 0.0]
            lin_vel_y = [0.0, 0.0]
            ang_vel_yaw = [0.0, 0.0]

    class motion(Go2StandCfg.motion):
        cycle = True
        reference_profile = _STATIC_MOTION
        quad_residual_scale = 1.0  # RL retains the full action range in default stance
        quad_hold_s = 2.0
        rise_s = 4.0
        walk_s = 12.0  # metadata compatibility: this is a stationary biped hold
        lower_s = 4.0
        quad_height = _STATIC_MOTION["heights"][0]

    class rewards(Go2StandCfg.rewards):
        stationary_all_phases = False
        stationary_holds_only = True
        smoothness_holds_only = False
        tracking_sigma = 0.16
        strict_foot_only = True
        forbidden_threshold = 0.5
        forbidden_contact_timeout_s = 0.04
        min_stand_height = 0.50
        stand_settle_s = 0.5
        quad_recovery_settle_s = 2.0
        max_quad_pose_error = 0.15  # mean absolute error, radians
        pitch_overshoot_margin = 0.10
        rear_hip_deviation_margin = 0.30
        rear_load_imbalance_margin = 0.50

        class scales(Go2StandCfg.rewards.scales):
            orientation_tracking = 10.0
            height_tracking = 10.0
            height_error = -8.0
            lift_progress = 4.0
            weight_shift = 3.0
            tracking_lin_vel = 6.0
            tracking_yaw = 3.0
            velocity_error = -4.0
            yaw_error = -2.0
            pitch_rate_tracking = -0.15
            pitch_overshoot = -2.0
            rear_hip_deviation = -1.0
            rear_load_imbalance = -0.5
            balance = 1.0
            support = 4.0
            foot_slip = -0.35
            action_rate = -0.02
            dof_vel = -0.001
            dof_acc = 0.0
            torque_change = 0.0
            stand_action_smoothness = -0.02
            stand_joint_acceleration = -2.5e-8
            stand_torque_change = -0.02
            transition_action_smoothness = -0.02
            transition_target_change = -0.1
            transition_torque_excess = -0.2
            gait_contacts = 0.0
            swing_clearance = 0.0
            forbidden_contacts = -20.0
            nominal_pose = 2.0
            quad_pose = 4.0


class Go2StandCfgPPO(Go2BipedSitCfgPPO):
    class policy(Go2BipedSitCfgPPO.policy):
        frame_dim = 49
        history_length = 4
        init_noise_std = 0.5

    class algorithm(Go2BipedSitCfgPPO.algorithm):
        estimator_coef = 1.0
        min_action_std = 0.1

    class runner(Go2BipedSitCfgPPO.runner):
        experiment_name = "go2_stand"
        max_iterations = 6000
