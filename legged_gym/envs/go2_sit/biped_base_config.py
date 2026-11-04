"""Rear-foot balance task for the Go2, using Isaac Gym position drives."""

import math

from legged_gym.envs.go2.go2_config_baseline import Go2BaseCfg
from legged_gym.envs.base.legged_robot_config import LeggedRobotCfgPPO


class Go2BipedStandCfg(Go2BaseCfg):
    class env(Go2BaseCfg.env):
        num_envs = 2048
        num_observations = 42  # angular velocity, gravity, q, dq, previous action
        num_privileged_obs = 46  # actor state plus true base velocity and height
        num_env_priv_obs = 0
        num_histroy_obs = 1
        train_type = "biped_stand"
        episode_length_s = 8.0
        send_timeouts = True
        save_action = False

    class terrain(Go2BaseCfg.terrain):
        mesh_type = "plane"
        curriculum = False
        measure_heights = False
        jump = False

    class init_state(Go2BaseCfg.init_state):
        # Negative pitch lifts the front of the body. This pose puts the two
        # rear toes near the plane; reset noise teaches local balance.
        pos = [0.0, 0.0, 0.44]
        rot = [0.0, -math.sin(0.65), 0.0, math.cos(0.65)]
        default_joint_angles = {
            "FL_hip_joint": 0.0, "FL_thigh_joint": 0.8, "FL_calf_joint": -1.5,
            "FR_hip_joint": 0.0, "FR_thigh_joint": 0.8, "FR_calf_joint": -1.5,
            "RL_hip_joint": 0.0, "RL_thigh_joint": 1.4, "RL_calf_joint": -1.6,
            "RR_hip_joint": 0.0, "RR_thigh_joint": 1.4, "RR_calf_joint": -1.6,
        }

    class control(Go2BaseCfg.control):
        control_type = "POSE"
        stiffness = {"joint": 40.0}
        damping = {"joint": 1.0}
        action_scale = 0.25
        decimation = 4
        use_actuator_network = False
        max_delay_steps = 0

    class asset(Go2BaseCfg.asset):
        default_dof_drive_mode = 1  # Isaac Gym DOF_MODE_POS
        penalize_contacts_on = []
        terminate_after_contacts_on = []
        self_collisions = 0

    class domain_rand(Go2BaseCfg.domain_rand):
        randomize_friction = True
        friction_range = [0.65, 1.25]
        randomize_base_mass = True
        added_mass_range = [-0.3, 0.3]
        randomize_center = False
        randomize_limb_mass = False
        randomize_joint_friction = False
        # The shared loader configures Isaac Gym's position drive through this
        # path. Keep the factor at one for nominal Kp/Kd.
        randomize_motor_strength = True
        added_motor_strength = [1.0, 1.0]
        randomize_lag_timesteps = False
        added_lag_timesteps = 0
        randomize_Motor_Offset = False
        randomize_has_jumped = False
        push_robots = False

    class rewards(Go2BaseCfg.rewards):
        only_positive_rewards = False
        soft_dof_pos_limit = 0.95
        target_height = 0.44
        target_gravity_x = -math.sin(1.3)
        target_gravity_z = -math.cos(1.3)
        rear_contact_force = 3.0
        front_clearance = 0.10
        fall_height = 0.27
        max_tilt_error = 0.65

        class scales:
            upright = 6.0
            height = 2.0
            rear_contacts = 3.0
            front_clearance = 2.0
            stillness = 1.0
            nominal_pose = 0.5
            front_contacts = -3.0
            body_contacts = -5.0
            action_rate = -0.02
            dof_vel = -0.001
            termination = -2.0

    class noise(Go2BaseCfg.noise):
        add_noise = True
        noise_level = 1.0

        class noise_scales(Go2BaseCfg.noise.noise_scales):
            ang_vel = 0.05
            gravity = 0.01
            dof_pos = 0.01
            dof_vel = 0.2


class Go2BipedStandCfgPPO(LeggedRobotCfgPPO):
    class policy(LeggedRobotCfgPPO.policy):
        init_noise_std = 0.7
        actor_hidden_dims = [256, 128, 64]
        critic_hidden_dims = [256, 128, 64]
        activation = "elu"

    class algorithm(LeggedRobotCfgPPO.algorithm):
        entropy_coef = 0.005
        min_action_std = 0.2
        max_action_std = 1.0

    class runner(LeggedRobotCfgPPO.runner):
        num_steps_per_env = 24
        max_iterations = 3000
        save_interval = 100
        experiment_name = "go2_biped_stand"
