"""Four feet -> rear feet -> four feet, with a timed target trajectory."""

from .biped_base_config import (
    Go2BipedStandCfg, Go2BipedStandCfgPPO,
)


class Go2BipedCycleCfg(Go2BipedStandCfg):
    class env(Go2BipedStandCfg.env):
        num_observations = 56  # 42 proprioception + 12 reference pose + blend + phase
        num_privileged_obs = 60
        train_type = "biped_cycle"
        episode_length_s = 22.0

    class init_state(Go2BipedStandCfg.init_state):
        pos = [0.0, 0.0, 0.32]
        rot = [0.0, 0.0, 0.0, 1.0]
        default_joint_angles = {
            "FL_hip_joint": 0.0, "FL_thigh_joint": 0.8, "FL_calf_joint": -1.5,
            "FR_hip_joint": 0.0, "FR_thigh_joint": 0.8, "FR_calf_joint": -1.5,
            "RL_hip_joint": 0.0, "RL_thigh_joint": 1.0, "RL_calf_joint": -1.5,
            "RR_hip_joint": 0.0, "RR_thigh_joint": 1.0, "RR_calf_joint": -1.5,
        }
        biped_joint_angles = Go2BipedStandCfg.init_state.default_joint_angles

    class control(Go2BipedStandCfg.control):
        # One policy step is 20 ms; sample 0 or 1 step each episode.
        max_delay_steps = 1

    class domain_rand(Go2BipedStandCfg.domain_rand):
        randomize_joint_friction = True
        randomize_center = True
        added_center_range = [-0.01, 0.01]

        class ranges(Go2BipedStandCfg.domain_rand.ranges):
            joint_friction_range = [0.0, 0.04]

    class motion:
        # Training samples command wait times while keeping the phase values
        # used by the interactive playback unchanged.
        random_hold_training = False
        quad_wait_range_s = [0.5, 4.0]
        biped_wait_range_s = [2.0, 12.0]
        quad_hold_s = 0.5
        rise_s = 1.5
        biped_hold_s = 2.0
        lower_s = 1.5
        quad_end_s = 1.5
        phase_duration_s = 6.0
        quad_height = 0.32
        biped_height = 0.44
        biped_pitch = -1.3
        front_clearance = 0.10
        min_body_height = 0.18
        biped_reset_probability = 0.25
        # Short push against the floor before front feet leave the ground.
        push_joint_angles = {
            "FL_thigh_joint": 0.6, "FL_calf_joint": -0.84,
            "FR_thigh_joint": 0.6, "FR_calf_joint": -0.84,
            "RL_thigh_joint": 0.0, "RL_calf_joint": -2.0,
            "RR_thigh_joint": 0.0, "RR_calf_joint": -2.0,
        }

    class rewards(Go2BipedStandCfg.rewards):
        fall_height = 0.18
        max_tilt_error = 0.9

        class scales:
            orientation_tracking = 12.0
            height_tracking = 5.0
            pose_tracking = 0.5
            quad_default_pose = 10.0
            contact_pattern = 7.0
            front_clearance = 3.0
            front_contacts = -3.0
            rear_contacts = 1.5
            stillness = 1.0
            action_rate = -0.02
            dof_vel = -0.001
            body_contacts = -4.0
            termination = -3.0


class Go2BipedCycleCfgPPO(Go2BipedStandCfgPPO):
    class policy(Go2BipedStandCfgPPO.policy):
        init_noise_std = 0.7

    class runner(Go2BipedStandCfgPPO.runner):
        experiment_name = "go2_sit"
        max_iterations = 5000
