import torch

from legged_gym.envs.base.legged_robot_config import LeggedRobotCfg, LeggedRobotCfgPPO
from legged_gym.envs.base.legged_robot import LeggedRobot


def _reward_ds_hip_symmetry(self):
    """Hip symmetry for DS006's mirrored left/right joint axes."""
    dof_offset = self.dof_pos - self.default_dof_pos
    # Isaac Gym DOF order for DS006:
    # L_H(0..2), L_Q(3..5), R_H(6..8), R_Q(9..11).
    hind_error = torch.abs(dof_offset[:, 0] - dof_offset[:, 6])
    front_error = torch.abs(dof_offset[:, 3] - dof_offset[:, 9])
    return hind_error + front_error


def _reward_ds_excessive_air_time(self):
    """Penalize feet held in the air instead of alternating a trot gait."""
    moving = (torch.norm(self.commands[:, :2], dim=1) > 0.1).float()
    excessive_air_time = torch.clamp(self.feet_air_time - 0.45, min=0.0)
    return torch.sum(excessive_air_time, dim=1) * moving


# DS-only reward extension. No base environment source is modified, and other
# tasks do not enable this uniquely named reward.
LeggedRobot._reward_ds_hip_symmetry = _reward_ds_hip_symmetry
LeggedRobot._reward_ds_excessive_air_time = _reward_ds_excessive_air_time


class DSRoughCfg(LeggedRobotCfg):
    """Flat-ground training configuration for the DS006 quadruped."""

    class terrain(LeggedRobotCfg.terrain):
        mesh_type = "plane"
        # HIMLoco's critic expects the 187-point height scan even on a plane.
        measure_heights = True
        curriculum = False

    class init_state(LeggedRobotCfg.init_state):
        # With the nominal pose below, the feet are about 0.32 m below the base.
        pos = [0.0, 0.0, 0.35]
        default_joint_angles = {
            # The URDF mirrors the hip axes (+X left, -X right), so equal hip
            # coordinates are physically mirrored.
            "L_Q1J": 0.1,
            "L_Q2J": -0.8,
            "L_Q3J": 1.5,
            "R_Q1J": 0.1,
            "R_Q2J": -0.8,
            "R_Q3J": 1.5,
            "L_H1J": 0.1,
            "L_H2J": -0.8,
            "L_H3J": 1.5,
            "R_H1J": 0.1,
            "R_H2J": -0.8,
            "R_H3J": 1.5,
        }

    class control(LeggedRobotCfg.control):
        control_type = "P"
        stiffness = {"J": 40.0}
        damping = {"J": 1.0}
        action_scale = 0.25
        decimation = 4
        hip_reduction = 1.0

    class commands(LeggedRobotCfg.commands):
        curriculum = True
        max_curriculum = 2.0
        num_commands = 5
        resampling_time = 10.0
        heading_command = True

        class ranges(LeggedRobotCfg.commands.ranges):
            lin_vel_x = [-1.0, 1.0]
            lin_vel_y = [-1.0, 1.0]
            ang_vel_yaw = [-3.14, 3.14]
            heading = [-3.14, 3.14]
            range_height = [0.20, 0.30]

    class asset(LeggedRobotCfg.asset):
        file = "{LEGGED_GYM_ROOT_DIR}/resources/robots/ds/ds006/urdf/ds006.urdf"
        name = "ds006"
        # All four fixed foot links end in 4 (L_Q4, R_Q4, L_H4, R_H4).
        foot_name = "4"
        penalize_contacts_on = ["Q2", "Q3", "H2", "H3", "base"]
        terminate_after_contacts_on = ["base"]
        privileged_contacts_on = ["base", "Q2", "Q3", "H2", "H3"]
        self_collisions = 1
        flip_visual_attachments = False

    class domain_rand(LeggedRobotCfg.domain_rand):
        # First learn a stable flat-ground gait. The base defaults are tuned for
        # already-capable policies and make this lightweight robot fall too often
        # during bootstrap.
        randomize_payload_mass = False
        randomize_com_displacement = False
        randomize_link_mass = False
        randomize_friction = False
        randomize_restitution = False
        randomize_motor_strength = False
        randomize_kp = False
        randomize_kd = False
        disturbance = False
        push_robots = False
        randomize_external_disturbance = False
        delay = False

    class rewards(LeggedRobotCfg.rewards):
        only_positive_rewards = False
        tracking_sigma = 0.25
        soft_dof_pos_limit = 1.0
        soft_dof_vel_limit = 1.0
        soft_torque_limit = 1.0
        base_height_target = 0.32
        # The previous 0.05 was so broad that a 9 cm height error still received
        # most of the reward, allowing the policy to ignore the height command.
        height_tracking_sigma = 0.01
        max_contact_force = 100.0
        clearance_height_target = -0.20

        class scales(LeggedRobotCfg.rewards.scales):
            termination = -2.0
            tracking_lin_vel = 1.5
            tracking_ang_vel = 0.8
            lin_vel_z = -1.0
            ang_vel_xy = -0.05
            orientation = -0.2
            torques = -0.0
            dof_vel = -0.0
            dof_acc = -2.5e-7
            joint_power = -2e-5
            # _reward_base_height is a positive Gaussian tracking reward.
            base_height = 0.5
            foot_clearance = -0.03
            feet_air_time = 0.2
            collision = -0.0
            feet_stumble = -0.0
            action_rate = -0.01
            smoothness = -0.02
            stand_still = -1.0
            stand_four_feet = -1.0
            stand_orientation = -1.0
            diagonal_sync = -0.15
            default_pos_linear = -0.15
            # Keep disabled: the base implementation assumes non-mirrored hip
            # axes and penalizes left+right rather than left-right.
            hip_mirror_symmetry = 0.0
            ds_hip_symmetry = -0.2
            ds_excessive_air_time = -0.5


class DSRoughCfgPPO(LeggedRobotCfgPPO):
    class algorithm(LeggedRobotCfgPPO.algorithm):
        entropy_coef = 0.01

    class runner(LeggedRobotCfgPPO.runner):
        run_name = ""
        experiment_name = "ds_rough"
