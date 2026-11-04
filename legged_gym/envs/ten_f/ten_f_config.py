from legged_gym.ten_f_compat.envs.base.legged_robot_config import (
    LeggedRobotCfg,
    LeggedRobotCfgPPO,
)


class TenFRoughCfg(LeggedRobotCfg):
    """10f: command_modes_v5 rewards restored; current non-reward settings retained."""

    class env(LeggedRobotCfg.env):
        num_one_step_privileged_obs = 267  # Original 239 + force12 + gap4 + velocity12.
        num_privileged_obs = 267

    class terrain(LeggedRobotCfg.terrain):
        # 保留原多地形比例，只显式设置楼梯课程的真实级高。
        # 按实际分支顺序：坡面、粗糙坡面、负台阶、正台阶、离散障碍、
        # 踩踏石、T 形台阶、坡道平台、碎石木屑、密集碎块、高墙、减速带。
        # 正/负台阶各占 30%；光滑坡、粗糙坡、碎石木屑、减速带各占 10%。
        terrain_proportions = [0.1, 0.1, 0.3, 0.3, 0.0, 0.0,
                               0.0, 0.0, 0.1, 0.0, 0.0, 0.1]
        stair_heights = [0.05, 0.08, 0.10, 0.12, 0.14, 0.16, 0.18, 0.20, 0.20, 0.22]

    class init_state(LeggedRobotCfg.init_state):
        # 10f 的出生高度；不修改原框架的重置流程。
        pos = [0.0, 0.0, 0.42]

        # action=0 时的关节目标角。小腿符号按 10f_collision.urdf 的
        # 左侧正角、右侧负角限位设置。
        default_joint_angles = { # = target angles [rad] when action = 0.0
                    'FL_hip_joint': -0.05,   # [rad] 
                    'RL_hip_joint': 0.05,   # [rad]                  
                    'FR_hip_joint': 0.05 ,  # [rad]                     
                    'RR_hip_joint': -0.05,   # [rad]                      
        
                    'FL_thigh_joint': -0.8,     # [rad]               
                    'RL_htigh_joint': -0.8,   # [rad]                    
                    'FR_thigh_joint': 0.8,     # [rad]                
                    'RR_thigh_joint': 0.8,   # [rad]             
        
        
                    # -1.78  虽然说这个关节rviz显示的0,但是实际上是-1.78
                    'FL_calf_joint': 1.5,   # [rad]                    
                    'RL_calf_joint': 1.5,    # [rad]            
                    'FR_calf_joint': -1.5,  # [rad]                      
                    'RR_calf_joint': -1.5,    # [rad]                   
                }

    class control(LeggedRobotCfg.control):
        control_type = "P"
        stiffness = {"joint": 80.0}
        damping = {"joint": 2.0}

        # target_angle = action_scale * action + default_joint_angle
        action_scale = 0.25
        decimation = 4
        hip_reduction = 1.0

    class commands(LeggedRobotCfg.commands):
        curriculum = True
        max_curriculum = 2.0

        # lin_vel_x, lin_vel_y, ang_vel_yaw, heading, range_height
        num_commands = 5
        resampling_time = 10.0
        balanced_sampling = True
        # Mixed, parking, lateral, yaw-rate, longitudinal. Draw independently
        # of terrain, both on reset and at every ordinary command resampling.
        mode_probabilities = [0.30, 0.20, 0.20, 0.10, 0.20]
        standing_height = 0.39
        lateral_speed_range = [0.10, 1.0]
        turn_speed_range = [0.20, 1.0]
        longitudinal_min_speed = 0.20

        class ranges(LeggedRobotCfg.commands.ranges):
            lin_vel_x = [-1.0, 1.0]
            lin_vel_y = [-1.0, 1.0]
            ang_vel_yaw = [-3.14, 3.14]
            heading = [-3.14, 3.14]
            range_height = [0.34, 0.42]

    class asset(LeggedRobotCfg.asset):
        file = (
            "{LEGGED_GYM_ROOT_DIR}/resources/robots/"
            "10f/urdf/10f_collision.urdf"
        )
        name = "10f"
        foot_name = "CALF2"

        # FOOT2 由固定关节并入 CALF2，按 jqg 的方式使用小腿刚体作足端。
        collapse_fixed_joints = True
        # The 10f MJCF preserves the URDF cylinders. Avoid training against
        # longer rounded capsules at the hips/calves and deploying cylinders.
        replace_cylinder_with_capsule = False
        foot_center_offset = [0.0, 0.0, -0.2755]
        foot_radius = 0.0265

        penalize_contacts_on = ["THIGH2", "BASE"]
        terminate_after_contacts_on = ["BASE"]
        privileged_contacts_on = ["BASE", "THIGH2"]

        # 1：关闭自碰撞；0：启用自碰撞。
        self_collisions = 1
        flip_visual_attachments = False

    class domain_rand(LeggedRobotCfg.domain_rand):
        # 使用按秒计时的随机外力/外力矩，关闭旧的速度瞬移和单步随机力。
        push_robots = False
        disturbance = False
        randomize_external_disturbance = True
        external_force_range = [30.0, 100.0]
        external_torque_range = [5.0, 30.0]
        external_disturbance_interval_s = [3.0, 8.0]
        external_disturbance_duration_s = [0.10, 0.30]
        external_disturbance_recovery_s = 2.0
        external_disturbance_curriculum_steps = 200000
        external_disturbance_initial_scale = 0.25

    class noise(LeggedRobotCfg.noise):
        # Gradually enable the configured sensor noise over 1500 x 32 steps.
        initial_scale = 0.25
        ramp_steps = 48000

    class rewards(LeggedRobotCfg.rewards):
        only_positive_rewards = False
        tracking_sigma = 0.25

        soft_dof_pos_limit = 1.0
        soft_dof_vel_limit = 1.0
        soft_torque_limit = 0.9

        base_height_target = 0.39
        height_tracking_sigma = 0.05
        moving_height_tracking_sigma = 0.005
        uneven_height_tracking_sigma = 0.05
        swing_clearance_delay_s = 0.06
        joint_target_limit_margin = 0.03
        joint_limit_error_scale = 0.20
        max_contact_force = 100.0
        clearance_height_target = -0.20
        swing_clearance = 0.035
        clearance_lookahead = 0.12
        clearance_free_margin = 0.01
        clearance_error_scale = 0.05
        support_height_tolerance = 0.025
        support_vertical_speed = 0.35
        stable_support_seconds = 0.06
        minimum_swing_seconds = 0.08
        # Penalize hard stair touchdowns only after the foot has cleared the
        # soft downward-speed band; keep ordinary flat gait and parking free.
        stair_touchdown_free_speed = 0.25
        stair_touchdown_speed_scale = 0.40
        wall_impact_free_force = 20.0
        wall_impact_force_scale = 60.0
        # Outward deviations from default, not absolute joint angles. The
        # v5 flat 1 m/s strafe probe reached ~16 deg per pair / 22 deg per leg.
        # Preserve that range; softly discourage larger spreading on ALL terrains.
        hip_abduction_pair_free_rad = 0.30
        hip_abduction_single_free_rad = 0.45
        hip_abduction_error_scale_rad = 0.20

        class scales(LeggedRobotCfg.rewards.scales):
            termination = -0.0
            tracking_lin_vel = 2.0
            tracking_ang_vel = 1.0
            lin_vel_z = -1.0
            ang_vel_xy = -0.05
            orientation = -0.2

            dof_acc = -2.5e-7
            joint_power = -2e-5
            base_height = 0.5
            # Bounded normalized clearance errors; wall impacts never mask them.
            foot_clearance = -0.15
            action_rate = -0.015
            # Replace the preference for long flights with verified step landings.
            feet_air_time = 0.0
            foothold_landing = 0.01
            traversal_progress = 0.8
            traversal_complete = 2.0
            wall_contact = -0.25
            stair_touchdown_impact = -0.02
            wall_impact = -0.01
            foot_slip = -0.05

            collision = -0.5
            feet_stumble = -0.0
            smoothness = -0.025

            stand_still = -1.0  # Requires both XY and yaw-rate commands to be near zero.
            stand_four_feet = -1.0
            stand_orientation = -1.0

            diagonal_sync = -0.15
            hip_mirror_symmetry = -0.2  # Parking only; motion can use asymmetric footholds.
            hip_abduction = -0.05  # Motion only; pair spread plus severe single-leg outliers.
            default_pos_linear = -0.05

            torques = -5e-6
            dof_vel = -0.0
            dof_pos_limits = -0.5
            joint_target_limits = -0.2
            dof_vel_limits = 0.0
            torque_limits = -0.01
            disturbance_recovery = 1.0


class TenFRoughCfgPPO(LeggedRobotCfgPPO):
    class algorithm(LeggedRobotCfgPPO.algorithm):
        entropy_coef = 0.01

    class runner(LeggedRobotCfgPPO.runner):
        num_steps_per_env = 32
        run_name = ""
        experiment_name = "10f_jqg_framework"
        max_iterations = 10000
