from legged_gym.envs.go2_backflip.go2_backflip_config import (
    Go2BackflipCfg,
    Go2BackflipCfgPPO,
)


class Go2FrontflipCfg(Go2BackflipCfg):
    """Go2 front-flip task using the backflip task's dynamics and safety setup."""

    class env(Go2BackflipCfg.env):
        train_type = "frontflip"

    class rewards(Go2BackflipCfg.rewards):
        # A forward flip reaches the ground sooner than the successful
        # backflip trajectory. Start recovery shaping as soon as the nominal
        # 2*pi rotation has finished instead of leaving an unregulated gap.
        landing_start = 1.05
        # The deployed backflip reaches about 0.75 m in the same MuJoCo model;
        # the frontflip candidate only reached 0.61 m and brushed its head.
        # Ask for a modest 0.70-m apex without prescribing a joint trajectory.
        front_apex_target = 0.70
        front_apex_sigma = 0.08
        front_apex_start = 0.75
        front_apex_end = 1.00
        min_head_center_height = 0.10

        class scales(Go2BackflipCfg.rewards.scales):
            # Once one revolution has been reached, actively remove residual
            # forward pitch rate so the policy lands upright instead of
            # continuing into a second rotation.
            rotation_brake = -10.0
            front_apex_height = 15.0
            # Keep these close to the successfully deployed backflip rather
            # than overwhelming the maneuver with absolute safety thresholds.
            head_clearance = -8.0
            head_contact = -30.0


class Go2FrontflipCfgPPO(Go2BackflipCfgPPO):
    class runner(Go2BackflipCfgPPO.runner):
        experiment_name = "go2_frontflip"
        run_name = ""
