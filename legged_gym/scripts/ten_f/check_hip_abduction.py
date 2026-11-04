"""Server-only hip reward checks, called with a live Isaac Gym environment."""
import torch


def verify_hip_abduction(env):
    """Check parking isolation, lateral freedom and unilateral/bilateral limits."""
    positions = env.dof_pos.clone()
    commands = env.commands.clone()
    indices = env.hip_abduction_indices.flatten()
    signs = env.hip_abduction_signs.flatten()

    def cost(outward, command=(0.6, 0., 0.)):
        env.dof_pos[:] = env.default_dof_pos
        env.dof_pos[:, indices] += torch.tensor(outward, device=env.device)*signs
        env.commands[:, :3] = torch.tensor(command, device=env.device)
        return env._reward_hip_abduction().clone()

    try:
        assert 'hip_abduction' in env.reward_names
        assert abs(env.reward_scales['hip_abduction'] - (-0.05*env.dt)) < 1.e-8
        assert torch.all(cost([0., 0., 0., 0.]) == 0.)
        # Moderate common lateral lean: opposite signed outward deviations.
        for cmd in ((0., 1., 0.), (0., -1., 0.), (0., 0., .4)):
            assert torch.all(cost([.4, -.4, .4, -.4], cmd) == 0.)
        moderate = cost([.4, .4, 0., 0.])
        severe = cost([.6, .6, 0., 0.])
        assert torch.all(moderate > 0.) and torch.all(severe > moderate)
        # Pair cancellation must not hide a severely outward single leg.
        for leg in range(4):
            outward = [0., 0., 0., 0.]
            outward[leg] = .6
            outward[leg ^ 1] = -.6
            assert torch.all(cost(outward) > 0.)
        for cmd in ((0., 0., 0.), (.05, .05, .05)):
            assert torch.all(cost([.6]*4, cmd) == 0.)
        # Pure turns and backward motion also count as movement.
        for cmd in ((0., 0., .4), (-.6, 0., 0.), (0., .25, 0.)):
            assert torch.all(cost([.6]*4, cmd) > 0.)
        # Geometric sign check against each HIP body in the actual URDF.
        import xml.etree.ElementTree as ET
        from legged_gym import LEGGED_GYM_ROOT_DIR
        root = ET.parse(env.cfg.asset.file.format(LEGGED_GYM_ROOT_DIR=LEGGED_GYM_ROOT_DIR)).getroot()
        for name, outward_sign, side in zip(
                ('FL_hip_joint', 'FR_hip_joint', 'RL_hip_joint', 'RR_hip_joint'),
                (-1., 1., 1., -1.), (1., -1., 1., -1.)):
            joint = root.find("joint[@name='%s']" % name)
            axis = [float(v) for v in joint.find('axis').get('xyz').split()]
            origin = joint.find('origin')
            rpy = [float(v) for v in origin.get('rpy', '0 0 0').split()]
            assert all(abs(v) < 1.e-6 for v in rpy), (name, rpy)
            assert abs(axis[0]*outward_sign-side) < 1.e-6, name
            assert abs(axis[1])+abs(axis[2]) < 1.e-6
    finally:
        env.dof_pos[:] = positions
        env.commands[:] = commands
    return {'hip_abduction_checks_passed': True,
            'hip_abduction_parking_unchanged': True,
            'hip_abduction_common_lean_free_to_rad': .4,
            'hip_abduction_unilateral_outlier_checked': True,
            'hip_abduction_urdf_signs_checked': True}


def verify_stair_contact_rewards(env):
    """Check soft impact thresholds, event scaling, and zero-command isolation."""
    commands = env.commands.clone()
    landing_event = env.landing_event.clone()
    touchdown_speed = env.landing_touchdown_speed.clone()
    wall_event = env.wall_impact_event.clone()
    try:
        assert 'stair_touchdown_impact' in env.reward_names
        assert 'wall_impact' in env.reward_names
        assert env.reward_scales['stair_touchdown_impact'] < 0.
        assert env.reward_scales['wall_impact'] < 0.
        env.commands[:, :3] = torch.tensor([.6, 0., 0.], device=env.device)
        env.landing_event.zero_(); env.landing_touchdown_speed.zero_()
        env.wall_impact_event.zero_()
        assert torch.all(env._reward_stair_touchdown_impact() == 0.)
        assert torch.all(env._reward_wall_impact() == 0.)
        env.landing_event[:, 0] = 1.
        env.landing_touchdown_speed[:, 0] = .25
        soft = env._reward_stair_touchdown_impact().clone()
        env.landing_touchdown_speed[:, 0] = .65
        hard = env._reward_stair_touchdown_impact().clone()
        assert torch.all(soft == 0.) and torch.all(hard > soft)
        env.wall_impact_event[:, 0] = 20.
        soft_wall = env._reward_wall_impact().clone()
        env.wall_impact_event[:, 0] = 80.
        hard_wall = env._reward_wall_impact().clone()
        assert torch.all(soft_wall == 0.) and torch.all(hard_wall > soft_wall)
        env.commands[:, :3] = 0.
        assert torch.all(env._reward_stair_touchdown_impact() == 0.)
        assert torch.all(env._reward_wall_impact() == 0.)
    finally:
        env.commands[:] = commands
        env.landing_event[:] = landing_event
        env.landing_touchdown_speed[:] = touchdown_speed
        env.wall_impact_event[:] = wall_event
    return {'stair_touchdown_reward_checks_passed': True,
            'wall_impact_reward_checks_passed': True,
            'impact_penalties_zero_for_parking': True,
            'impact_penalties_increase_above_soft_threshold': True}
