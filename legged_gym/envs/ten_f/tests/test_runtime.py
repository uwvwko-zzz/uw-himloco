"""CPU regression checks without importing Isaac Gym's native extension."""
import ast
import importlib.util
from pathlib import Path
import sys
import types
import unittest
import torch

ROOT = Path(__file__).resolve().parents[4]
for name in ('legged_gym', 'legged_gym.envs', 'legged_gym.envs.base', 'legged_gym.utils'):
    module = types.ModuleType(name)
    module.__path__ = [str(ROOT / name.replace('.', '/'))]
    sys.modules[name] = module
source = ast.parse((ROOT / 'legged_gym/envs/base/legged_robot.py').read_text())
base = next(n for n in source.body if isinstance(n, ast.ClassDef) and n.name == 'LeggedRobot')
methods = [n for n in base.body if isinstance(n, ast.FunctionDef) and n.name in
           ('get_current_obs', '_get_height_command_obs', '_reward_stumble')]
namespace = {'torch': torch}
exec(compile(ast.fix_missing_locations(ast.Module(body=[ast.ClassDef(
    name='LeggedRobot', bases=[], keywords=[], body=methods, decorator_list=[])],
    type_ignores=[])), '<base methods>', 'exec'), namespace)
module = types.ModuleType('legged_gym.envs.base.legged_robot')
module.LeggedRobot = namespace['LeggedRobot']
sys.modules[module.__name__] = module
isaac = types.ModuleType('isaacgym')
isaac.gymtorch = types.SimpleNamespace(unwrap_tensor=lambda x: x)
sys.modules['isaacgym'] = isaac
registry = types.SimpleNamespace(task_classes={'go2': module.LeggedRobot})
mod = types.ModuleType('legged_gym.utils.task_registry'); mod.task_registry = registry
sys.modules[mod.__name__] = mod
from legged_gym.envs.ten_f import TenFRobot
from legged_gym.envs.ten_f.ten_f_config import TenFRoughCfg


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        self.robot = r = TenFRobot()
        r.cfg = TenFRoughCfg(); r.device = 'cpu'; r.num_dof = r.num_actions = 12
        r.default_dof_pos = torch.ones(1, 12)
        r.dof_pos = torch.zeros(2, 12); r.dof_vel = torch.zeros(2, 12)
        r.last_dof_vel = torch.zeros(2, 12)
        r.dof_pos_limits = torch.tensor([[-3., 3.]] * 12)
        r.p_gains = torch.ones(12) * 80; r.d_gains = torch.ones(12) * 2
        r.Kp_factors = r.Kd_factors = torch.ones(2, 1)
        r.motor_strength_factors = torch.ones(2, 1) * .5
        r.torque_limits = torch.ones(12) * 120
        r.sim_params = types.SimpleNamespace(dt=.005)
        r.sim = None; r.dof_state = torch.zeros(2, 12, 2)
        r.gym = types.SimpleNamespace(set_dof_state_tensor_indexed=lambda *a: None)
        r.num_one_step_obs = 46; r.num_one_step_privileged_obs = 239
        r.obs_buf = torch.zeros(2, 276); r.privileged_obs_buf = torch.zeros(2, 239)
        r.commands = torch.zeros(2, 5); r.commands[:, 4] = .38
        r.command_ranges = {'range_height': [.34, .42]}
        r.commands_scale = torch.ones(3)
        r.obs_scales = r.cfg.normalization.obs_scales
        r.base_ang_vel = r.base_lin_vel = r.projected_gravity = torch.zeros(2, 3)
        r.actions = torch.zeros(2, 12); r.disturbance = torch.zeros(2, 1, 3)
        r.root_states = torch.zeros(2, 13); r.measured_heights = torch.zeros(2, 187)
        r.noise_scale_vec = torch.ones(232); r.noise_scale_vec[:3] = 0
        r.noise_scale_vec[33:45] = 0
        r.add_noise = False

    def test_registration_is_scoped(self):
        registry.task_classes['10f'] = module.LeggedRobot
        self.assertIs(registry.task_classes['10f'], TenFRobot)
        self.assertIs(registry.task_classes['go2'], module.LeggedRobot)

    def test_reset_switch_range_and_limits(self):
        r = self.robot; ids = torch.tensor([1])
        r.cfg.domain_rand.randomize_initial_joint_pos = False
        r._reset_dofs(ids); self.assertTrue(torch.equal(r.dof_pos[1], torch.ones(12)))
        self.assertTrue(torch.equal(r.dof_pos[0], torch.zeros(12)))
        r.cfg.domain_rand.randomize_initial_joint_pos = True
        r.cfg.domain_rand.initial_joint_pos_range = [.2, .3]
        r._reset_dofs(ids); self.assertTrue(bool(((r.dof_pos[1] >= .2) & (r.dof_pos[1] <= .3)).all()))
        r.cfg.domain_rand.initial_joint_pos_range = [4., 4.]
        r._reset_dofs(ids); self.assertTrue(torch.equal(r.dof_pos[1], torch.ones(12) * 3))

    def test_strength_before_saturation(self):
        r = self.robot; r.cfg.domain_rand.randomize_motor_strength = True
        self.assertTrue(torch.equal(r._compute_torques(torch.zeros(2,12)), torch.ones(2,12)*40))
        self.assertTrue(torch.equal(r._compute_torques(torch.ones(2,12)*6), torch.ones(2,12)*100))
        self.assertTrue(bool((r._compute_torques(torch.ones(2,12)*100) <= 120).all()))
        r.cfg.domain_rand.randomize_motor_strength = False
        self.assertTrue(torch.equal(r._compute_torques(torch.zeros(2,12)), torch.ones(2,12)*80))

    def test_noise_and_terminal_observations(self):
        r = self.robot; clean, clean_priv = r._ten_f_observations()
        r.add_noise = True; torch.manual_seed(1)
        noisy, noisy_priv = r._ten_f_observations()
        self.assertFalse(torch.equal(clean[:,3:33], noisy[:,3:33]))
        self.assertTrue(torch.equal(clean[:,45],noisy[:,45]))
        self.assertTrue(torch.equal(noisy, noisy_priv[:,:46]))
        self.assertFalse(torch.equal(clean_priv[:,52:],noisy_priv[:,52:]))
        r.compute_observations(); self.assertEqual(tuple(r.obs_buf.shape),(2,276))
        self.assertEqual(tuple(r.compute_termination_observations(torch.tensor([1])).shape),(1,239))
        r.add_noise=False
        self.assertTrue(torch.equal(r._ten_f_observations()[1],clean_priv))

    def test_reward_alias(self):
        r=self.robot; r.feet_indices=torch.tensor([0,1,2,3])
        r.contact_forces=torch.zeros(2,4,3);r.contact_forces[1,0,0]=10
        self.assertTrue(torch.equal(r._reward_feet_stumble(),torch.tensor([False,True])))


if __name__ == '__main__':
    unittest.main()
