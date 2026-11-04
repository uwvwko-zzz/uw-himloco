"""Static rear-foot balance for Go2 with position targets and Isaac Gym PD."""

import torch

from isaacgym import gymtorch
from isaacgym.torch_utils import quat_rotate_inverse

from legged_gym.envs.go2.go2 import Go2


class Go2BipedStand(Go2):
    def __init__(self, cfg, sim_params, physics_engine, sim_device, headless):
        super().__init__(cfg, sim_params, physics_engine, sim_device, headless)
        self.max_episode_length = int(round(self.max_episode_length_s / self.dt))
        names = {name: index for index, name in enumerate(self.body_names)}
        self.rear_feet = torch.tensor(
            [names["RL_foot"], names["RR_foot"]], device=self.device
        )
        self.front_feet = torch.tensor(
            [names["FL_foot"], names["FR_foot"]], device=self.device
        )
        unwanted = [
            name for name in self.body_names
            if name in {"base", "Head_upper", "Head_lower"}
            or (name.startswith(("FL_", "FR_")) and "foot" not in name)
        ]
        self.unwanted_bodies = torch.tensor(
            [names[name] for name in unwanted], device=self.device
        )

    def _compute_poses(self, actions):
        # Isaac Gym's position drive supplies the PD torque. No custom torque
        # envelope is applied; the URDF effort limit remains in the drive.
        target = self.default_dof_pos + self.cfg.control.action_scale * actions
        return torch.clamp(target, self.dof_pos_limits[:, 0], self.dof_pos_limits[:, 1])

    def _reset_dofs(self, env_ids):
        if len(env_ids) == 0:
            return
        noise = 0.04 * (2.0 * torch.rand(len(env_ids), self.num_dof, device=self.device) - 1.0)
        self.dof_pos[env_ids] = torch.clamp(
            self.default_dof_pos + noise,
            self.dof_pos_limits[:, 0], self.dof_pos_limits[:, 1],
        )
        self.dof_vel[env_ids] = 0.0
        ids = env_ids.to(dtype=torch.int32)
        self.gym.set_dof_state_tensor_indexed(
            self.sim, gymtorch.unwrap_tensor(self.dof_state),
            gymtorch.unwrap_tensor(ids), len(ids),
        )

    def _reset_root_states(self, env_ids):
        if len(env_ids) == 0:
            return
        self.root_states[env_ids] = self.base_init_state
        self.root_states[env_ids, :3] += self.env_origins[env_ids]
        self.root_states[env_ids, 2] += 0.01 * (
            2.0 * torch.rand(len(env_ids), device=self.device) - 1.0
        )
        self.root_states[env_ids, 7:13] = 0.0
        self.initial_root_states[env_ids] = self.root_states[env_ids]
        ids = env_ids.to(dtype=torch.int32)
        self.gym.set_actor_root_state_tensor_indexed(
            self.sim, gymtorch.unwrap_tensor(self.root_states),
            gymtorch.unwrap_tensor(ids), len(ids),
        )

    def reset_idx(self, env_ids):
        if len(env_ids) == 0:
            return
        self._reset_dofs(env_ids)
        self._reset_root_states(env_ids)
        self.extras["episode"] = {}
        for name, sums in self.episode_sums.items():
            self.extras["episode"]["rew_" + name] = sums[env_ids].mean() / self.max_episode_length_s
            sums[env_ids] = 0.0
        self.episode_length_buf[env_ids] = 0
        self.reset_buf[env_ids] = 1
        self.actions[env_ids] = 0.0
        self.last_actions[env_ids] = 0.0
        self.last_actions_2[env_ids] = 0.0
        self.action_buffer[:, env_ids] = 0.0
        self.last_dof_vel[env_ids] = 0.0
        self.target_poses[env_ids] = self.default_dof_pos

    def post_physics_step(self):
        self.extras = {}
        self.gym.refresh_actor_root_state_tensor(self.sim)
        self.gym.refresh_net_contact_force_tensor(self.sim)
        self.gym.refresh_rigid_body_state_tensor(self.sim)
        self.gym.refresh_dof_force_tensor(self.sim)
        self.episode_length_buf += 1
        self.common_step_counter += 1
        self.base_quat[:] = self.root_states[:, 3:7]
        self.base_lin_vel[:] = quat_rotate_inverse(self.base_quat, self.root_states[:, 7:10])
        self.base_ang_vel[:] = quat_rotate_inverse(self.base_quat, self.root_states[:, 10:13])
        self.projected_gravity[:] = quat_rotate_inverse(self.base_quat, self.gravity_vec)
        self.feet_pos[:] = self.rigid_body_state[:, self.feet_indices, :3]
        self.check_termination()
        self.compute_reward()
        done_ids = self.reset_buf.nonzero(as_tuple=False).flatten()
        if self.cfg.env.send_timeouts:
            self.extras["time_outs"] = self.time_out_buf.clone()
        self.reset_idx(done_ids)
        self.compute_observations()
        self.last_actions[:] = self.actions
        self.last_dof_vel[:] = self.dof_vel

    def check_termination(self):
        target = self.cfg.rewards
        tilt_error = torch.linalg.vector_norm(
            self.projected_gravity[:, (0, 2)]
            - self.projected_gravity.new_tensor((target.target_gravity_x, target.target_gravity_z)),
            dim=1,
        )
        self.time_out_buf = self.episode_length_buf >= self.max_episode_length
        self.reset_buf = (
            self.time_out_buf
            | (self.root_states[:, 2] < target.fall_height)
            | (tilt_error > target.max_tilt_error)
        )

    def compute_observations(self):
        sensor = torch.cat((
            self.base_ang_vel * self.obs_scales.ang_vel,
            self.projected_gravity,
            (self.dof_pos - self.default_dof_pos) * self.obs_scales.dof_pos,
            self.dof_vel * self.obs_scales.dof_vel,
        ), dim=1)
        actor_sensor = sensor.clone()
        if self.cfg.noise.add_noise:
            scale = self.cfg.noise.noise_scales
            amplitude = torch.tensor(
                [scale.ang_vel * self.obs_scales.ang_vel] * 3
                + [scale.gravity] * 3
                + [scale.dof_pos * self.obs_scales.dof_pos] * 12
                + [scale.dof_vel * self.obs_scales.dof_vel] * 12,
                device=self.device,
            )
            actor_sensor += (2.0 * torch.rand_like(actor_sensor) - 1.0) * amplitude
        self.obs_buf = torch.cat((actor_sensor, self.actions), dim=1)
        self.privileged_obs_buf = torch.cat((
            sensor, self.actions, self.base_lin_vel, self.root_states[:, 2:3]
        ), dim=1)

    def _reward_upright(self):
        target = self.cfg.rewards
        error = torch.square(self.projected_gravity[:, 0] - target.target_gravity_x)
        error += torch.square(self.projected_gravity[:, 2] - target.target_gravity_z)
        error += torch.square(self.projected_gravity[:, 1])
        return torch.exp(-8.0 * error)

    def _reward_height(self):
        return torch.exp(-30.0 * torch.square(
            self.root_states[:, 2] - self.cfg.rewards.target_height
        ))

    def _reward_rear_contacts(self):
        force = self.contact_forces[:, self.rear_feet, 2]
        return (force > self.cfg.rewards.rear_contact_force).float().mean(dim=1)

    def _reward_front_clearance(self):
        height = self.rigid_body_state[:, self.front_feet, 2]
        return torch.clamp(height / self.cfg.rewards.front_clearance, 0.0, 1.0).mean(dim=1)

    def _reward_stillness(self):
        speed = torch.square(self.root_states[:, 7:13]).sum(dim=1)
        return torch.exp(-2.0 * speed)

    def _reward_nominal_pose(self):
        error = torch.square(self.dof_pos - self.default_dof_pos).mean(dim=1)
        return torch.exp(-4.0 * error)

    def _reward_front_contacts(self):
        return (self.contact_forces[:, self.front_feet, 2] > 2.0).float().sum(dim=1)

    def _reward_body_contacts(self):
        force = torch.linalg.vector_norm(self.contact_forces[:, self.unwanted_bodies], dim=2)
        return (force > 5.0).float().sum(dim=1)
