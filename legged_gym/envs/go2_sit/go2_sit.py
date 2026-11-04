"""Phase-conditioned, position-controlled Go2 stand-up and return task."""

import numpy as np
import torch
from isaacgym import gymtorch

from .biped_base_config import Go2BipedStandCfg

from .biped_base import Go2BipedStand


class Go2BipedCycle(Go2BipedStand):
    def _process_rigid_body_props(self, props, env_id):
        props = super()._process_rigid_body_props(props, env_id)
        if self.cfg.domain_rand.randomize_center:
            low, high = self.cfg.domain_rand.added_center_range
            props[0].com.x += np.random.uniform(low, high)
            props[0].com.y += np.random.uniform(low, high)
        return props

    def __init__(self, cfg, sim_params, physics_engine, sim_device, headless):
        super().__init__(cfg, sim_params, physics_engine, sim_device, headless)
        self.biped_dof_pos = torch.tensor(
            [cfg.init_state.biped_joint_angles[name] for name in self.dof_names],
            device=self.device, dtype=torch.float,
        ).unsqueeze(0)
        self.reset_dof_pos = self.default_dof_pos.clone()
        self.push_dof_pos = self.reset_dof_pos.clone()
        for index, name in enumerate(self.dof_names):
            if name in cfg.motion.push_joint_angles:
                self.push_dof_pos[0, index] = cfg.motion.push_joint_angles[name]
        self.random_hold_training = cfg.motion.random_hold_training
        self.episode_age_buf = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.quad_wait_steps = torch.zeros_like(self.episode_age_buf)
        self.biped_wait_steps = torch.zeros_like(self.episode_age_buf)
        self.initial_biped = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        if self.random_hold_training:
            self._sample_hold_steps(torch.arange(self.num_envs, device=self.device))
        self._motion_targets()

    def _sample_hold_steps(self, env_ids):
        motion = self.cfg.motion
        for target, seconds in (
            (self.quad_wait_steps, motion.quad_wait_range_s),
            (self.biped_wait_steps, motion.biped_wait_range_s),
        ):
            low, high = (int(round(value / self.dt)) for value in seconds)
            target[env_ids] = torch.randint(low, high + 1, (len(env_ids),), device=self.device)

    def _training_phase_steps(self):
        """Pause at the same quad/biped observations used by SPACE playback."""
        motion = self.cfg.motion
        tick = lambda seconds: int(round(seconds / self.dt))
        rise_start = tick(motion.quad_hold_s)
        rise_steps = tick(motion.rise_s)
        biped_start = rise_start + rise_steps
        lower_start = biped_start + tick(motion.biped_hold_s)
        lower_steps = tick(motion.lower_s)
        lower_end = lower_start + lower_steps
        phase_end = tick(motion.phase_duration_s)
        age = self.episode_age_buf

        rise_age = age - self.quad_wait_steps
        biped_age = rise_age - rise_steps
        lower_age = biped_age - self.biped_wait_steps
        phase = torch.where(
            rise_age < 0, 0,
            torch.where(
                biped_age < 0, rise_start + rise_age,
                torch.where(
                    lower_age < 0,
                    torch.clamp(biped_start + biped_age, max=lower_start - 1),
                    torch.where(lower_age < lower_steps,
                                lower_start + lower_age,
                                torch.clamp(lower_end + lower_age - lower_steps,
                                            max=phase_end)),
                ),
            ),
        )

        # A quarter of resets start in the standing pose to practice balance
        # and the return transition without repeating the rise every time.
        stand_start = tick(motion.quad_hold_s + motion.rise_s + 0.5)
        stand_biped_age = age + stand_start - biped_start
        stand_lower_age = stand_biped_age - self.biped_wait_steps
        stand_phase = torch.where(
            stand_lower_age < 0,
            torch.clamp(biped_start + stand_biped_age, max=lower_start - 1),
            torch.where(stand_lower_age < lower_steps,
                        lower_start + stand_lower_age,
                        torch.clamp(lower_end + stand_lower_age - lower_steps,
                                    max=phase_end)),
        )
        return torch.where(self.initial_biped, stand_phase, phase)

    def post_physics_step(self):
        if self.random_hold_training:
            self.episode_age_buf += 1
            # The parent increments this counter before rewards and observations.
            self.episode_length_buf[:] = self._training_phase_steps() - 1
        super().post_physics_step()

    @staticmethod
    def _ease(value):
        value = torch.clamp(value, 0.0, 1.0)
        return value * value * (3.0 - 2.0 * value)

    def _motion_targets(self):
        motion = self.cfg.motion
        t = self.episode_length_buf.float() * self.dt
        rise = self._ease((t - motion.quad_hold_s) / motion.rise_s)
        lower_start = motion.quad_hold_s + motion.rise_s + motion.biped_hold_s
        lower = self._ease((t - lower_start) / motion.lower_s)
        self.biped_blend = rise * (1.0 - lower)
        ordinary_reference = self.reset_dof_pos + self.biped_blend[:, None] * (
            self.biped_dof_pos - self.reset_dof_pos
        )
        push_in = self._ease((t - motion.quad_hold_s) / 0.5)
        push_out = self._ease((t - motion.quad_hold_s - 0.7) / 0.7)
        push_weight = push_in * (1.0 - push_out)
        self.reference_dof_pos = ordinary_reference + push_weight[:, None] * (
            self.push_dof_pos - ordinary_reference
        )
        angle = motion.biped_pitch * self.biped_blend
        self.reference_gravity = torch.stack((
            torch.sin(angle), torch.zeros_like(angle), -torch.cos(angle)
        ), dim=1)
        self.reference_height = (
            motion.quad_height
            + (motion.biped_height - motion.quad_height) * self.biped_blend
        )
        self.phase = torch.clamp(t / motion.phase_duration_s, max=1.0)

    def _compute_poses(self, actions):
        # Keep the learned action as a residual over a continuous position
        # reference. PhysX owns the PD drive and URDF effort constraints.
        self._motion_targets()
        target = self.reference_dof_pos + self.cfg.control.action_scale * actions
        return torch.clamp(target, self.dof_pos_limits[:, 0], self.dof_pos_limits[:, 1])

    def reset_idx(self, env_ids):
        super().reset_idx(env_ids)
        if len(env_ids):
            self.randomize_dof_props(env_ids)
            self._refresh_actor_dof_props(env_ids)
            self.env_delay_steps[env_ids] = torch.randint(
                0, self.cfg.control.max_delay_steps + 1,
                (len(env_ids),), device=self.device,
            )
            if self.random_hold_training:
                self.episode_age_buf[env_ids] = 0
                self._sample_hold_steps(env_ids)
                self.initial_biped[env_ids] = False
            chance = self.cfg.motion.biped_reset_probability
            stand_ids = env_ids[torch.rand(len(env_ids), device=self.device) < chance]
            if len(stand_ids):
                if self.random_hold_training:
                    self.initial_biped[stand_ids] = True
                pose = Go2BipedStandCfg.init_state
                self.dof_pos[stand_ids] = self.biped_dof_pos
                self.dof_vel[stand_ids] = 0.0
                self.root_states[stand_ids, :3] = self.env_origins[stand_ids]
                self.root_states[stand_ids, 2] += pose.pos[2]
                self.root_states[stand_ids, 3:7] = torch.tensor(
                    pose.rot, dtype=torch.float, device=self.device
                )
                self.root_states[stand_ids, 7:13] = 0.0
                self.initial_root_states[stand_ids] = self.root_states[stand_ids]
                self.episode_length_buf[stand_ids] = int(round(
                    (self.cfg.motion.quad_hold_s + self.cfg.motion.rise_s + 0.5)
                    / self.dt
                ))
                ids = stand_ids.to(dtype=torch.int32)
                self.gym.set_dof_state_tensor_indexed(
                    self.sim, gymtorch.unwrap_tensor(self.dof_state),
                    gymtorch.unwrap_tensor(ids), len(ids),
                )
                self.gym.set_actor_root_state_tensor_indexed(
                    self.sim, gymtorch.unwrap_tensor(self.root_states),
                    gymtorch.unwrap_tensor(ids), len(ids),
                )
            self._motion_targets()

    def compute_observations(self):
        self._motion_targets()
        super().compute_observations()
        # The warm-start standing actor was trained on q - standing_default.
        # Use q - current_reference at every phase so its first 42 inputs have
        # the same meaning when the cycle reaches the standing segment.
        shift = (self.reference_dof_pos - self.reset_dof_pos) * self.obs_scales.dof_pos
        self.obs_buf[:, 6:18] -= shift
        self.privileged_obs_buf[:, 6:18] -= shift
        command = torch.cat((
            self.reference_dof_pos - self.reset_dof_pos,
            self.biped_blend[:, None],
            self.phase[:, None],
        ), dim=1)
        self.obs_buf = torch.cat((self.obs_buf, command), dim=1)
        self.privileged_obs_buf = torch.cat((self.privileged_obs_buf, command), dim=1)

    def check_termination(self):
        self._motion_targets()
        orientation_error = torch.linalg.vector_norm(
            self.projected_gravity - self.reference_gravity, dim=1
        )
        elapsed = self.episode_age_buf if self.random_hold_training else self.episode_length_buf
        self.time_out_buf = elapsed >= self.max_episode_length
        self.reset_buf = (
            self.time_out_buf
            | (self.root_states[:, 2] < self.cfg.motion.min_body_height)
            | (orientation_error > self.cfg.rewards.max_tilt_error)
        )

    def _reward_orientation_tracking(self):
        error = torch.square(self.projected_gravity - self.reference_gravity).sum(dim=1)
        return torch.exp(-2.0 * error)

    def _reward_height_tracking(self):
        error = torch.square(self.root_states[:, 2] - self.reference_height)
        return torch.exp(-25.0 * error)

    def _reward_pose_tracking(self):
        error = torch.square(self.dof_pos - self.reference_dof_pos).mean(dim=1)
        return torch.exp(-3.0 * error)

    def _reward_quad_default_pose(self):
        t = self.episode_length_buf.float() * self.dt
        lower_start = (self.cfg.motion.quad_hold_s + self.cfg.motion.rise_s
                       + self.cfg.motion.biped_hold_s)
        weight = torch.where(t < self.cfg.motion.quad_hold_s,
                             torch.ones_like(t),
                             (1.0 - self.biped_blend) * (t >= lower_start).float())
        error = torch.square(self.dof_pos - self.reset_dof_pos).mean(dim=1)
        return weight * torch.exp(-12.0 * error)

    def _reward_contact_pattern(self):
        rear = (self.contact_forces[:, self.rear_feet, 2] > 3.0).float()
        front_force = self.contact_forces[:, self.front_feet, 2]
        front_contact = (front_force > 3.0).float()
        front_height = self.rigid_body_state[:, self.front_feet, 2]
        front_clear = torch.clamp(
            front_height / self.cfg.motion.front_clearance, 0.0, 1.0
        )
        quad = front_contact.mean(dim=1) * rear.mean(dim=1)
        biped = (
            rear.prod(dim=1)
            * (1.0 - front_contact).prod(dim=1)
            * front_clear.min(dim=1).values
        )
        return (1.0 - self.biped_blend) * quad + self.biped_blend * biped

    def _reward_front_clearance(self):
        return super()._reward_front_clearance() * self.biped_blend

    def _reward_front_contacts(self):
        return super()._reward_front_contacts() * self.biped_blend

    def _reward_stillness(self):
        t = self.episode_length_buf.float() * self.dt
        motion = self.cfg.motion
        in_hold = (
            (t < motion.quad_hold_s)
            | ((t >= motion.quad_hold_s + motion.rise_s)
               & (t < motion.quad_hold_s + motion.rise_s + motion.biped_hold_s))
            | (t >= motion.quad_hold_s + motion.rise_s
               + motion.biped_hold_s + motion.lower_s)
        )
        return super()._reward_stillness() * in_hold.float()

    def _reward_body_contacts(self):
        # Front limbs can support the robot during transitions. Penalize only
        # base and head collisions throughout the cycle.
        names = {name: index for index, name in enumerate(self.body_names)}
        body = [names[name] for name in ("base", "Head_upper", "Head_lower")]
        forces = torch.linalg.vector_norm(self.contact_forces[:, body], dim=2)
        return (forces > 5.0).float().sum(dim=1)
