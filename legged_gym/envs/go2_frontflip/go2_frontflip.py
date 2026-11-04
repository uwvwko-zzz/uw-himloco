import torch

from isaacgym.torch_utils import quat_from_angle_axis, quat_rotate_inverse

from legged_gym.envs.go2_backflip.go2_backflip import Go2Backflip


class Go2Frontflip(Go2Backflip):
    """Front-flip variant of the phase-conditioned Go2 backflip task.

    The parent task defines backward rotation as ``-body_pitch_rate``.  This
    variant keeps separate forward-rotation state and replaces the generic flip
    buffers immediately before rewards are evaluated.  Consequently the
    parent's dynamics randomization, safety curriculum, observations and
    landing-recovery rewards remain unchanged.
    """

    def _init_custom_buffers__(self):
        super()._init_custom_buffers__()
        self.front_flip_angle = torch.zeros(self.num_envs, device=self.device)
        self.front_max_flip_angle = torch.zeros(
            self.num_envs, device=self.device
        )
        self.front_flip_completed = torch.zeros(
            self.num_envs, dtype=torch.bool, device=self.device
        )
        self.front_flip_success = torch.zeros(
            self.num_envs, dtype=torch.bool, device=self.device
        )

    def reset_idx(self, env_ids):
        super().reset_idx(env_ids)
        if len(env_ids) == 0 or not hasattr(self, "front_flip_angle"):
            return
        self.front_flip_angle[env_ids] = 0.0
        self.front_max_flip_angle[env_ids] = 0.0
        self.front_flip_completed[env_ids] = False
        self.front_flip_success[env_ids] = False

    def compute_reward(self):
        """Replace backward progress with signed forward rotation progress."""
        previous_max = self.front_max_flip_angle.clone()
        forward_pitch_rate = torch.clamp(
            self.base_ang_vel[:, 1],
            min=-self.cfg.rewards.flip_angle_rate_clip,
            max=self.cfg.rewards.flip_angle_rate_clip,
        )
        self.front_flip_angle += forward_pitch_rate * self.dt
        self.front_max_flip_angle = torch.maximum(
            self.front_max_flip_angle, self.front_flip_angle
        )

        self.flip_angle[:] = self.front_flip_angle
        self.max_flip_angle[:] = self.front_max_flip_angle
        self.rotation_progress_step[:] = torch.clamp(
            self.front_max_flip_angle - previous_max, min=0.0
        )
        self.just_completed[:] = (
            (~self.front_flip_completed)
            & (
                self.front_max_flip_angle
                >= self.cfg.rewards.flip_completion_angle
            )
        )
        self.front_flip_completed |= self.just_completed
        self.flip_completed[:] = self.front_flip_completed

        feet_contact_count = torch.sum(
            torch.norm(
                self.contact_forces[:, self.feet_indices, :], dim=-1
            )
            > self.cfg.rewards.recovery_contact_force,
            dim=1,
        )
        pose_error = torch.max(
            torch.abs(self.dof_pos - self.default_dof_pos), dim=1
        ).values
        success_now = (
            self.front_flip_completed
            & (
                self.front_max_flip_angle
                >= self.cfg.rewards.flip_success_angle
            )
            & (self._time() >= self.cfg.rewards.landing_start)
            & (
                -self.projected_gravity[:, 2]
                >= self.cfg.rewards.recovery_upright_cos
            )
            & (
                self.root_states[:, 2]
                >= self.cfg.rewards.recovery_min_height
            )
            & (
                torch.abs(self.base_ang_vel[:, 1])
                <= self.cfg.rewards.recovery_max_pitch_rate
            )
            & (pose_error <= self.cfg.rewards.recovery_pose_error)
            & (feet_contact_count >= 3)
        )
        self.just_succeeded[:] = (~self.front_flip_success) & success_now
        self.front_flip_success |= self.just_succeeded
        self.flip_success[:] = self.front_flip_success

        super().compute_reward()

    def _reward_ang_vel_y(self):
        value = torch.clamp(
            self.base_ang_vel[:, 1],
            -self.cfg.rewards.max_pitch_rate,
            self.cfg.rewards.max_pitch_rate,
        )
        active = (
            (self._time() > self.cfg.rewards.takeoff_start)
            & (self._time() < self.cfg.rewards.rotation_end)
            & (~self.front_flip_completed)
        )
        return value * active

    def _reward_rotation_progress(self):
        """Reward at most the first revolution, never continued over-rotation.

        The inherited reward pays every newly reached pitch angle forever.
        That makes a 9-rad crash more profitable than braking near 2*pi.  Cap
        the dense progress at the completion threshold; the one-shot success
        reward then determines whether the completed rotation is useful.
        """
        previous_max = self.front_max_flip_angle - self.rotation_progress_step
        remaining = torch.clamp(
            self.cfg.rewards.flip_completion_angle - previous_max,
            min=0.0,
        )
        return torch.minimum(self.rotation_progress_step, remaining)

    def _reward_rotation_brake(self):
        """Penalize residual pitch rate after one forward revolution."""
        # Start braking immediately at completion. Waiting until rotation_end
        # allowed the MuJoCo trajectory to drift from 2*pi to 6.62 rad.
        active = self.front_flip_completed
        normalized_rate = torch.clamp(
            self.base_ang_vel[:, 1] / self.cfg.rewards.max_pitch_rate,
            min=-2.0,
            max=2.0,
        )
        return torch.square(normalized_rate) * active.float()

    def _reward_front_apex_height(self):
        """Reward enough flight clearance for a forward head-over-feet arc."""
        height_error = (
            self.root_states[:, 2] - self.cfg.rewards.front_apex_target
        )
        reward = torch.exp(
            -torch.square(height_error)
            / (self.cfg.rewards.front_apex_sigma ** 2)
        )
        active = (
            (self._time() >= self.cfg.rewards.front_apex_start)
            & (self._time() <= self.cfg.rewards.front_apex_end)
        )
        return reward * active.float()

    def _reward_orientation_control(self):
        phase = torch.clamp(
            self._time() - self.cfg.rewards.takeoff_start, 0.0, 0.5
        )
        desired_angle = 4.0 * torch.pi * phase
        axis = torch.zeros((self.num_envs, 3), device=self.device)
        axis[:, 1] = 1.0
        desired_quat = quat_from_angle_axis(desired_angle, axis)
        desired_gravity = quat_rotate_inverse(
            desired_quat, self.gravity_vec
        )
        return torch.square(
            self.projected_gravity - desired_gravity
        ).sum(dim=1)
