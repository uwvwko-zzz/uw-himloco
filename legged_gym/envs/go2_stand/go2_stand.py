"""Foot-only rear-leg standing and commanded locomotion for Go2."""
import numpy as np
import torch
from isaacgym import gymapi, gymtorch
from isaacgym.torch_utils import quat_rotate_inverse
from legged_gym.envs.go2_sit.biped_base import Go2BipedStand as Go2BipedSit
from .math_utils import horizontal_frame, ease, gait_targets, center_of_mass, pressure_center
from go2_stand_control import shape_target


class Go2Stand(Go2BipedSit):
    def __init__(self, cfg, sim_params, physics_engine, sim_device, headless):
        if cfg.env.num_observations != 196 or cfg.env.num_privileged_obs != 58:
            raise ValueError("Stand expects 196 actor observations / 58 critic observations")
        if not 0.5 < cfg.motion.duty_factor < 1.0:
            raise ValueError("Duty factor must allow alternating swing and double support")
        if cfg.control.control_type not in ("P", "POSE"):
            raise ValueError("Stand supports explicit PD (P) or legacy POSE checkpoints")
        if cfg.control.control_type == "POSE" and cfg.control.max_delay_steps != 0:
            raise ValueError("Legacy POSE checkpoints require zero delay")
        if cfg.control.control_type == "P" and getattr(cfg.control, "delay_unit", None) != "physics":
            raise ValueError("Explicit stand PD delays must be measured in physics steps")
        self._body_mass_rows = []
        self._body_com_rows = []
        super().__init__(cfg, sim_params, physics_engine, sim_device, headless)
        self.body_masses = torch.tensor(self._body_mass_rows, device=self.device)
        self.body_local_com = torch.tensor(self._body_com_rows, device=self.device)
        del self._body_mass_rows, self._body_com_rows
        self.stand_dof_pos = self.default_dof_pos.clone()
        self.rear_hip_ids = [self.dof_names.index(name) for name in ('RL_hip_joint', 'RR_hip_joint')]
        self.quad_dof_pos = torch.tensor(
            [cfg.motion.quad_joint_angles[name] for name in self.dof_names],
            device=self.device, dtype=torch.float).unsqueeze(0)
        profile = getattr(cfg.motion, "reference_profile", None)
        self.profile_progress = self.profile_values = None
        if profile:
            order = [profile["joint_names"].index(name) for name in self.dof_names]
            angles = np.asarray(profile["joint_angles"])[:, order]
            values = np.column_stack((angles, profile["heights"], profile["pitches"],
                                      profile["root_x"], profile["com_offsets"], profile["front_clearances"]))
            self.profile_progress = torch.tensor(profile["progress"], device=self.device, dtype=torch.float)
            self.profile_values = torch.tensor(values, device=self.device, dtype=torch.float)
        self.target_queue = self.default_dof_pos.expand(
            cfg.control.max_delay_steps + 1, self.num_envs, -1).clone()
        self.filtered_target = self.target_queue[0].clone()
        self.previous_motor_torque = torch.zeros_like(self.filtered_target)
        self.torque_history_valid = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.torque_change_cost = torch.zeros(self.num_envs, device=self.device)
        self.torque_excess_cost = torch.zeros_like(self.torque_change_cost)
        self.target_change_cost = torch.zeros_like(self.torque_change_cost)
        self.motor_delay_steps = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self._motor_env_ids = torch.arange(self.num_envs, device=self.device)
        self.randomize_dof_props(self._motor_env_ids)
        # Every rigid body except the two rear feet is forbidden in upright phases.
        rear_names = {"RL_foot", "RR_foot"}
        self.forbidden_bodies = torch.tensor(
            [i for i, name in enumerate(self.body_names) if name not in rear_names],
            device=self.device, dtype=torch.long)
        self.nonfoot_bodies = torch.tensor(
            [i for i, name in enumerate(self.body_names)
             if name not in {"FL_foot", "FR_foot", "RL_foot", "RR_foot"}],
            device=self.device, dtype=torch.long)
        self.core_bodies = torch.tensor(
            [i for i, name in enumerate(self.body_names)
             if name in {"base", "Head_upper", "Head_lower"}],
            device=self.device, dtype=torch.long)
        self.history = torch.zeros(self.num_envs, 4, 49, device=self.device)
        self.history_dirty = torch.ones(self.num_envs, device=self.device, dtype=torch.bool)
        sensor_steps = getattr(cfg.domain_rand, 'max_observation_delay_steps', 0)
        self.sensor_queue = torch.zeros(sensor_steps + 1, self.num_envs, 30, device=self.device)
        self.sensor_delay_steps = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self._sensor_queue_step = None
        self.randomize_dof_props(self._motor_env_ids)
        self.forbidden_steps = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
        self.last_command_sample = torch.zeros_like(self.forbidden_steps)
        self.external_commands = False
        self.final_reward_scales = self.reward_scales.copy()
        self.commands[:, :] = 0.0
        self._resample_stand_commands(torch.arange(self.num_envs, device=self.device))
        self._update_task_state()

    def _init_buffers(self):
        super()._init_buffers()
        if self.cfg.control.control_type == "P":
            self.target_poses = torch.zeros_like(self.dof_pos)

    def _init_custom_buffers__(self):
        super()._init_custom_buffers__()
        self.joint_coulomb = torch.zeros(self.num_envs, self.num_actions, device=self.device)
        self.joint_viscous = torch.zeros_like(self.joint_coulomb)
        self.reset_phase_steps = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.pending_reset_steps = torch.zeros_like(self.reset_phase_steps)

    def _process_dof_props(self, props, env_id):
        props = super()._process_dof_props(props, env_id)
        if self.cfg.control.control_type == "P":
            props["driveMode"] = gymapi.DOF_MODE_EFFORT
            props["stiffness"] = props["damping"] = props["friction"] = 0.0
            if getattr(self.cfg.asset, "disable_joint_speed_constraint", False):
                props["velocity"] = 1e6
            # Passive friction is modelled explicitly, so it is not applied twice.
        if getattr(self.cfg.domain_rand, 'randomize_armature', False):
            if 'armature' not in props.dtype.names:
                raise ValueError('Isaac DOF properties do not expose armature')
            lo, hi = self.cfg.domain_rand.armature_range
            props['armature'] = np.random.uniform(lo, hi, len(props))
        return props

    def _process_rigid_shape_props(self, props, env_id):
        props = super()._process_rigid_shape_props(props, env_id)
        rand = self.cfg.domain_rand
        if rand.randomize_friction and getattr(rand, 'low_friction_probability', 0.) > 0:
            if env_id == 0:
                lo, hi = rand.low_friction_range
                low = lo + (hi - lo) * torch.rand_like(self.friction_coeffs)
                select = torch.rand_like(low) < rand.low_friction_probability
                self.friction_coeffs = torch.where(select, low, self.friction_coeffs)
            for prop in props:
                prop.friction = float(self.friction_coeffs[env_id].flatten()[0])
        return props

    def _refresh_actor_dof_props(self, env_ids):
        if self.cfg.control.control_type == "POSE":
            super()._refresh_actor_dof_props(env_ids)

    def randomize_dof_props(self, env_ids):
        if self.cfg.control.control_type == "POSE":
            return super().randomize_dof_props(env_ids)
        rand = self.cfg.domain_rand
        shape = (len(env_ids), self.num_actions)

        def sample(bounds):
            return bounds[0] + (bounds[1] - bounds[0]) * torch.rand(shape, device=self.device)

        strength = sample(rand.added_motor_strength) if rand.randomize_motor_strength else 1.0
        damping = sample(rand.damping_multiplier_range) if rand.randomize_damping else 1.0
        self.p_gains[env_ids] = self.cfg.control.stiffness["joint"] * strength
        self.d_gains[env_ids] = self.cfg.control.damping["joint"] * damping
        self.joint_coulomb[env_ids] = sample(rand.joint_coulomb_range) if rand.randomize_joint_friction else 0.0
        self.joint_viscous[env_ids] = sample(rand.joint_viscous_range) if rand.randomize_joint_friction else 0.0
        if hasattr(self, "motor_delay_steps"):
            if rand.randomize_lag_timesteps:
                self.motor_delay_steps[env_ids] = torch.randint(
                    0, self.cfg.control.max_delay_steps + 1, (len(env_ids),), device=self.device)
            else:
                self.motor_delay_steps[env_ids] = 0
        if hasattr(self, 'sensor_delay_steps'):
            self.sensor_delay_steps[env_ids] = (torch.randint(
                0, self.sensor_queue.shape[0], (len(env_ids),), device=self.device)
                if getattr(rand, 'randomize_observation_delay', False) else 0)

    def step(self, actions):
        self.torque_change_cost.zero_()
        self.torque_excess_cost.zero_()
        self.target_change_cost.zero_()
        # The action and reference phase stay fixed throughout a policy interval.
        # Cache their target; PD still uses fresh joint position/velocity each physics step.
        self._cached_policy_target = None
        self._in_policy_step = True
        try:
            return super().step(actions)
        finally:
            self._in_policy_step = False
            self._cached_policy_target = None

    def _reward_torque_change(self):
        return self.torque_change_cost / self.cfg.control.decimation * self._smoothness_mask()

    def _stand_hold_mask(self):
        m = self.cfg.motion
        if not m.cycle:
            return torch.ones_like(self.blend)
        t = self.episode_length_buf * self.dt
        start = m.quad_hold_s + m.rise_s + self.cfg.rewards.stand_settle_s
        end = m.quad_hold_s + m.rise_s + m.walk_s
        age = (self.episode_length_buf - self.reset_phase_steps) * self.dt
        return ((t > start) & (t < end) & (age > self.cfg.rewards.stand_settle_s)).float()

    def _reward_stand_action_smoothness(self):
        return super()._reward_action_rate() * self._stand_hold_mask()

    def _reward_stand_joint_acceleration(self):
        return super()._reward_dof_acc() * self._stand_hold_mask()

    def _reward_stand_torque_change(self):
        return self.torque_change_cost / self.cfg.control.decimation * self._stand_hold_mask()

    def _transition_mask(self):
        m = self.cfg.motion
        if not m.cycle:
            return torch.zeros_like(self.blend)
        t = self.episode_length_buf * self.dt
        rise_end = m.quad_hold_s + m.rise_s
        lower_start = rise_end + m.walk_s
        return (((t >= m.quad_hold_s) & (t < rise_end)) |
                ((t >= lower_start) & (t < lower_start + m.lower_s))).float()

    def _reward_transition_action_smoothness(self):
        return super()._reward_action_rate() * self._transition_mask()

    def _reward_transition_target_change(self):
        return self.target_change_cost * self._transition_mask()

    def _reward_transition_torque_excess(self):
        return self.torque_excess_cost / self.cfg.control.decimation * self._transition_mask()

    def _reward_pitch_rate_tracking(self):
        # Track the signed reference rate, rather than suppressing all rise motion.
        return (self.base_ang_vel[:, 1] - self.reference_pitch_rate).square() * self._transition_mask()

    def _reward_pitch_overshoot(self):
        pitch = torch.atan2(self.projected_gravity[:, 0], -self.projected_gravity[:, 2])
        excess = (self.reference_pitch - pitch - self.cfg.rewards.pitch_overshoot_margin).clamp(min=0)
        return excess.square() * self.blend

    def _reward_rear_hip_deviation(self):
        ids = self.rear_hip_ids
        excess = ((self.dof_pos[:, ids] - self.reference_dof_pos[:, ids]).abs()
                  - self.cfg.rewards.rear_hip_deviation_margin).clamp(min=0)
        return excess.square().sum(1) * self.blend

    def _reward_rear_load_imbalance(self):
        force = self.contact_forces[:, self.rear_feet, 2].clamp(min=0)
        total = force.sum(1)
        imbalance = (force[:, 0] - force[:, 1]).abs() / total.clamp(min=1.)
        excess = (imbalance - self.cfg.rewards.rear_load_imbalance_margin).clamp(min=0)
        return excess.square() * (total > 2 * self.cfg.rewards.contact_threshold) * self.blend

    def _smoothness_mask(self):
        if getattr(self.cfg.rewards, "smoothness_holds_only", False):
            # Do not punish the rapid weight transfer needed to lift/lower the front feet.
            return ((self.blend < 0.02) | (self.blend > 0.98)).float()
        return torch.ones_like(self.blend)

    def _reward_action_rate(self):
        return super()._reward_action_rate() * self._smoothness_mask()

    def _reward_dof_vel(self):
        return super()._reward_dof_vel() * self._smoothness_mask()

    def _reward_dof_acc(self):
        return super()._reward_dof_acc() * self._smoothness_mask()

    def _compute_torques(self, actions):
        # Called once per physics step, rather than once per policy step.
        fresh_target = True
        if getattr(self, "_in_policy_step", False):
            if self._cached_policy_target is None:
                self._cached_policy_target = self._compute_poses(actions)
            else:
                fresh_target = False
            raw_target = self._cached_policy_target
        else:
            raw_target = self._compute_poses(actions)
        physics_dt = self.sim_params.dt
        tau = getattr(self.cfg.control, "target_filter_tau_s", 0.0)
        max_velocity = getattr(self.cfg.control, "max_target_velocity", 0.0)
        policy_update = getattr(self.cfg.control, 'target_update_unit', 'physics') == 'policy'
        if not policy_update or fresh_target:
            previous = self.filtered_target.clone()
            self.filtered_target.copy_(shape_target(raw_target, previous,
                self.dt if policy_update else physics_dt, tau, max_velocity))
            self.target_change_cost += (self.filtered_target - previous).square().sum(dim=1)
        self.target_poses = self.filtered_target.clone()
        self.target_queue = torch.roll(self.target_queue, shifts=1, dims=0)
        self.target_queue[0] = self.target_poses
        target = self.target_queue[self.motor_delay_steps, self._motor_env_ids]
        motor = self.p_gains * (target - self.dof_pos) - self.d_gains * self.dof_vel
        self.torque_excess_cost += (motor.abs() / self.torque_limits - 1.).clamp(min=0).square().sum(dim=1)
        motor = torch.clamp(motor, -self.torque_limits, self.torque_limits)
        rate_scale = getattr(self.cfg.control, "torque_change_reference_dt", physics_dt) / physics_dt
        change = torch.sum(((motor - self.previous_motor_torque) * rate_scale / self.torque_limits) ** 2, dim=1)
        self.torque_change_cost += change * self.torque_history_valid
        self.previous_motor_torque.copy_(motor)
        self.torque_history_valid[:] = True
        # Mechanical joint friction acts after the motor's effort saturation.
        friction = self.joint_coulomb * torch.tanh(
            self.dof_vel / self.cfg.domain_rand.friction_velocity_scale)
        friction += self.joint_viscous * self.dof_vel
        return torch.clamp(motor - friction, -self.torque_limits, self.torque_limits)

    def _get_noise_scale_vec(self, cfg):
        # Noise is applied to the 49-D frame before history concatenation.
        self.add_noise = cfg.noise.add_noise
        return torch.zeros(self.num_obs, device=self.device), torch.zeros(
            self.num_privileged_obs, device=self.device)

    def _process_rigid_body_props(self, props, env_id):
        props = super()._process_rigid_body_props(props, env_id)
        if self.cfg.domain_rand.randomize_center:
            low, high = self.cfg.domain_rand.added_center_range
            props[0].com.x += np.random.uniform(low, high)
            props[0].com.y += np.random.uniform(low, high)
            props[0].com.z += np.random.uniform(low, high)
        # Store after all randomization, separately for every environment.
        self._body_mass_rows.append([p.mass for p in props])
        self._body_com_rows.append([[p.com.x, p.com.y, p.com.z] for p in props])
        return props

    def _resample_stand_commands(self, env_ids):
        if self.external_commands or len(env_ids) == 0:
            return
        cfg = self.cfg.commands
        self.commands[env_ids, :3] = 0.0
        if not cfg.balance_only:
            if getattr(cfg, "axis_aligned", False):
                # Isolate each skill while learning: forward/backward, lateral,
                # yaw, or stand. Avoid tiny commands that look like zero speed.
                category = torch.randint(0, 3, (len(env_ids),), device=self.device)
                warmup = cfg.command_warmup_steps
                ramp = max(1, cfg.command_ramp_steps)
                fraction = min(1.0, max(0.0, (self.common_step_counter - warmup) / ramp))
                moving_probability = (1.0 - cfg.standing_probability) * fraction
                moving = torch.rand(len(env_ids), device=self.device) < moving_probability
                names = ("lin_vel_x", "lin_vel_y", "ang_vel_yaw")
                for index, name in enumerate(names):
                    selected = env_ids[moving & (category == index)]
                    if len(selected) == 0:
                        continue
                    low, high = getattr(cfg.ranges, name)
                    minimum = cfg.min_command[index]
                    sign = torch.rand(len(selected), device=self.device) < 0.5
                    positive = minimum + (high - minimum) * torch.rand(len(selected), device=self.device)
                    negative = -minimum + (low + minimum) * torch.rand(len(selected), device=self.device)
                    self.commands[selected, index] = torch.where(sign, positive, negative)
            else:
                for index, name in enumerate(("lin_vel_x", "lin_vel_y", "ang_vel_yaw")):
                    low, high = getattr(cfg.ranges, name)
                    self.commands[env_ids, index] = low + (high - low) * torch.rand(
                        len(env_ids), device=self.device)
                stop = torch.rand(len(env_ids), device=self.device) < cfg.standing_probability
                self.commands[env_ids[stop], :3] = 0.0
        self.last_command_sample[env_ids] = self.episode_length_buf[env_ids]

    def set_commands(self, velocity):
        """Override random sampling for playback; clamp to training command ranges."""
        self.external_commands = True
        value = torch.as_tensor(velocity, device=self.device, dtype=torch.float)
        if value.shape != (3,):
            raise ValueError("Commands must be [forward, lateral, yaw_rate]")
        for i, name in enumerate(("lin_vel_x", "lin_vel_y", "ang_vel_yaw")):
            low, high = getattr(self.cfg.commands.ranges, name)
            self.commands[:, i] = value[i].clamp(low, high)

    def _curriculum_progress(self):
        cfg = self.cfg.curriculum
        if self.external_commands or not cfg.enabled:
            return 1.0
        return min(1.0, self.common_step_counter / max(1, cfg.ramp_steps))

    def _curriculum_value(self, initial, final):
        return initial + self._curriculum_progress() * (final - initial)

    def _blend_at(self, t):
        m = self.cfg.motion
        if not m.cycle:
            return torch.ones_like(t)
        rise = ease((t - m.quad_hold_s) / m.rise_s)
        lower_start = m.quad_hold_s + m.rise_s + m.walk_s
        return rise * (1.0 - ease((t - lower_start) / m.lower_s))

    def _profile_at(self, blend):
        index = torch.searchsorted(self.profile_progress, blend.contiguous(), right=True)
        index = index.clamp(1, len(self.profile_progress) - 1)
        low, high = self.profile_progress[index - 1], self.profile_progress[index]
        weight = ((blend - low) / (high - low)).clamp(0, 1)
        return self.profile_values[index - 1] + weight[:, None] * (
            self.profile_values[index] - self.profile_values[index - 1])

    def _motion_targets(self):
        m = self.cfg.motion
        t = self.episode_length_buf.float() * self.dt
        if m.cycle:
            lower_start = m.quad_hold_s + m.rise_s + m.walk_s
            self.blend = self._blend_at(t)
            self.walk_enabled = (t >= m.quad_hold_s + m.rise_s) & (t < lower_start)
        else:
            self.blend = torch.ones_like(t)
            self.walk_enabled = torch.ones_like(t, dtype=torch.bool)
        self.active_commands = self.commands[:, :3] * self.walk_enabled[:, None]
        self.reference_dof_pos = self.quad_dof_pos + self.blend[:, None] * (
            self.stand_dof_pos - self.quad_dof_pos)
        self.reference_height = m.quad_height + self.blend * (m.stand_height - m.quad_height)
        angle = m.stand_pitch * self.blend
        if self.profile_values is not None:
            profile = self._profile_at(self.blend)
            self.reference_dof_pos = profile[:, :12]
            self.reference_height, angle = profile[:, 12], profile[:, 13]
            self.reference_com_offset = profile[:, 15]
            self.reference_front_clearance = profile[:, 16]
        self.reference_gravity = torch.stack((torch.sin(angle), torch.zeros_like(angle),
                                               -torch.cos(angle)), dim=1)
        self.reference_pitch = angle
        if getattr(self.cfg.rewards.scales, 'pitch_rate_tracking', 0.) != 0:
            next_blend = self._blend_at(t + self.dt)
            next_angle = (self._profile_at(next_blend)[:, 13] if self.profile_values is not None
                          else m.stand_pitch * next_blend)
            self.reference_pitch_rate = (next_angle - angle) / self.dt
        self.moving = self.active_commands.norm(dim=1) > 0.05
        self.gait_phase = torch.remainder(t * m.gait_frequency, 1.0)
        self.expected_stance, envelope = gait_targets(
            self.gait_phase, self.moving, m.duty_factor)
        self.swing_height = m.foot_radius + envelope * m.swing_clearance
        self.phase = (t / self.max_episode_length_s).clamp(max=1.0)

    def _update_task_state(self):
        self.base_quat[:] = self.root_states[:, 3:7]
        self.base_ang_vel[:] = quat_rotate_inverse(self.base_quat, self.root_states[:, 10:13])
        self.base_lin_vel[:] = quat_rotate_inverse(self.base_quat, self.root_states[:, 7:10])
        self.projected_gravity[:] = quat_rotate_inverse(self.base_quat, self.gravity_vec)
        interval = max(1, int(round(self.cfg.commands.resampling_time / self.dt)))
        due = self.episode_length_buf - self.last_command_sample >= interval
        self._resample_stand_commands(due.nonzero(as_tuple=False).flatten())
        self._motion_targets()
        self.heading_velocity = horizontal_frame(self.root_states[:, 7:10], self.base_quat)
        self.world_yaw_rate = self.root_states[:, 12]
        self.com_world = center_of_mass(self.rigid_body_state, self.body_masses, self.body_local_com)
        rear_position = self.rigid_body_state[:, self.rear_feet, :3]
        rear_force = self.contact_forces[:, self.rear_feet, 2]
        self.cop_world, self.cop_valid = pressure_center(
            rear_position, rear_force, self.cfg.rewards.contact_threshold)
        self.com_cop = horizontal_frame(self.com_world - self.cop_world, self.base_quat)
        # Reset rigid-body tensors still belong to the preceding simulation step.
        # Never train an estimator using a preceding episode's labels.
        self.com_cop[self.history_dirty] = 0.0
        self.cop_valid[self.history_dirty] = False

    def _compute_poses(self, actions):
        self._motion_targets()
        residual = self.cfg.motion.quad_residual_scale
        scale = self.cfg.control.action_scale * (
            residual + (1.0 - residual) * self.blend[:, None])
        return (self.reference_dof_pos + scale * actions).clamp(
            self.dof_pos_limits[:, 0], self.dof_pos_limits[:, 1])

    def _reset_dofs(self, env_ids):
        reference = self.quad_dof_pos if self.cfg.motion.cycle else self.stand_dof_pos
        if self.profile_values is not None:
            reference = self._profile_at(self._blend_at(self.pending_reset_steps[env_ids].float() * self.dt))[:, :12]
        self.dof_pos[env_ids] = (reference + 0.02 * (2 * torch.rand(
            len(env_ids), self.num_dof, device=self.device) - 1)).clamp(
                self.dof_pos_limits[:, 0], self.dof_pos_limits[:, 1])
        self.dof_vel[env_ids] = 0.0
        if getattr(self.cfg.curriculum, 'focus_rise', False) and not self.external_commands:
            late = self.pending_reset_steps[env_ids] > 0
            amplitude = self.cfg.curriculum.rise_reset_joint_velocity * self._curriculum_progress()
            self.dof_vel[env_ids] = (2 * torch.rand_like(self.dof_vel[env_ids]) - 1) * amplitude * late[:, None]
        ids = env_ids.to(torch.int32)
        self.gym.set_dof_state_tensor_indexed(self.sim, gymtorch.unwrap_tensor(self.dof_state),
                                              gymtorch.unwrap_tensor(ids), len(ids))

    def _reset_root_states(self, env_ids):
        super()._reset_root_states(env_ids)
        if self.cfg.motion.cycle:
            self.root_states[env_ids, 2] = self.env_origins[env_ids, 2] + self.cfg.motion.quad_height
            self.root_states[env_ids, 3:7] = self.root_states.new_tensor([0, 0, 0, 1])
            if self.profile_values is not None:
                profile = self._profile_at(self._blend_at(self.pending_reset_steps[env_ids].float() * self.dt))
                self.root_states[env_ids, 0] += profile[:, 14]
                self.root_states[env_ids, 2] = self.env_origins[env_ids, 2] + profile[:, 12]
                pitch = profile[:, 13] / 2
                if getattr(self.cfg.curriculum, 'focus_rise', False) and not self.external_commands:
                    late = self.pending_reset_steps[env_ids] > 0
                    progress = self._curriculum_progress()
                    pitch += (torch.rand_like(pitch) - .5) * self.cfg.curriculum.rise_reset_pitch * progress * late
                    self.root_states[env_ids, 11] += ((2 * torch.rand_like(pitch) - 1)
                        * self.cfg.curriculum.rise_reset_pitch_velocity * progress * late)
                self.root_states[env_ids, 3:7] = torch.stack((torch.zeros_like(pitch), pitch.sin(),
                                                           torch.zeros_like(pitch), pitch.cos()), dim=1)
            self.initial_root_states[env_ids] = self.root_states[env_ids]
            ids = env_ids.to(torch.int32)
            self.gym.set_actor_root_state_tensor_indexed(
                self.sim, gymtorch.unwrap_tensor(self.root_states), gymtorch.unwrap_tensor(ids), len(ids))

    def reset_idx(self, env_ids):
        if len(env_ids) == 0:
            return
        self.pending_reset_steps[env_ids] = 0
        if self.cfg.curriculum.enabled and not self.external_commands:
            progress = self._curriculum_progress()
            # One actor learns all parts of the same cycle; evaluation always starts at default.
            weights = self.dof_pos.new_tensor([.35 + .35 * progress, .40 - .25 * progress,
                                              .15 - .05 * progress, .10 - .05 * progress])
            if getattr(self.cfg.curriculum, 'focus_rise', False):
                weights = self.dof_pos.new_tensor([.40 + .20 * progress, .30 - .20 * progress,
                                                   .25, .05])
            category = torch.multinomial(weights, len(env_ids), replacement=True)
            random = torch.rand(len(env_ids), device=self.device)
            m = self.cfg.motion
            rise_end = m.quad_hold_s + m.rise_s
            lower_start = rise_end + m.walk_s
            t = torch.zeros_like(random)
            t = torch.where(category == 1, rise_end + .5 + 1.5 * random, t)
            t = torch.where(category == 2, m.quad_hold_s + m.rise_s * (
                .5 + .4 * random), t)
            t = torch.where(category == 3, lower_start + m.lower_s * (.1 + .7 * random), t)
            self.pending_reset_steps[env_ids] = torch.round(t / self.dt).long()
        super().reset_idx(env_ids)
        self.episode_length_buf[env_ids] = self.pending_reset_steps[env_ids]
        self.reset_phase_steps[env_ids] = self.pending_reset_steps[env_ids]
        if self.cfg.control.control_type == "P":
            self.randomize_dof_props(env_ids)
            reference = self.quad_dof_pos if self.cfg.motion.cycle else self.stand_dof_pos
            if self.profile_values is not None:
                reference = self._profile_at(self._blend_at(self.pending_reset_steps[env_ids].float() * self.dt))[:, :12]
            self.target_queue[:, env_ids] = reference
            self.target_poses[env_ids] = reference
            self.filtered_target[env_ids] = reference
            self.previous_motor_torque[env_ids] = 0.0
            self.torque_history_valid[env_ids] = False
            self.torque_change_cost[env_ids] = 0.0
            self.torque_excess_cost[env_ids] = 0.0
            self.target_change_cost[env_ids] = 0.0
        self.history_dirty[env_ids] = True
        self.history[env_ids] = 0.0
        self.forbidden_steps[env_ids] = 0
        self.last_command_sample[env_ids] = self.episode_length_buf[env_ids]
        self._resample_stand_commands(env_ids)

    def compute_observations(self):
        self._update_task_state()
        gait_angle = 2.0 * torch.pi * self.gait_phase
        clock = torch.stack((torch.sin(gait_angle), torch.cos(gait_angle)), dim=1)
        clock *= self.moving[:, None]
        frame = torch.cat((
            self.base_ang_vel * self.obs_scales.ang_vel, self.projected_gravity,
            self.active_commands,
            (self.dof_pos - self.reference_dof_pos) * self.obs_scales.dof_pos,
            self.dof_vel * self.obs_scales.dof_vel, self.actions,
            clock, self.blend[:, None], self.phase[:, None]), dim=1)
        actor_frame = frame.clone()
        # Delay only physical feedback; commands, reference and previous policy
        # action remain current. The critic retains the current true state.
        sensor = torch.cat((self.base_ang_vel, self.projected_gravity,
                            self.dof_pos, self.dof_vel), dim=1)
        if self._sensor_queue_step != self.common_step_counter:
            self.sensor_queue = torch.roll(self.sensor_queue, 1, dims=0)
            self._sensor_queue_step = self.common_step_counter
        self.sensor_queue[0] = sensor
        self.sensor_queue[:, self.history_dirty] = sensor[self.history_dirty]
        delayed = self.sensor_queue[self.sensor_delay_steps, self._motor_env_ids]
        actor_frame[:, :3] = delayed[:, :3] * self.obs_scales.ang_vel
        actor_frame[:, 3:6] = delayed[:, 3:6]
        actor_frame[:, 9:21] = (delayed[:, 6:18] - self.reference_dof_pos) * self.obs_scales.dof_pos
        actor_frame[:, 21:33] = delayed[:, 18:30] * self.obs_scales.dof_vel
        if self.cfg.noise.add_noise:
            scale = self.cfg.noise.noise_scales
            amplitude = frame.new_tensor(
                [scale.ang_vel * self.obs_scales.ang_vel] * 3 + [scale.gravity] * 3
                + [0.0] * 3 + [scale.dof_pos * self.obs_scales.dof_pos] * 12
                + [scale.dof_vel * self.obs_scales.dof_vel] * 12 + [0.0] * 16)
            actor_frame += (2 * torch.rand_like(frame) - 1) * amplitude
        # Allocate fresh tensors: rollout observations must not be mutated in place.
        history = torch.cat((self.history[:, 1:], actor_frame[:, None]), dim=1)
        history[self.history_dirty] = actor_frame[self.history_dirty, None].expand(-1, 4, -1)
        self.history = history
        self.obs_buf = history.flatten(1)
        rear_force = self.contact_forces[:, self.rear_feet, 2].clamp(min=0) / 100.0
        rear_force[self.history_dirty] = 0.0
        self.privileged_obs_buf = torch.cat((frame, self.heading_velocity, self.com_cop,
                                             self.root_states[:, 2:3], rear_force), dim=1)
        self.history_dirty[:] = False

    def check_termination(self):
        self._update_task_state()
        cfg = self.cfg.rewards
        upright = self.blend > 0.95
        contact = self._forbidden_contact_mask()
        age = (self.episode_length_buf - self.reset_phase_steps) * self.dt
        grace = age > cfg.forbidden_contact_grace_s
        strict = getattr(cfg, "strict_foot_only", False)
        contact_phase = torch.ones_like(upright) if strict else upright
        self.forbidden_steps = torch.where(contact_phase & grace & contact,
                                           self.forbidden_steps + 1, 0)
        contact_timeout = cfg.forbidden_contact_timeout_s
        tilt_limit = cfg.max_tilt_error
        if self.cfg.curriculum.enabled:
            contact_timeout = self._curriculum_value(self.cfg.curriculum.initial_contact_timeout_s, contact_timeout)
            tilt_limit = self._curriculum_value(self.cfg.curriculum.initial_tilt_limit, tilt_limit)
        failed_contact = self.forbidden_steps * self.dt >= contact_timeout
        core_contact = (self.contact_forces[:, self.core_bodies].norm(dim=-1)
                        > cfg.forbidden_threshold).any(dim=1)
        self.time_out_buf = self.episode_length_buf >= self.max_episode_length
        tilt = (self.projected_gravity - self.reference_gravity).norm(dim=1)
        min_height = torch.where(upright, cfg.fall_height, 0.18)
        self.reset_buf = (self.time_out_buf | failed_contact | core_contact
                          | (self.root_states[:, 2] < min_height)
                          | (tilt > tilt_limit))
        if strict:
            m = self.cfg.motion
            t = self.episode_length_buf * self.dt
            settled_stand = (self.walk_enabled & (age > cfg.stand_settle_s)
                             & (t > m.quad_hold_s + m.rise_s + cfg.stand_settle_s))
            lower_end = m.quad_hold_s + m.rise_s + m.walk_s + m.lower_s
            recovered = (t > lower_end + cfg.quad_recovery_settle_s) & (age > cfg.quad_recovery_settle_s)
            quad_error = (self.dof_pos - self.quad_dof_pos).abs().mean(1)
            min_stand_height, max_quad_error = cfg.min_stand_height, cfg.max_quad_pose_error
            if self.cfg.curriculum.enabled:
                min_stand_height = self._curriculum_value(self.cfg.curriculum.initial_min_stand_height, min_stand_height)
                max_quad_error = self._curriculum_value(self.cfg.curriculum.initial_quad_pose_error, max_quad_error)
            self.reset_buf |= ((settled_stand & (self.root_states[:, 2] < min_stand_height))
                               | (recovered & (quad_error > max_quad_error)))

    def compute_reward(self):
        if self.cfg.curriculum.enabled:
            factor = self._curriculum_value(self.cfg.curriculum.initial_penalty_factor, 1.0)
            for name, scale in self.final_reward_scales.items():
                self.reward_scales[name] = scale * (factor if scale < 0 and name != "termination" else 1.0)
        super().compute_reward()
        linear = self.active_commands[:, :2].norm(dim=1) > 0.05
        yaw = self.active_commands[:, 2].abs() > 0.05
        self.extras["stand_metrics"] = {
            "forbidden_contact_rate": self._forbidden_contact_mask().float().mean(),
            "rear_support_rate": self.cop_valid.float().mean(),
            "velocity_error": (self.heading_velocity[:, :2] - self.active_commands[:, :2]).norm(dim=1).mean(),
            "linear_command_fraction": linear.float().mean(),
            "linear_command_error": ((self.heading_velocity[:, :2] - self.active_commands[:, :2])
                                     .norm(dim=1) * linear).sum() / linear.sum().clamp(min=1),
            "yaw_command_error": ((self.world_yaw_rate - self.active_commands[:, 2]).abs()
                                  * yaw).sum() / yaw.sum().clamp(min=1),
            "curriculum_progress": self._curriculum_progress(),
            "biped_height": (self.root_states[:, 2] * self.walk_enabled).sum() / self.walk_enabled.sum().clamp(min=1),
            "biped_env_fraction": self.walk_enabled.float().mean(),
        }
        if self.cfg.control.control_type == "P":
            self.extras["stand_metrics"].update({
                "delay_ms": self.motor_delay_steps.float().mean() * self.sim_params.dt * 1000,
                "kp_mean": self.p_gains.mean(),
                "kd_mean": self.d_gains.mean(),
                "joint_coulomb_mean": self.joint_coulomb.mean(),
                "joint_viscous_mean": self.joint_viscous.mean(),
            })

    def _forbidden_contact_mask(self):
        return self._forbidden_contact_counts() > 0

    def _forbidden_contact_counts(self):
        threshold = self.cfg.rewards.forbidden_threshold
        upright = (self.contact_forces[:, self.forbidden_bodies].norm(dim=-1)
                   > threshold).float().sum(1)
        if getattr(self.cfg.rewards, "strict_foot_only", False):
            nonfoot = (self.contact_forces[:, self.nonfoot_bodies].norm(dim=-1)
                       > threshold).float().sum(1)
            return torch.where(self.blend > 0.95, upright, nonfoot)
        return upright

    def _reward_orientation_tracking(self):
        return torch.exp(-4 * (self.projected_gravity - self.reference_gravity).square().sum(1))

    def _reward_height_tracking(self):
        return torch.exp(-40 * (self.root_states[:, 2] - self.reference_height).square())

    def _reward_height_error(self):
        return (self.root_states[:, 2] - self.reference_height).abs()

    def _reward_lift_progress(self):
        m = self.cfg.motion
        return ((self.root_states[:, 2] - m.quad_height) / (m.stand_height - m.quad_height)).clamp(0, 1) * self.blend

    def _reward_weight_shift(self):
        error = (self.com_cop[:, 0] - self.reference_com_offset).square() + self.com_cop[:, 1].square()
        transition = (self.blend > 0.02) & (self.blend < 0.98)
        return torch.exp(-40 * error) * self.cop_valid * transition

    def _velocity_reward_mask(self):
        if getattr(self.cfg.rewards, "stationary_holds_only", False):
            return ((self.blend < 0.02) | (self.blend > 0.98)).float()
        if getattr(self.cfg.rewards, "stationary_all_phases", False):
            return torch.ones_like(self.blend)
        return self.walk_enabled.float()

    def _reward_tracking_lin_vel(self):
        error = (self.heading_velocity[:, :2] - self.active_commands[:, :2]).square().sum(1)
        return torch.exp(-error / self.cfg.rewards.tracking_sigma) * self._velocity_reward_mask()

    def _reward_tracking_yaw(self):
        error = (self.world_yaw_rate - self.active_commands[:, 2]).square()
        return torch.exp(-error / self.cfg.rewards.tracking_sigma) * self._velocity_reward_mask()

    def _reward_velocity_error(self):
        # A linear penalty retains a useful slope even when initial tracking is poor.
        return ((self.heading_velocity[:, :2] - self.active_commands[:, :2]).norm(dim=1)
                * self._velocity_reward_mask())

    def _reward_yaw_error(self):
        return ((self.world_yaw_rate - self.active_commands[:, 2]).abs()
                * self._velocity_reward_mask())

    def _movement_progress(self):
        linear_command = self.active_commands[:, :2]
        linear = (self.heading_velocity[:, :2] * linear_command).sum(1) / (
            linear_command.square().sum(1).clamp(min=0.01))
        yaw = self.world_yaw_rate * self.active_commands[:, 2] / (
            self.active_commands[:, 2].square().clamp(min=0.01))
        return (linear + yaw).clamp(0.0, 1.0)

    def _reward_support(self):
        contact = self.contact_forces[:, self.rear_feet, 2] > self.cfg.rewards.contact_threshold
        rear = torch.where(self.moving, contact.any(1), contact.all(1)).float()
        front = (self.contact_forces[:, self.front_feet, 2] > self.cfg.rewards.contact_threshold).all(1)
        valid = (~self._forbidden_contact_mask()).float()
        return self.blend * rear * valid + (1 - self.blend) * contact.all(1).float() * front.float()

    def _reward_gait_contacts(self):
        contact = self.contact_forces[:, self.rear_feet, 2] > self.cfg.rewards.contact_threshold
        reward = (contact == self.expected_stance).float().mean(1) * self.blend
        if getattr(self.cfg.rewards, "gate_gait_by_progress", False):
            progress = 0.25 + 0.75 * self._movement_progress()
            reward *= torch.where(self.moving, progress, 1.0)
        return reward

    def _reward_swing_clearance(self):
        z = self.rigid_body_state[:, self.rear_feet, 2]
        swing = ~self.expected_stance
        value = torch.exp(-400 * (z - self.swing_height).square()) * swing
        reward = value.sum(1) / swing.sum(1).clamp(min=1) * self.blend
        if getattr(self.cfg.rewards, "gate_gait_by_progress", False):
            reward *= 0.25 + 0.75 * self._movement_progress()
        return reward

    def _reward_front_clearance(self):
        if self.profile_values is not None:
            target = self.reference_front_clearance.clamp(min=0, max=self.cfg.rewards.front_clearance)
            height = self.rigid_body_state[:, self.front_feet, 2] - self.cfg.motion.foot_radius
            return (height / target[:, None].clamp(min=0.02)).clamp(0, 1).mean(1) * (target > 0.02)
        return super()._reward_front_clearance() * self.blend

    def _reward_forbidden_contacts(self):
        counts = self._forbidden_contact_counts()
        return counts if getattr(self.cfg.rewards, "strict_foot_only", False) else counts * self.blend

    def _reward_foot_slip(self):
        contact = self.contact_forces[:, self.rear_feet, 2] > self.cfg.rewards.contact_threshold
        speed = self.rigid_body_state[:, self.rear_feet, 7:9].square().sum(-1)
        return (speed * contact).sum(1) * self.blend

    def _reward_balance(self):
        # Static balance uses horizontal COM/COP only; moving requires dynamic shifts.
        return torch.exp(-80 * self.com_cop[:, :2].square().sum(1)) * (
            ~self.moving).float() * self.cop_valid.float() * self.blend

    def _reward_nominal_pose(self):
        return torch.exp(-2 * (self.dof_pos - self.reference_dof_pos).square().mean(1))

    def _reward_quad_pose(self):
        return torch.exp(-12 * (self.dof_pos - self.quad_dof_pos).square().mean(1)) * (1-self.blend)
