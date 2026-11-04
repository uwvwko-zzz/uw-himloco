"""10f: bounded-effort locomotion with sensor noise and verified stair traversal."""
import torch
from isaacgym.torch_utils import quat_apply, quat_rotate_inverse
from legged_gym.ten_f_compat.envs.base.legged_robot import LeggedRobot


class TenFRobot(LeggedRobot):
    def _init_buffers(self):
        super()._init_buffers()
        # Modes are training sampler state, never extra policy observations.
        self.command_mode = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.sampled_yaw_rate = torch.zeros(self.num_envs, device=self.device)
        probabilities = self.cfg.commands.mode_probabilities
        if len(probabilities) != 5 or min(probabilities) < 0 or abs(sum(probabilities)-1.) > 1.e-6:
            raise ValueError('Expected five nonnegative command probabilities summing to one')
        self.command_mode_cutoffs = torch.tensor(probabilities, device=self.device).cumsum(0)[:-1]
        self.command_mode_step_counts = torch.zeros(5, device=self.device)
        self.exact_zero_command_steps = torch.zeros((), device=self.device)
        self.command_observation_steps = 0
        self.hip_abduction_indices = torch.tensor([
            [self.dof_names.index('FL_hip_joint'), self.dof_names.index('FR_hip_joint')],
            [self.dof_names.index('RL_hip_joint'), self.dof_names.index('RR_hip_joint')],
        ], device=self.device)
        # URDF axes: front hips -X, rear hips +X; positive below means outward.
        self.hip_abduction_signs = torch.tensor([[-1., 1.], [1., -1.]], device=self.device)
        self.hip_abduction_stats = torch.zeros((self.num_envs, 3), device=self.device)
        self.hip_abduction_samples = torch.zeros(self.num_envs, device=self.device)
        self.stair_passed = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.stair_stable_time = torch.zeros(self.num_envs, device=self.device)
        self.commanded_path = torch.zeros(self.num_envs, device=self.device)
        self.max_tile_progress = torch.zeros(self.num_envs, device=self.device)
        self.traversal_progress = torch.zeros(self.num_envs, device=self.device)
        self.traversal_complete = torch.zeros(self.num_envs, device=self.device)
        self.traversal_paid = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.traversal_stable_time = torch.zeros(self.num_envs, device=self.device)
        self.effort_sum = torch.zeros(self.num_envs, device=self.device)
        self.effort_peak = torch.zeros(self.num_envs, device=self.device)
        self.target_offset_sum = torch.zeros(self.num_envs, device=self.device)
        self.effort_samples = torch.zeros(self.num_envs, device=self.device)
        self.stair_episode_count = 0
        self.stair_success_count = torch.zeros((), device=self.device)
        self.stair_touchdown_speed_sum = torch.zeros(self.num_envs, device=self.device)
        self.stair_touchdown_count = torch.zeros(self.num_envs, device=self.device)
        self.wall_impact_force_sum = torch.zeros(self.num_envs, device=self.device)
        self.wall_impact_count = torch.zeros(self.num_envs, device=self.device)
        self.foot_offset = torch.tensor(self.cfg.asset.foot_center_offset,
                                       device=self.device).view(1, 1, 3)
        props = self.gym.get_actor_rigid_body_properties(self.envs[0], self.actor_handles[0])
        self.calf_com_offset = torch.tensor([[props[i].com.x, props[i].com.y, props[i].com.z]
                                             for i in self.feet_indices.cpu().tolist()], device=self.device)[None]
        shape = (self.num_envs, len(self.feet_indices))
        for name in ('support_time', 'swing_time', 'wall_time', 'takeoff_ground',
                     'landing_event', 'landing_touchdown_speed', 'wall_impact_event',
                     'sole_gap', 'path_ground'):
            setattr(self, name, torch.zeros(shape, device=self.device))
        for name in ('support_raw', 'support_stable', 'wall_hit', 'landing_pending',
                     'touchdown_captured'):
            setattr(self, name, torch.zeros(shape, dtype=torch.bool, device=self.device))
        for name in ('sole_positions', 'sole_velocities', 'takeoff_positions'):
            setattr(self, name, torch.zeros((*shape, 3), device=self.device))
        self.foot_feature_valid = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        # Negative pyramid: spawn at bottom and walk UP. Positive: walk DOWN.
        choice = self.terrain_types.float() / self.cfg.terrain.num_cols + .001
        proportions = self.cfg.terrain.terrain_proportions
        lo, middle, hi = sum(proportions[:2]), sum(proportions[:3]), sum(proportions[:4])
        self.stair_mask = (choice >= lo) & (choice < hi)
        self.stair_direction = torch.where(choice < middle, 1., -1.)
        # Actual generated height ranges, including integer grid quantization.
        rises = []
        t = self.terrain
        for row in range(self.cfg.terrain.num_rows):
            row_rises = []
            for col in range(self.cfg.terrain.num_cols):
                x, y = t.border + row*t.length_per_env_pixels, t.border + col*t.width_per_env_pixels
                tile = t.height_field_raw[x:x+t.length_per_env_pixels, y:y+t.width_per_env_pixels]
                row_rises.append(float(tile.max()-tile.min()) * self.cfg.terrain.vertical_scale)
            rises.append(row_rises)
        self.tile_rises = torch.tensor(rises, device=self.device)

    def compute_observations(self):
        # Noise must be applied BEFORE concatenation, otherwise torch.cat has
        # already copied the clean frame into the actor and its history.
        clean = self.get_current_obs()
        current = clean.clone()
        if self.add_noise:
            progress = min(1., self.common_step_counter / self.cfg.noise.ramp_steps)
            scale = self.cfg.noise.initial_scale + (1.-self.cfg.noise.initial_scale)*progress
            n = 9 + 3*self.num_actions
            current[:, :n] += (2*torch.rand_like(current[:, :n])-1)*self.noise_scale_vec[:n]*scale
        self.obs_buf = torch.cat((current, self.obs_buf[:, :-self.num_one_step_obs]), dim=-1)
        privileged = self._build_critic_observation(clean)
        self.privileged_obs_buf = torch.cat((privileged,
            self.privileged_obs_buf[:, :-self.num_one_step_privileged_obs]), dim=-1)

    def compute_termination_observations(self, env_ids):
        # Called before reset_idx: terminal critic states need the same 267-D
        # layout as ordinary states, including the pre-reset foot measurements.
        return self._build_critic_observation(self.get_current_obs())[env_ids]

    def _build_critic_observation(self, clean):
        # The critic/estimator target retains clean proprioception.
        privileged = torch.cat((clean, self.base_lin_vel*self.obs_scales.lin_vel,
                                self.disturbance[:, 0, :]), dim=-1)
        if self.cfg.terrain.measure_heights:
            heights = torch.clamp(self.root_states[:, 2:3]-.5-self.measured_heights, -1., 1.)
            heights = heights*self.obs_scales.height_measurements
            if self.add_noise:
                n = 9 + 3*self.num_actions
                heights += (2*torch.rand_like(heights)-1)*self.noise_scale_vec[n:n+187]
            privileged = torch.cat((privileged, heights), dim=-1)
        return torch.cat((privileged, self._critic_foot_features()), dim=-1)

    def _critic_foot_features(self):
        nfeet = len(self.feet_indices)
        quat = self.base_quat[:, None, :].expand(-1, nfeet, -1).reshape(-1, 4)
        # FOOT2 is fixed-merged into CALF2: this is the merged body's net force,
        # not a sole-only force sensor. Geometry is needed to classify support.
        force = self.contact_forces[:, self.feet_indices]
        force_b = quat_rotate_inverse(quat, force.reshape(-1, 3)).view(self.num_envs, -1)
        # Ground-relative foot velocity, expressed in the body axes (do not
        # subtract root velocity, which would hide stance-foot slip).
        velocity_b = quat_rotate_inverse(quat, self.sole_velocities.reshape(-1, 3)).view(self.num_envs, -1)
        features = torch.cat(((force_b/150.).clamp(-5., 5.),
                              (self.sole_gap/.25).clamp(-4., 4.),
                              (velocity_b/2.).clamp(-5., 5.)), dim=-1)
        # The rigid-body tensor still holds the previous pose immediately after
        # a reset. Do not leak those contacts into the reset observation.
        return features*self.foot_feature_valid[:, None]

    def _foot_centers(self):
        bodies = self.rigid_body_states.view(self.num_envs, self.num_bodies, 13)[:, self.feet_indices]
        offset = quat_apply(bodies[:, :, 3:7].reshape(-1, 4),
                            self.foot_offset.expand(self.num_envs, len(self.feet_indices), 3).reshape(-1, 3))
        return bodies[:, :, :3] + offset.view(self.num_envs, -1, 3)

    def _ground_height(self, points):
        grid = torch.floor((points[..., :2]+self.cfg.terrain.border_size)/self.cfg.terrain.horizontal_scale).long()
        px = grid[..., 0].clamp(0, self.height_samples.shape[0]-2)
        py = grid[..., 1].clamp(0, self.height_samples.shape[1]-2)
        # Highest adjacent sample avoids underestimating a stair edge.
        h = torch.maximum(self.height_samples[px, py], self.height_samples[px+1, py])
        h = torch.maximum(h, self.height_samples[px, py+1])
        h = torch.maximum(h, self.height_samples[px+1, py+1])
        return h*self.cfg.terrain.vertical_scale

    def _post_physics_step_callback(self):
        super()._post_physics_step_callback()
        # The base callback converts heading targets to yaw rates every step.
        # Restore direct-rate modes before rewards, terrain progress and obs.
        self._apply_command_modes()
        moving = ~self._stationary_command_mask()
        outward = self._hip_outward_deviation()
        pair = outward.mean(dim=-1).clamp(min=0.)
        single = outward.flatten(1).max(dim=1).values.clamp(min=0.)
        excessive = ((pair.max(dim=1).values > self.cfg.rewards.hip_abduction_pair_free_rad)
                     | (single > self.cfg.rewards.hip_abduction_single_free_rad))
        self.hip_abduction_stats += torch.stack(
            (pair.mean(dim=1), single, excessive.float()), dim=1)*moving[:, None]
        self.hip_abduction_samples += moving
        if self.cfg.commands.balanced_sampling:
            self.command_mode_step_counts += torch.stack([
                (self.command_mode == mode).sum() for mode in range(5)])
            self.exact_zero_command_steps += (self.commands[:, :3] == 0.).all(dim=1).sum()
            self.command_observation_steps += self.num_envs
        self._update_foot_state()
        self.commanded_path += torch.norm(self.commands[:, :2], dim=1)*self.dt
        displacement = (self.root_states[:, :2]-self.env_origins[:, :2]).abs()
        progress = displacement.max(dim=1).values
        novel = (progress-self.max_tile_progress).clamp(min=0.)
        self.max_tile_progress = torch.maximum(self.max_tile_progress, progress)
        ground = self._ground_height(self.root_states[:, None, :3]).squeeze(1)
        rise = self.tile_rises[self.terrain_levels, self.terrain_types]
        climbed = (ground-self.env_origins[:, 2])*self.stair_direction
        base_height = self.root_states[:, 2]-ground
        supported = self.support_stable.sum(dim=1) >= 2
        upright = (self.projected_gravity[:, 2] < -.85) & (torch.norm(self.base_ang_vel[:, :2], dim=1) < 1.5)
        stable = (self.stair_mask & (progress >= self.cfg.terrain.terrain_length/2-.35)
                  & (progress < self.cfg.terrain.terrain_length/2)
                  & (climbed >= .85*rise) & supported & upright
                  & (base_height > .25) & (base_height < .60))
        self.stair_stable_time = torch.where(stable, self.stair_stable_time+self.dt, 0.)
        self.stair_passed |= self.stair_stable_time >= .10
        self._update_traversal_state(displacement, progress, novel, rise, base_height, supported, upright)

    def _update_traversal_state(self, displacement, progress, novel, rise, base_height, supported, upright):
        # Reward NEW terrain progress only when it agrees with the requested
        # world direction. Retracing the same ground cannot earn it again.
        world_command = quat_apply(self.base_quat, torch.cat((self.commands[:, :2],
                                    torch.zeros_like(self.commands[:, :1])), dim=1))[:, :2]
        speed = torch.norm(self.commands[:, :2], dim=1)
        aligned = (self.root_states[:, 7:9]*world_command).sum(dim=1) > .02
        safe = supported & (self.projected_gravity[:, 2] < -.7) & (torch.norm(self.base_ang_vel[:, :2], dim=1) < 2.)
        active = self.stair_mask & (speed > .2) & aligned & safe & ~self.reset_buf.bool()
        self.traversal_progress[:] = torch.minimum(novel, 1.5*speed*self.dt)*active*(progress < self.cfg.terrain.terrain_length/2)
        # Completion requires every foot on the destination elevation and the
        # trailing feet near the exit, not merely the front feet or torso.
        feet = self._foot_centers()
        feet_climbed = (self._ground_height(feet)-self.env_origins[:, 2:3])*self.stair_direction[:, None]
        axis = displacement.argmax(dim=1)
        signed = self.root_states[:, :2]-self.env_origins[:, :2]
        sign = signed.gather(1, axis[:, None]).sign()
        foot_exit = (feet[:, :, :2]-self.env_origins[:, None, :2]).gather(2, axis[:, None, None].expand(-1, feet.shape[1], 1)).squeeze(-1)*sign
        complete = (active & upright & (feet_climbed.min(dim=1).values >= .85*rise)
                    & (foot_exit.min(dim=1).values >= self.cfg.terrain.terrain_length/2-.65)
                    & (base_height > .25) & (base_height < .60))
        self.traversal_stable_time = torch.where(complete, self.traversal_stable_time+self.dt, 0.)
        ready = self.traversal_stable_time >= .10
        self.traversal_complete[:] = (ready & ~self.traversal_paid).float()
        self.traversal_paid |= ready

    def _resample_commands(self, env_ids):
        super()._resample_commands(env_ids)
        if not self.cfg.commands.balanced_sampling or len(env_ids) == 0:
            return
        mode = torch.bucketize(torch.rand(len(env_ids), device=self.device), self.command_mode_cutoffs)
        self.command_mode[env_ids] = mode
        self.sampled_yaw_rate[env_ids] = 0.
        # Reset observations must contain the effective command immediately,
        # not the previous episode's yaw rate. root_states contains the freshly
        # reset quaternion here; base_quat is refreshed on the next physics step.
        if self.cfg.commands.heading_command:
            forward = quat_apply(self.root_states[env_ids, 3:7], self.forward_vec[env_ids])
            heading = torch.atan2(forward[:, 1], forward[:, 0])
            error = torch.remainder(self.commands[env_ids, 3]-heading+torch.pi, 2*torch.pi)-torch.pi
            self.commands[env_ids, 2] = (.5*error).clamp(-2., 2.)
        lateral = env_ids[mode == 2]
        turn = env_ids[mode == 3]
        longitudinal = env_ids[mode == 4]
        for ids, axis, limits in ((lateral, 1, self.cfg.commands.lateral_speed_range),
                                  (turn, 2, self.cfg.commands.turn_speed_range)):
            self.commands[ids, :3] = 0.
            magnitude = limits[0]+(limits[1]-limits[0])*torch.rand(len(ids), device=self.device)
            sign = torch.where(torch.rand(len(ids), device=self.device) < .5, -1., 1.)
            self.commands[ids, axis] = magnitude*sign
        self.sampled_yaw_rate[turn] = self.commands[turn, 2]
        self.commands[longitudinal, :3] = 0.
        # Retain the existing high-speed group/range, without coupling mode
        # selection to terrain. Other environments keep the 1 m/s X limit.
        max_x = max(abs(self.command_ranges['lin_vel_x'][0]), abs(self.command_ranges['lin_vel_x'][1]))
        upper = torch.where(longitudinal < .2*self.num_envs, max_x, 1.)
        lower = self.cfg.commands.longitudinal_min_speed
        magnitude = lower+(upper-lower)*torch.rand(len(longitudinal), device=self.device)
        sign = torch.where(torch.rand(len(longitudinal), device=self.device) < .5, -1., 1.)
        self.commands[longitudinal, 0] = magnitude*sign
        self._apply_command_modes(env_ids)

    def _apply_command_modes(self, env_ids=None):
        if not self.cfg.commands.balanced_sampling:
            return
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, device=self.device)
        mode = self.command_mode[env_ids]
        direct = env_ids[mode != 0]
        self.commands[direct, 2] = self.sampled_yaw_rate[direct]
        parked = env_ids[mode == 1]
        self.commands[parked, :3] = 0.
        self.commands[parked, 4] = self.cfg.commands.standing_height

    def _update_terrain_curriculum(self, env_ids):
        if not self.init_done:
            return
        stairs = env_ids[self.stair_mask[env_ids]]
        other = env_ids[~self.stair_mask[env_ids]]
        if len(other):
            super()._update_terrain_curriculum(other)
        if not len(stairs):
            return
        passed = self.stair_passed[stairs]
        attempted = self.commanded_path[stairs] > 1.
        fell = ~self.time_out_buf[stairs]
        stalled = self.max_tile_progress[stairs] < .35*self.commanded_path[stairs]
        down = ~passed & attempted & (fell | stalled)
        levels = self.terrain_levels[stairs] + passed.long()-down.long()
        # Keep successful robots practising 18/20/22 cm instead of immediately
        # redistributing all top-level graduates back to 5 cm.
        graduates = levels >= self.max_terrain_level
        levels = torch.where(graduates, torch.randint(6, self.max_terrain_level,
                             levels.shape, device=self.device), levels.clamp(min=0))
        self.terrain_levels[stairs] = levels
        self.env_origins[stairs] = self.terrain_origins[levels, self.terrain_types[stairs]]

    def _support_ground_height(self, feet):
        grid = (feet[..., :2]+self.cfg.terrain.border_size)/self.cfg.terrain.horizontal_scale
        cell = torch.floor(grid).long()
        px = cell[..., 0].clamp(0, self.height_samples.shape[0]-2)
        py = cell[..., 1].clamp(0, self.height_samples.shape[1]-2)
        h = torch.stack((self.height_samples[px, py], self.height_samples[px+1, py],
                         self.height_samples[px, py+1], self.height_samples[px+1, py+1]), dim=-1)
        h = h*self.cfg.terrain.vertical_scale
        frac = grid-cell
        interpolated = (h[..., 0]*(1-frac[..., 0])*(1-frac[..., 1])
                       + h[..., 1]*frac[..., 0]*(1-frac[..., 1])
                       + h[..., 2]*(1-frac[..., 0])*frac[..., 1]
                       + h[..., 3]*frac[..., 0]*frac[..., 1])
        # Interpolate smooth slopes only. A stair riser is a discontinuity;
        # selecting the highest adjacent cell falsely moves the supporting tread.
        smooth = h.max(dim=-1).values-h.min(dim=-1).values < .06
        return torch.where(smooth, interpolated, h[..., 0])

    def _classify_foot_contacts(self, force, gap, velocity):
        geometry = gap.abs() <= self.cfg.rewards.support_height_tolerance
        horizontal = torch.norm(force[..., :2], dim=-1)
        support = (geometry & (force[..., 2] > 5.)
                   & (velocity[..., 2].abs() < self.cfg.rewards.support_vertical_speed)
                   & (horizontal < 2.*force[..., 2].clamp(min=5.)))
        # Wall friction can produce positive Fz. Geometry must also agree with
        # a top-surface contact before that force is accepted as support.
        wall = (horizontal > 10.) & (~geometry | (horizontal > 2.*force[..., 2].clamp(min=5.)))
        return support, wall

    def _update_foot_state(self):
        bodies = self.rigid_body_states.view(self.num_envs, self.num_bodies, 13)[:, self.feet_indices]
        feet = self._foot_centers()
        offset_world = feet-bodies[:, :, :3]
        com_world = quat_apply(bodies[:, :, 3:7].reshape(-1, 4),
                              self.calf_com_offset.expand(self.num_envs, -1, -1).reshape(-1, 3)).view_as(offset_world)
        # PhysX linear velocity is at the body's COM. Verified against finite
        # differences of the foot center; using the calf origin is incorrect.
        velocity = bodies[:, :, 7:10]+torch.cross(bodies[:, :, 10:13], offset_world-com_world, dim=-1)
        ground = self._support_ground_height(feet)
        sole = feet[:, :, 2]-self.cfg.asset.foot_radius
        self.sole_positions[:] = feet
        self.sole_velocities[:] = velocity
        self.sole_gap[:] = sole-ground
        fresh = ~self.foot_feature_valid
        self.takeoff_positions[fresh] = feet[fresh]
        self.takeoff_ground[fresh] = ground[fresh]
        self.foot_feature_valid[:] = True
        force = self.contact_forces[:, self.feet_indices]
        support, wall = self._classify_foot_contacts(force, self.sole_gap, velocity)
        previous_stable = self.support_stable.clone()
        previous_wall = self.wall_hit.clone()
        new_swing = previous_stable & ~support
        self.landing_pending |= new_swing
        # Support classification intentionally rejects fast vertical contact.
        # Detect top contact independently to capture speed at the actual strike.
        top_contact = ((self.sole_gap.abs() <= self.cfg.rewards.support_height_tolerance)
                       & (force[..., 2] > 5.))
        downward_speed = (-velocity[..., 2]).clamp(min=0.)
        capture_touchdown = (top_contact & self.landing_pending & ~self.touchdown_captured
                             & (downward_speed > .05))
        self.landing_touchdown_speed[:] = torch.where(
            new_swing, torch.zeros_like(self.landing_touchdown_speed), self.landing_touchdown_speed)
        self.touchdown_captured &= ~new_swing
        self.landing_touchdown_speed[:] = torch.where(
            capture_touchdown, downward_speed, self.landing_touchdown_speed)
        self.touchdown_captured |= capture_touchdown
        horizontal_force = torch.norm(force[..., :2], dim=-1)
        self.wall_impact_event[:] = torch.where(
            wall & ~previous_wall, horizontal_force, torch.zeros_like(horizontal_force))
        self.support_raw[:] = support
        self.wall_hit[:] = wall
        self.support_time = torch.where(support, self.support_time+self.dt, 0.)
        self.wall_time = torch.where(wall, self.wall_time+self.dt, 0.)
        self.support_stable = ((self.support_time >= self.cfg.rewards.stable_support_seconds)
                               & (torch.norm(velocity[..., :2], dim=-1) < .35))
        # Retain airborne duration during the contact-confirmation interval.
        self.swing_time = torch.where(~support, self.swing_time+self.dt, self.swing_time)
        world_command = quat_apply(self.base_quat, torch.cat((self.commands[:, :2],
                                    torch.zeros_like(self.commands[:, :1])), dim=1))
        direction = world_command / torch.norm(world_command, dim=1, keepdim=True).clamp(min=.2)
        horizon = (self.cfg.rewards.clearance_lookahead+.06*torch.norm(world_command, dim=1)).clamp(max=.20)
        fractions = torch.tensor([0., .5, 1.], device=self.device)
        points = feet[:, :, None, :]+direction[:, None, None, :]*horizon[:, None, None, None]*fractions[None, None, :, None]
        self.path_ground[:] = self._ground_height(points).max(dim=-1).values
        displacement = ((feet-self.takeoff_positions)*direction[:, None, :]).sum(dim=-1)
        changed_tread = (ground-self.takeoff_ground).abs() > .04
        landed = self.support_stable & self.landing_pending
        self.landing_event[:] = (landed & changed_tread & (displacement > .05)
                                  & (self.swing_time >= self.cfg.rewards.minimum_swing_seconds)).float()
        self.stair_touchdown_speed_sum += (self.landing_touchdown_speed*self.landing_event).sum(dim=1)
        self.stair_touchdown_count += self.landing_event.sum(dim=1)
        wall_events = self.wall_impact_event > 0.
        self.wall_impact_force_sum += (self.wall_impact_event*wall_events).sum(dim=1)
        self.wall_impact_count += wall_events.sum(dim=1)
        self.landing_pending &= ~landed
        self.swing_time = torch.where(self.support_stable, 0., self.swing_time)
        self.takeoff_positions = torch.where(self.support_stable[:, :, None], feet, self.takeoff_positions)
        self.takeoff_ground = torch.where(self.support_stable, ground, self.takeoff_ground)

    def _reward_base_height(self):
        # Preserve parking exactly. Locomotion uses the same terrain-relative
        # target in every direction, with meaningful sensitivity to crouching.
        original = super()._reward_base_height()
        error = self._get_base_heights()-self.commands[:, 4]
        ground = self._support_ground_height(self._foot_centers())
        spread = ground.max(dim=1).values-ground.min(dim=1).values
        blend = (spread/.20).clamp(0., 1.)
        sigma = self.cfg.rewards.moving_height_tracking_sigma + blend*(
            self.cfg.rewards.uneven_height_tracking_sigma-self.cfg.rewards.moving_height_tracking_sigma)
        moving = torch.exp(-error.square()/sigma)
        return torch.where(self._stationary_command_mask(), original, moving)

    def _reward_foot_clearance(self):
        sole = self.sole_positions[:, :, 2]-self.cfg.asset.foot_radius
        # Include the takeoff surface when stepping DOWN; do not pull a foot
        # down early simply because the ground underneath just dropped away.
        reference = torch.maximum(self.path_ground, self.takeoff_ground)
        target = reference+self.cfg.rewards.swing_clearance
        upward_obstacle = self.path_ground > self.takeoff_ground+.04
        # Allow takeoff/landing transitions, but discourage sustained low swing
        # on every terrain/direction. Never ask a supporting foot to lift.
        mid_swing = self.swing_time > self.cfg.rewards.swing_clearance_delay_s
        recovery = (upward_obstacle | self.wall_hit | mid_swing) & ~self.support_raw
        margin = (~(upward_obstacle | self.wall_hit))*self.cfg.rewards.clearance_free_margin
        deficit = ((target-sole-margin).clamp(min=0.)/
                   self.cfg.rewards.clearance_error_scale).square().clamp(max=4.)
        excess = ((sole-target-self.cfg.rewards.clearance_free_margin).clamp(min=0.)/
                  self.cfg.rewards.clearance_error_scale).square().clamp(max=4.)
        moving = torch.norm(self.commands[:, :2], dim=1) > .2
        return (deficit*recovery+excess*(~self.support_raw)).mean(dim=1)*moving

    def _reward_wall_contact(self):
        moving = torch.norm(self.commands[:, :2], dim=1) > .2
        return ((self.wall_time/.20).clamp(max=1.)*(self.wall_time >= .06)).mean(dim=1)*moving

    def _reward_stair_touchdown_impact(self):
        moving = torch.norm(self.commands[:, :2], dim=1) > .2
        cfg = self.cfg.rewards
        excess = ((self.landing_touchdown_speed-cfg.stair_touchdown_free_speed).clamp(min=0.)
                  / cfg.stair_touchdown_speed_scale).clamp(max=3.)
        # Event normalization makes this a per-landing cost after reward dt scaling.
        return (excess.square()*self.landing_event).sum(dim=1)*moving/self.dt

    def _reward_wall_impact(self):
        moving = torch.norm(self.commands[:, :2], dim=1) > .2
        cfg = self.cfg.rewards
        excess = ((self.wall_impact_event-cfg.wall_impact_free_force).clamp(min=0.)
                  / cfg.wall_impact_force_scale).clamp(max=3.)
        # Penalize strike onset as well as the existing sustained-contact term.
        return excess.square().sum(dim=1)*moving/self.dt

    def _reward_foothold_landing(self):
        moving = torch.norm(self.commands[:, :2], dim=1) > .2
        # An event bonus (once per verified landing), independent of control dt.
        return self.landing_event.sum(dim=1)*moving/self.dt

    def _reward_traversal_progress(self):
        return self.traversal_progress/self.dt

    def _reward_traversal_complete(self):
        return self.traversal_complete/self.dt

    def _reward_foot_slip(self):
        moving = torch.norm(self.commands[:, :2], dim=1) > .2
        return (torch.norm(self.sole_velocities[..., :2], dim=-1).clamp(max=1.)*
                self.support_raw).mean(dim=1)*moving

    def _stationary_command_mask(self):
        # Use the same command deadbands as stand_four_feet/stand_orientation.
        # Heading is a target, not a yaw-rate command; only commands[:, 2]
        # determines whether the policy is being asked to turn.
        return ((torch.norm(self.commands[:, :2], dim=1) < .1)
                & (self.commands[:, 2].abs() < .1))

    def _reward_hip_mirror_symmetry(self):
        # Preserve the original parking penalty, but let commanded locomotion
        # choose asymmetric footholds on every terrain and in every direction.
        return super()._reward_hip_mirror_symmetry()*self._stationary_command_mask()

    def _hip_outward_deviation(self):
        deviation = self.dof_pos-self.default_dof_pos
        return deviation[:, self.hip_abduction_indices]*self.hip_abduction_signs

    def _reward_hip_abduction(self):
        # Keep signs until AFTER averaging each left/right pair: common lateral
        # lean cancels. A wider single-leg threshold still catches severe outliers
        # even if the opposite leg turns inward. No clipping of action targets.
        outward = self._hip_outward_deviation()
        cfg = self.cfg.rewards
        pair = ((outward.mean(dim=-1)-cfg.hip_abduction_pair_free_rad).clamp(min=0.)
                / cfg.hip_abduction_error_scale_rad).square().mean(dim=1)
        single = ((outward-cfg.hip_abduction_single_free_rad).clamp(min=0.)
                  / cfg.hip_abduction_error_scale_rad).square().flatten(1).max(dim=1).values
        return (pair+single)*(~self._stationary_command_mask())

    def _reward_joint_target_limits(self):
        # Score the policy's current request, not just the delayed PD target:
        # otherwise delay can hide an infeasible action from this penalty.
        offset = self.actions*self.cfg.control.action_scale
        offset = offset.clone()
        offset[:, [0, 3, 6, 9]] *= self.cfg.control.hip_reduction
        target = self.default_dof_pos+offset
        margin = self.cfg.rewards.joint_target_limit_margin
        error = (self.dof_pos_limits[:, 0]+margin-target).clamp(min=0.)
        error += (target-self.dof_pos_limits[:, 1]+margin).clamp(min=0.)
        return (error/self.cfg.rewards.joint_limit_error_scale).square().sum(dim=1)*(~self._stationary_command_mask())

    def _reward_dof_pos_limits(self):
        # Physical limit violations are separate from infeasible PD requests.
        # Parking retains its original reward, including the zero limit weight.
        error = (self.dof_pos_limits[:, 0]-self.dof_pos).clamp(min=0.)
        error += (self.dof_pos-self.dof_pos_limits[:, 1]).clamp(min=0.)
        return (error/self.cfg.rewards.joint_limit_error_scale).square().sum(dim=1)*(~self._stationary_command_mask())

    def _reward_stand_still(self):
        # The base implementation checks XY only, incorrectly penalizing
        # pure turns as parking. Actual zero-command values remain identical.
        return super()._reward_stand_still()*self._stationary_command_mask()

    def _reward_diagonal_sync(self):
        # Keep the trot preference on level ground, but allow sequential support
        # when feet straddle different step heights. The constraint never vanishes.
        ground = self._ground_height(self._foot_centers())
        spread = ground.max(dim=1).values-ground.min(dim=1).values
        scale = .35+.65*torch.exp(-spread/.04)
        return super()._reward_diagonal_sync()*scale

    def _compute_torques(self, actions):
        torques = super()._compute_torques(actions)
        self.effort_sum += torques.abs().mean(dim=1)
        self.effort_peak = torch.maximum(self.effort_peak, torques.abs().max(dim=1).values)
        self.target_offset_sum += (actions*self.cfg.control.action_scale).square().mean(dim=1).sqrt()
        self.effort_samples += 1
        return torques

    def reset_idx(self, env_ids):
        if not len(env_ids):
            return
        count = self.effort_samples[env_ids].clamp(min=1)
        metrics = {
            'torque_abs_mean_nm': (self.effort_sum[env_ids]/count).mean(),
            'torque_episode_peak_nm': self.effort_peak[env_ids].mean(),
            'target_offset_rms_rad': (self.target_offset_sum[env_ids]/count).mean(),
        }
        total_command_steps = max(self.command_observation_steps, 1)
        hip_stats = self.hip_abduction_stats[env_ids]/self.hip_abduction_samples[env_ids, None].clamp(min=1.)
        for i, name in enumerate(('hip_pair_outward_mean_rad', 'hip_max_outward_mean_rad',
                                  'hip_abduction_excess_fraction')):
            metrics[name] = hip_stats[:, i].mean()
        for mode, name in enumerate(('mixed', 'park', 'lateral', 'turn', 'longitudinal')):
            metrics['command_'+name+'_fraction'] = self.command_mode_step_counts[mode]/total_command_steps
        metrics['command_exact_zero_fraction'] = self.exact_zero_command_steps/total_command_steps
        stairs = env_ids[self.stair_mask[env_ids]]
        if len(stairs):
            self.stair_episode_count += len(stairs)
            self.stair_success_count += self.stair_passed[stairs].float().sum()
        # The runner requires identical keys for every reset batch, including
        # batches containing no staircase environments. This rate is cumulative.
        metrics['stairs_verified_pass_rate'] = self.stair_success_count/max(1, self.stair_episode_count)
        metrics['stairs_20cm_env_fraction'] = ((self.terrain_levels[self.stair_mask] == 7)
                                  | (self.terrain_levels[self.stair_mask] == 8)).float().mean()
        metrics['stair_touchdown_speed_mean_m_s'] = (
            self.stair_touchdown_speed_sum[env_ids]/self.stair_touchdown_count[env_ids].clamp(min=1.)).mean()
        metrics['stair_touchdown_events'] = self.stair_touchdown_count[env_ids].mean()
        metrics['wall_impact_force_mean_n'] = (
            self.wall_impact_force_sum[env_ids]/self.wall_impact_count[env_ids].clamp(min=1.)).mean()
        metrics['wall_impact_events'] = self.wall_impact_count[env_ids].mean()
        super().reset_idx(env_ids)
        self.extras['episode'].update(metrics)
        for buffer in (self.stair_passed, self.stair_stable_time, self.commanded_path,
                       self.max_tile_progress, self.traversal_progress, self.traversal_complete,
                       self.traversal_paid, self.traversal_stable_time, self.effort_sum, self.effort_peak,
                       self.target_offset_sum, self.effort_samples,
                       self.stair_touchdown_speed_sum, self.stair_touchdown_count,
                       self.wall_impact_force_sum, self.wall_impact_count):
            buffer[env_ids] = 0
        self.hip_abduction_stats[env_ids] = 0
        self.hip_abduction_samples[env_ids] = 0
        self.foot_feature_valid[env_ids] = False
        for name in ('support_time', 'swing_time', 'wall_time', 'landing_event',
                     'landing_touchdown_speed', 'wall_impact_event', 'sole_gap', 'path_ground',
                     'support_raw', 'support_stable', 'wall_hit', 'landing_pending',
                     'touchdown_captured'):
            getattr(self, name)[env_ids] = 0
