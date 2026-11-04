"""Training-only, direction-independent supported stair progress accounting."""
import math
import torch


class StairCourse:
    def __init__(self, env):
        self.env = env
        n, device = env.num_envs, env.device
        self.best = torch.zeros(n, device=device)
        self.wheel_best = torch.zeros((n, 4), device=device)
        self.candidate = torch.zeros(n, device=device)
        self.hold = torch.zeros(n, device=device)
        self.progress_reward = torch.zeros(n, device=device)
        self.requested_distance = torch.zeros(n, device=device)
        self.directed_distance = torch.zeros(n, device=device)
        self.moving_time = torch.zeros(n, device=device)
        self.relief = torch.zeros(n, device=device)
        self.ground_span = torch.zeros(n, device=device)
        self.is_stair = torch.zeros(n, device=device, dtype=torch.bool)
        self.last_promoted = torch.zeros(n, device=device, dtype=torch.bool)
        self.last_demoted = torch.zeros(n, device=device, dtype=torch.bool)
        self.last_failed = torch.zeros(n, device=device, dtype=torch.bool)
        cfg = env.cfg.terrain
        if getattr(env, 'custom_origins', False):
            cumulative = torch.tensor(cfg.terrain_proportions, device=device).cumsum(0)
            choice = env.terrain_types.float() / cfg.num_cols + .001
            self.is_stair = (choice >= cumulative[1]) & (choice < cumulative[3])
            self.direction = torch.where(choice < cumulative[2], 1., -1.)
        else:
            self.direction = torch.ones(n, device=device)
        # Match terrain_utils.pyramid_stairs_terrain's integer-grid loop.
        pixels = int(cfg.terrain_length / cfg.horizontal_scale)
        width = int(.31 / cfg.horizontal_scale)
        self.step_width = width * cfg.horizontal_scale
        self.risers = math.ceil((pixels - int(3. / cfg.horizontal_scale)) / (2 * width))
        self.platform_half = (pixels / 2 - self.risers * width) * cfg.horizontal_scale

    def reset(self, ids):
        for value in (self.best, self.wheel_best, self.candidate, self.hold, self.progress_reward,
                      self.requested_distance, self.directed_distance, self.moving_time,
                      self.relief, self.ground_span):
            value[ids] = 0.

    def ground_heights(self):
        e = self.env
        if e.height_samples is None:
            return torch.zeros_like(e.feet_pos[:, :, 2])
        cfg = e.cfg.terrain
        indices = ((e.feet_pos[:, :, :2] + cfg.border_size) / cfg.horizontal_scale).long()
        x = indices[:, :, 0].clamp(0, e.height_samples.shape[0]-1)
        y = indices[:, :, 1].clamp(0, e.height_samples.shape[1]-1)
        return e.height_samples[x, y].float() * cfg.vertical_scale

    def update(self):
        e = self.env
        speed = e.commands[:, :2].norm(dim=1)
        moving = e.commands[:, :3].norm(dim=1) > e.cfg.rewards.reward_command_threshold
        travel = (e.base_lin_vel[:, :2] * e.commands[:, :2]).sum(1) / speed.clamp(min=.1)
        self.requested_distance += speed * e.dt
        self.directed_distance += travel * e.dt
        self.moving_time += moving.float() * e.dt
        ground = self.ground_heights()
        contact = e.contact_forces[:, e.feet_indices, 2] > 1.
        grounded = ((e.feet_pos[:, :, 2] - ground - .096).abs() < .045) & contact
        upright = -e.projected_gravity[:, 2] > .85
        stable = upright & (e.base_ang_vel.norm(dim=1) < 1.5)
        self.ground_span = ground.max(1).values - ground.min(1).values
        # This relief works on ALL uneven terrain, in any travel direction.
        self.relief = ((self.ground_span - .03) / .17).clamp(0, 1) * (
            moving & stable & (grounded.sum(1) >= 3)).float()
        cfg = e.cfg.terrain
        height = cfg.min_step_height + e.terrain_levels.float() / max(cfg.num_rows-1, 1) * (
            cfg.max_step_height - cfg.min_step_height)
        height = torch.round(height / cfg.vertical_scale) * cfg.vertical_scale
        radial = (e.feet_pos[:, :, :2] - e.env_origins[:, None, :2]).abs().amax(2)
        height_steps = torch.round((ground - e.env_origins[:, None, 2]) * self.direction[:, None] / height[:, None])
        # The heightfield is authoritative. An independent floating-point floor
        # disagrees near grid edges (and after triangle vertices move to form
        # vertical faces). Use XY only as a tolerant sanity check for this tread.
        boundary = self.platform_half + (height_steps - 1) * self.step_width
        on_patch = radial < cfg.terrain_length / 2
        matching_surface = ((height_steps >= 1) & (height_steps <= self.risers)
            & (radial >= boundary - cfg.horizontal_scale)
            & (radial <= boundary + self.step_width + cfg.horizontal_scale) & on_patch)
        translating = speed > e.cfg.rewards.reward_command_threshold
        active = translating & stable & self.is_stair

        # TPOUT-style per-wheel milestones: normal alternating support and action
        # exploration must not erase another wheel's already verified landing.
        landed = grounded & matching_surface & active[:, None]
        candidate = torch.where(landed, height_steps, self.wheel_best)
        gain = (candidate - self.wheel_best).clamp(min=0)
        self.wheel_best = torch.maximum(self.wheel_best, candidate)
        # Same total budget as before: 0.5 reward per full four-wheel riser.
        self.progress_reward = gain.mean(1) / e.dt

        # Historical landings alone are insufficient: all wheels must currently
        # be beyond the milestone, the body must have gained/lost the matching
        # elevation, and at least three wheels must be supported while stable.
        steps = self.wheel_best.min(1).values
        body_gain = (e.root_states[:, 2] - e.env_origins[:, 2]
                     - e.commands[:, 4]) * self.direction
        body_radius = (e.root_states[:, :2] - e.env_origins[:, :2]).abs().amax(1)
        complete = (active & (grounded.sum(1) >= 3)
            & (height_steps.min(1).values >= steps)
            & (body_gain >= steps * height - .10)
            & (body_radius >= self.platform_half + (steps - 1) * self.step_width)
            & (body_radius <= cfg.terrain_length / 2 + .5))
        self.best = torch.maximum(self.best, torch.where(complete, steps, 0.))
        self.candidate = steps
        self.hold = torch.where(complete, self.hold + e.dt, 0.)

        # Give bounded posture relief before the first wheel lands, as TPOUT
        # does near a real riser. Flat ground, zero command, and multi-wheel
        # flailing retain their existing penalties.
        edges = self.platform_half + torch.arange(self.risers, device=e.device) * self.step_width
        near_edge = ((radial[:, :, None] - edges).abs().amin(dim=(1, 2)) < .14)
        negotiating = active & near_edge & (grounded.sum(1) >= 3)
        edge_relief = (height / .20).clamp(0, 1) * negotiating.float()
        self.relief = torch.maximum(self.relief, edge_relief)

    def stair_levels(self, ids, failed):
        e = self.env
        required = torch.tensor(e.cfg.terrain.required_stair_steps, device=e.device)[e.terrain_levels[ids]]
        practiced = self.requested_distance[ids] >= 2.
        completed = self.best[ids] >= required
        mature = e.episode_length_buf[ids] * e.dt >= .8 * e.max_episode_length_s
        up = practiced & completed & mature & ~failed
        # Standing episodes retain their difficulty. Failures after an earlier
        # milestone cannot promote. Partial flights at higher levels hold.
        down = practiced & (failed | ((self.best[ids] < 1) & ~completed)) & ~up
        self.last_promoted[ids] = up & (e.terrain_levels[ids] < e.max_terrain_level-1)
        self.last_demoted[ids] = down & (e.terrain_levels[ids] > 0)
        self.last_failed[ids] = failed
        return (e.terrain_levels[ids] + up.long() - down.long()).clamp(0, e.max_terrain_level-1)

    def stall_penalty(self):
        e = self.env
        speed = e.commands[:, :2].norm(dim=1)
        travel = (e.base_lin_vel[:, :2] * e.commands[:, :2]).sum(1) / speed.clamp(min=.1)
        near_steps = (e.root_states[:, :2]-e.env_origins[:, :2]).abs().amax(1) > self.platform_half-.5
        active = self.is_stair & (speed > .1) & near_steps & (self.moving_time > 1.)
        return ((.5*speed-travel) / speed.clamp(min=.1)).clamp(0, 1) * active.float()
