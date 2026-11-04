"""Tensor helpers shared by the environment and simulator-free tests."""
import torch


def horizontal_frame(vectors, quaternion):
    """World vectors -> yaw-only frame; quaternion order is xyzw."""
    x, y, z, w = quaternion.unbind(-1)
    yaw = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y.square() + z.square()))
    c, s = torch.cos(yaw), torch.sin(yaw)
    return torch.stack((c * vectors[:, 0] + s * vectors[:, 1],
                        -s * vectors[:, 0] + c * vectors[:, 1],
                        vectors[:, 2]), dim=-1)


def ease(value):
    value = value.clamp(0.0, 1.0)
    return value.square() * (3.0 - 2.0 * value)


def gait_targets(phase, moving, duty_factor):
    """Left/right phase offsets, double support and swing height envelopes."""
    leg_phase = torch.remainder(phase[:, None] + phase.new_tensor([0.0, 0.5]), 1.0)
    stance = (leg_phase < duty_factor) | ~moving[:, None]
    swing = ((leg_phase - duty_factor) / (1.0 - duty_factor)).clamp(0, 1)
    height = torch.sin(torch.pi * swing) * (~stance).float()
    return stance, height


def center_of_mass(body_state, masses, local_com):
    """World COM using each environment's randomized mass and local COM offsets."""
    xyz = body_state[:, :, 3:6]
    w = body_state[:, :, 6:7]
    uv = torch.cross(xyz, local_com, dim=-1)
    rotated = local_com + 2.0 * (w * uv + torch.cross(xyz, uv, dim=-1))
    center = body_state[:, :, :3] + rotated
    return (center * masses[:, :, None]).sum(1) / masses.sum(1, keepdim=True)


def pressure_center(foot_position, vertical_force, threshold=3.0):
    weights = torch.where(vertical_force > threshold, vertical_force, 0.0)
    total = weights.sum(1, keepdim=True)
    weighted = (foot_position * weights[:, :, None]).sum(1) / total.clamp(min=1e-6)
    return torch.where(total > 0, weighted, foot_position.mean(1)), total[:, 0] > 0
