"""History-based velocity and COM/COP estimation, sharing one PPO optimizer."""
import torch
from torch import nn
from rl.Backflip.actor_critic import AsymmetricActorCritic, _mlp


class HistoryActor(nn.Module):
    def __init__(self, frame_dim, history_length, hidden_dims, activation):
        super().__init__()
        self.frame_dim = frame_dim
        self.history_length = history_length
        self.encoder = _mlp(frame_dim * history_length, (256, 128), 6, "relu")
        self.policy = _mlp(frame_dim + 6, hidden_dims, 12, activation)

    def forward(self, history):
        estimate = self.encoder(history)
        return self.policy(torch.cat((history[:, -self.frame_dim:], estimate), dim=-1))


class StandActorCritic(AsymmetricActorCritic):
    def __init__(self, num_actor_obs, num_critic_obs, num_actions,
                 frame_dim=49, history_length=4,
                 actor_hidden_dims=(256, 128, 64), activation="elu",
                 zero_init_actor_output=False, **kwargs):
        if num_actor_obs != frame_dim * history_length or num_critic_obs != frame_dim + 9:
            raise ValueError("Stand observation dimensions do not match history/critic layout")
        if num_actions != 12:
            raise ValueError("Go2 stand expects 12 joint actions")
        super().__init__(num_actor_obs, num_critic_obs, num_actions,
                         actor_hidden_dims=actor_hidden_dims, activation=activation, **kwargs)
        self.frame_dim = frame_dim
        self.actor = HistoryActor(frame_dim, history_length, actor_hidden_dims, activation)
        if zero_init_actor_output:
            # Begin with the verified joint reference, then learn residual corrections.
            nn.init.zeros_(self.actor.policy[-1].weight)
            nn.init.zeros_(self.actor.policy[-1].bias)

    def estimator_loss(self, actor_obs, critic_obs):
        predicted = self.actor.encoder(actor_obs)
        target = critic_obs[:, self.frame_dim:self.frame_dim + 6].detach()
        velocity = (predicted[:, :3] - target[:, :3]).square().mean()
        balance = (predicted[:, 3:] - target[:, 3:]).square().mean()
        return velocity, balance
