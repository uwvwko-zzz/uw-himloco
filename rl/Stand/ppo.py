from copy import deepcopy
import torch
from rl.Backflip.ppo import AsymmetricPPO


class StandPPO(AsymmetricPPO):
    def __init__(self, *args, estimator_coef=1.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.estimator_coef = estimator_coef
        self.estimator_metrics = {}
        self.teacher_actor = None
        self.teacher_coef = 0.0
        self.teacher_phase_range = (0.0, 1.0)

    def set_teacher(self, actor, coefficient, phase_range, state_dict=None):
        self.teacher_actor = deepcopy(actor).to(self.device).eval()
        if state_dict is not None:
            self.teacher_actor.load_state_dict(state_dict, strict=True)
        for parameter in self.teacher_actor.parameters():
            parameter.requires_grad_(False)
        self.teacher_coef = coefficient
        self.teacher_phase_range = tuple(phase_range)

    def auxiliary_loss(self, actor_obs, critic_obs):
        velocity, balance = self.actor_critic.estimator_loss(actor_obs, critic_obs)
        self.estimator_metrics = {
            "velocity_mse": velocity.detach().item(),
            "com_cop_mse": balance.detach().item(),
        }
        loss = self.estimator_coef * (velocity + balance)
        if self.teacher_actor is not None:
            frame = actor_obs[:, -self.actor_critic.frame_dim:]
            phase = frame[:, 48]
            mask = (frame[:, 47] > 0.99) & (phase >= self.teacher_phase_range[0]) \
                & (phase < self.teacher_phase_range[1])
            if mask.any():
                with torch.no_grad():
                    reference = self.teacher_actor(actor_obs[mask])
                predicted = self.actor_critic.actor(actor_obs[mask])
                teacher_loss = (predicted - reference).square().mean()
                loss = loss + self.teacher_coef * teacher_loss
                self.estimator_metrics["teacher_action_mse"] = teacher_loss.detach().item()
        return loss
