"""PPO actor with one action per distinct Vanilla order quantity."""
import torch
from gym.spaces import Discrete
from tianshou.data import to_torch
from torch import nn

from qlib.rl.order_execution.policy import PPO


class UniqueQuantityActor(nn.Module):
    def __init__(self, actor):
        super().__init__()
        self.extractor = actor.extractor
        self.layer_out = actor.layer_out

    def forward(self, obs, state=None, info=None):
        linear, softmax = self.layer_out
        obs = to_torch(obs, device=linear.weight.device)
        logits = linear(self.extractor(obs))

        # Action 4 represents the entire remainder. Intermediate labels apply
        # only when their original parent-order quantity is strictly smaller.
        # Match the interpreter's scalar arithmetic on fractional share counts:
        # rounding 0.75 * target to float32 first can merge two distinct requests.
        position, target = obs["position"].double(), obs["target"].double()
        last = obs["cur_step"] >= obs["num_step"] - 1
        active = ~last
        keep = torch.stack((
            active,
            active & (position > 0.25 * target),
            active & (position > 0.50 * target),
            active & (position > 0.75 * target),
            last | (position > 0),
        ), dim=-1)
        return softmax(logits.masked_fill(~keep, -torch.inf)), state


class UniqueActionPPO(PPO):
    """Use with Vanilla's fixed 0/25/50/75/100% interpreter and last-step override."""

    def __init__(self, network, obs_space, action_space, *args, **kwargs):
        if not isinstance(action_space, Discrete) or action_space.n != 5:
            raise ValueError("UniqueActionPPO requires the five Vanilla order fractions")
        super().__init__(network, obs_space, action_space, *args, **kwargs)
        # Qlib has already initialized or loaded the weights and Adam. Reuse
        # these same parameter objects and keep Tianshou's clipping reference in sync.
        self.actor = UniqueQuantityActor(self.actor)
        self._actor_critic.actor = self.actor
