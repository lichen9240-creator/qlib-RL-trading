import sys
import unittest
from pathlib import Path

import numpy as np
import torch
from gym import spaces
from qlib.rl.order_execution.network import Recurrent
from qlib.rl.order_execution.policy import PPO

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
from intraday_attention import IntradayAttentionRecurrent


class IntradayAttentionTest(unittest.TestCase):
    def setUp(self):
        space = spaces.Dict({"data_processed": spaces.Box(-np.inf, np.inf, (48, 5), dtype=np.float32)})
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            self.vanilla = PPO(Recurrent(space), space, spaces.Discrete(5), lr=1e-4)
            torch.manual_seed(42)
            self.net = IntradayAttentionRecurrent(space)
            self.candidate = PPO(self.net, space, spaces.Discrete(5), lr=1e-4)
            self.obs = {
                "data_processed": torch.randn(4, 48, 5), "cur_tick": torch.tensor([0, 1, 6, 42]),
                "cur_step": torch.tensor([0, 0, 1, 7]), "position_history": torch.ones(4, 8),
                "target": torch.ones(4), "num_step": torch.full((4,), 8), "acquiring": torch.zeros(4),
            }

    def test_zero_gate_reproduces_vanilla_and_receives_gradient(self):
        shared = self.candidate.state_dict()
        for name, weight in self.vanilla.state_dict().items():
            torch.testing.assert_close(shared[name], weight, rtol=0, atol=0)
        candidate_count = sum(p.numel() for p in self.candidate.parameters())
        vanilla_count = sum(p.numel() for p in self.vanilla.parameters())
        self.assertEqual(candidate_count - vanilla_count, 1025)
        probabilities = self.candidate.actor(self.obs)[0]
        values = self.candidate.critic(self.obs)
        torch.testing.assert_close(probabilities, self.vanilla.actor(self.obs)[0], rtol=0, atol=0)
        torch.testing.assert_close(values, self.vanilla.critic(self.obs), rtol=0, atol=0)
        (probabilities[:, 0].sum() + values.sum()).backward()
        self.assertGreater(self.net.attention_gate.grad.abs().item(), 0)

    def test_active_attention_uses_only_completed_bars(self):
        with torch.no_grad():
            self.net.attention_gate.fill_(0.8)
        probabilities = self.candidate.actor(self.obs)[0]
        values = self.candidate.critic(self.obs)
        self.assertTrue(torch.isfinite(probabilities).all() and torch.isfinite(values).all())
        # At the open and with just one completed bar, the sole value equals Vanilla's.
        baseline = self.vanilla.actor(self.obs)[0]
        torch.testing.assert_close(probabilities[:2], baseline[:2], rtol=0, atol=0)
        self.assertFalse(torch.allclose(probabilities[2:], baseline[2:]))
        altered = {k: v.clone() for k, v in self.obs.items()}
        for row, tick in enumerate(self.obs["cur_tick"]):
            altered["data_processed"][row, tick:] += 1000
        torch.testing.assert_close(self.candidate.actor(altered)[0], probabilities, rtol=0, atol=0)
        torch.testing.assert_close(self.candidate.critic(altered), values, rtol=0, atol=0)
        (probabilities[:, 0].sum() + values.sum()).backward()
        for projection in (self.net.attention_query, self.net.attention_key):
            gradient = projection.weight.grad
            self.assertTrue(torch.isfinite(gradient).all())
            self.assertGreater(gradient.abs().sum().item(), 0)
