import sys
import unittest
from pathlib import Path

import numpy as np
import torch
from gym import spaces
from qlib.rl.order_execution.network import Recurrent

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
from intraday_attention import IntradayAttentionRecurrent
from time_slot_policy import TimeSlotAttentionRecurrent, TimeSlotRecurrent


class CombinedAttentionTest(unittest.TestCase):
    def test_combination_retains_each_branch_and_masks_unseen_bars(self):
        space = spaces.Dict({"data_processed": spaces.Box(-np.inf, np.inf, (48, 5), dtype=np.float32)})
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            nets = []
            for cls in (Recurrent, TimeSlotRecurrent, IntradayAttentionRecurrent, TimeSlotAttentionRecurrent):
                torch.manual_seed(42)
                nets.append(cls(space))
            baseline, d, f, combined = nets
            obs = {"data_processed": torch.randn(2, 48, 5), "cur_tick": torch.tensor([0, 30]),
                   "cur_step": torch.tensor([0, 5]), "position_history": torch.ones(2, 8),
                   "target": torch.ones(2), "num_step": torch.full((2,), 8), "acquiring": torch.zeros(2),
                   "slot_prior_bps": torch.tensor([[6., 10.], [3., -2.]])}

            def sources(net):
                return net._source_features(obs, torch.device("cpu"))[0][0]

            initial = sources(baseline)
            torch.testing.assert_close(sources(combined), initial, rtol=0, atol=0)
            f.attention_gate.fill_(0.7)
            combined.attention_gate.copy_(f.attention_gate)
            attention = sources(f)
            self.assertFalse(torch.allclose(attention, initial))
            torch.testing.assert_close(sources(combined), attention, rtol=0, atol=0)
            d.slot_prior_weight.normal_()
            combined.slot_prior_weight.copy_(d.slot_prior_weight)
            merged = sources(combined)
            torch.testing.assert_close(merged, attention + (sources(d) - initial))
            self.assertFalse(torch.allclose(merged, attention))
            for row, tick in enumerate(obs["cur_tick"]):
                obs["data_processed"][row, tick:] += 500
            torch.testing.assert_close(sources(combined), merged, rtol=0, atol=0)
            combined.attention_gate.zero_()
            torch.testing.assert_close(sources(combined), sources(d), rtol=0, atol=0)
