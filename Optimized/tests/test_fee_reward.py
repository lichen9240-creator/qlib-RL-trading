import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
from qlib.backtest.decision import OrderDir
from qlib.rl.order_execution.reward import PAPenaltyReward

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
from ablation_components import FeeAdjustedPAPenaltyReward


class FeeRewardTest(unittest.TestCase):
    def setUp(self):
        self.model = FeeAdjustedPAPenaltyReward(0.0005, 0.0015, 5.0, penalty=4, scale=0.01)

    def test_commission_by_direction_and_fill(self):
        self.assertEqual(self.model.fill_fees([10000], OrderDir.SELL).sum(), 15)
        self.assertEqual(self.model.fill_fees([1000] * 10, OrderDir.SELL).sum(), 50)
        self.assertEqual(self.model.fill_fees([10000], OrderDir.BUY).sum(), 5)
        self.assertEqual(self.model.fill_fees([0, 1e-5], OrderDir.SELL).sum(), 0)

    def test_only_new_fills_are_charged_and_scale_is_applied_once(self):
        ticks = pd.date_range("2021-07-01 09:30", periods=4, freq="5min")
        state = SimpleNamespace(
            order=SimpleNamespace(amount=1000, direction=OrderDir.SELL),
            history_steps=pd.DataFrame({"pa": [2, 1], "amount": [500, 500]},
                                       index=pd.Index(ticks[[0, 2]], name="datetime")),
            history_exec=pd.DataFrame({"amount": [500, 0, 100, 400], "trade_value": [5000, 0, 1000, 4000]},
                                      index=ticks),
            metrics={},
        )
        logs = {}
        self.model.log = logs.__setitem__
        self.model.env = SimpleNamespace(simulator=SimpleNamespace(twap_price=10))
        vanilla = PAPenaltyReward(penalty=4, scale=0.01)
        vanilla.log = logs.__setitem__
        self.assertAlmostEqual(self.model(state), vanilla(state) - 0.01 * 11)
        self.assertAlmostEqual(logs["order_fee_bps"], 18.5)
        no_cost = FeeAdjustedPAPenaltyReward(0, 0, 0, penalty=4, scale=0.01)
        no_cost.env, no_cost.log = self.model.env, self.model.log
        self.assertEqual(no_cost(state), vanilla(state))
