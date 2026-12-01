import sys
import unittest
from pathlib import Path

import pandas as pd
import torch
from qlib.rl.order_execution.network import Recurrent
from qlib.rl.order_execution.policy import PPOActor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
from previous_session import PreviousSessionDataProvider, PreviousSessionRecurrent, PreviousSessionStateInterpreter


class PreviousSessionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.columns = ["$high", "$low", "$open", "$close", "$volume"]
        cls.provider = PreviousSessionDataProvider(
            ROOT / "data/pickle", cls.columns, ROOT / "data/bin/calendars/5min.txt", 48)
        cls.interpreter = PreviousSessionStateInterpreter(8, 48, 5, cls.provider)

    def test_reference_bars_across_weekends_holidays_and_split(self):
        stock = "SH600000"
        archive = pd.read_pickle(ROOT / "data/pickle/feature" / f"{stock}.pkl")
        raw = archive.handler.fetch(level=None).xs(stock, level="instrument")[self.columns]
        for current, previous in [("2021-07-02", "2021-07-01"), ("2021-07-05", "2021-07-02"),
                                  ("2020-10-09", "2020-09-30"), ("2021-07-01", "2021-06-30")]:
            with self.subTest(current=current):
                pair = self.provider.session_pair(stock, pd.Timestamp(current))
                self.assertTrue(pair.has_history)
                pd.testing.assert_frame_equal(pair.yesterday, raw.loc[previous])
                pd.testing.assert_frame_equal(pair.today, raw.loc[current])
        first = self.provider.session_pair(stock, pd.Timestamp("2020-01-02"))
        self.assertFalse(first.has_history)
        self.assertTrue((first.yesterday.to_numpy() == 0).all())

    def test_hidden_state_mask_and_causal_action_probabilities(self):
        torch.manual_seed(42)
        space = self.interpreter.observation_space
        original = PPOActor(Recurrent(space), 5).eval()
        candidate = PPOActor(PreviousSessionRecurrent(space), 5).eval()
        candidate.load_state_dict(original.state_dict(), strict=True)
        obs = {"data_processed": torch.randn(2, 48, 5), "data_processed_prev": torch.randn(2, 48, 5),
               "has_previous_session": torch.zeros(2), "cur_tick": torch.tensor([0, 6]),
               "cur_step": torch.tensor([0, 1]), "position_history": torch.ones(2, 8),
               "target": torch.ones(2), "num_step": torch.full((2,), 8), "acquiring": torch.zeros(2)}
        with torch.no_grad():
            baseline = original(obs)[0]
            torch.testing.assert_close(candidate(obs)[0], baseline)
            obs["has_previous_session"].fill_(1)
            with_history = candidate(obs)[0]
            self.assertFalse(torch.allclose(with_history[0], baseline[0]))
            for row, tick in enumerate(obs["cur_tick"]):
                obs["data_processed"][row, tick:] += 1000
            torch.testing.assert_close(candidate(obs)[0], with_history)
