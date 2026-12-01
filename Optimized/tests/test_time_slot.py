import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from qlib.rl.data.base import ProcessedDataProvider
from qlib.rl.order_execution.network import Recurrent
from qlib.rl.order_execution.policy import PPOActor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
from time_slot_policy import TimeSlotRecurrent, TimeSlotStateInterpreter
from time_slot_prior import TimeSlotPrior


DATES = pd.to_datetime(["2021-06-28", "2021-06-29", "2021-06-30", "2021-07-01", "2021-07-02"])
STOCK = "SH600000"
SLOTS = np.array([[98, 100, 101, 96, 108, 103, 90, 106],
                  [94, 108, 109, 110, 95, 88, 89, 120],
                  [81, 84, 98, 100, 105, 110, 121, 97]], dtype=float)


def ticks(date):
    morning = pd.date_range(date + pd.Timedelta("09:30:00"), periods=24, freq="5min")
    afternoon = pd.date_range(date + pd.Timedelta("13:00:00"), periods=24, freq="5min")
    return morning.append(afternoon).rename("datetime")


class QuoteHandler:
    def __init__(self, frame):
        self.frame = frame

    def fetch(self, selector, level=None):
        return self.frame.loc[selector, :]


def build_prior(root, prices=SLOTS, validation_price=123):
    train, quotes = root / "orders/train", root / "pickle/backtest"
    train.mkdir(parents=True)
    quotes.mkdir(parents=True)
    for stock, profile in ((STOCK, prices), ("SH600004", SLOTS[:, ::-1])):
        order_index = pd.MultiIndex.from_product([DATES[:3], [stock]], names=["date", "instrument"])
        orders = pd.DataFrame({"amount": [1e3, 2e5, 3e4], "order_type": 0}, index=order_index)
        orders.to_pickle(train / f"{stock}.pkl.target")
        frames = []
        for i, date in enumerate(DATES):
            values = np.repeat(profile[i], 6) * (i + 1) if i < 3 else np.linspace(1, validation_price, 48)
            # The archive includes 14:55. Both its price and the two validation days must be ignored.
            values[-1] = 1e6
            index = pd.MultiIndex.from_product([[stock], ticks(date)], names=["instrument", "datetime"])
            frames.append(pd.DataFrame({"$close0": values}, index=index))
        archive = SimpleNamespace(handler=QuoteHandler(pd.concat(frames)))
        pd.to_pickle(archive, quotes / f"{stock}.pkl")
    return TimeSlotPrior(root / "orders", root / "pickle")


def expected_features(history, slot):
    per_day_twap = np.average(history, axis=1, weights=[6] * 7 + [5])
    slot_means = ((history / per_day_twap[:, None] - 1) * 10000).mean(axis=0)
    return [slot_means[slot], slot_means[slot:].max() - slot_means[slot]]


class MarketData(ProcessedDataProvider):
    def get_data(self, stock_id, date, feature_dim, time_index):
        frame = pd.DataFrame(np.ones((len(time_index), feature_dim), dtype=np.float32), index=time_index)
        return SimpleNamespace(today=frame, yesterday=frame)


class TimeSlotTest(unittest.TestCase):
    def test_training_prefix_and_frozen_validation(self):
        with TemporaryDirectory(dir=ROOT) as tmp:
            root = Path(tmp)
            prior = build_prior(root / "original")
            for date in (DATES[0] - pd.Timedelta(days=1), DATES[0]):
                np.testing.assert_array_equal(prior.features(STOCK, date, 0), [0, 0])
            np.testing.assert_array_equal(prior.features("unseen", DATES[-1], 0), [0, 0])
            for i, date in enumerate(DATES[1:], start=1):
                for slot in range(8):
                    with self.subTest(date=date, slot=slot):
                        actual = prior.features(STOCK, date, slot)
                        self.assertEqual(actual.dtype, np.float32)
                        np.testing.assert_allclose(actual, expected_features(SLOTS[:min(i, 3)], slot), atol=0.002)
            sell_pa = np.array([prior.features(STOCK, DATES[-1], i)[0] for i in range(8)])
            for slot in range(8):
                buy = prior.features(STOCK, DATES[-1], slot, is_buy=True)
                np.testing.assert_allclose(buy, [-sell_pa[slot], sell_pa[slot] - sell_pa[slot:].min()], atol=0.002)
                np.testing.assert_allclose(prior.features("SH600004", DATES[-1], slot),
                                           expected_features(SLOTS[:, ::-1], slot), atol=0.002)

            changed = SLOTS.copy()
            changed[1:, 0] *= 5
            altered = build_prior(root / "changed", changed, validation_price=9e7)
            for slot in range(8):
                np.testing.assert_array_equal(prior.features(STOCK, DATES[1], slot),
                                              altered.features(STOCK, DATES[1], slot))
            self.assertFalse(np.allclose(prior.features(STOCK, DATES[-1], 0),
                                         altered.features(STOCK, DATES[-1], 0)))
            only_validation_changed = build_prior(root / "holdout", validation_price=9e7)
            for slot in range(8):
                np.testing.assert_array_equal(prior.features(STOCK, DATES[-1], slot),
                                              only_validation_changed.features(STOCK, DATES[-1], slot))

            incomplete = SLOTS.copy()
            incomplete[1, 4] = np.nan
            missing = build_prior(root / "missing", incomplete)
            for slot in range(8):
                np.testing.assert_allclose(missing.features(STOCK, DATES[-1], slot),
                                           expected_features(SLOTS[[0, 2]], slot), atol=0.002)

    def test_snapshot_and_interpreter_on_afternoon_and_terminal_steps(self):
        with TemporaryDirectory(dir=ROOT) as tmp:
            root = Path(tmp)
            prior = build_prior(root)
            snapshot = root / "time_slot_prior.npz"
            prior.save(snapshot)
            with patch("pandas.read_pickle", side_effect=AssertionError("snapshot must be self-contained")):
                restored = TimeSlotPrior.load(snapshot)
                interpreter = TimeSlotStateInterpreter(8, 48, 5, MarketData(), slot_prior_path=str(snapshot))
                for date in (DATES[0], DATES[1], DATES[-1]):
                    times = ticks(date)
                    for step in (0, 3, 4, 7, 8):
                        slot = min(7, step)
                        state = SimpleNamespace(
                            order=SimpleNamespace(stock_id=STOCK, start_time=times[0], amount=1e3, direction=0, BUY=1),
                            cur_step=step, cur_time=times[min(step * 6, 47)], ticks_index=times,
                            history_steps=pd.DataFrame({"position": [750.0] * step}), position=750.0)
                        obs = interpreter(state)
                        np.testing.assert_array_equal(obs["slot_prior_bps"], prior.features(STOCK, date, slot))
                        np.testing.assert_array_equal(obs["slot_prior_bps"], restored.features(STOCK, date, slot))
                # The time-of-day prior follows market time even for an order that starts after lunch.
                state.order.start_time = times[24]
                state.order.direction = 1
                state.cur_time, state.cur_step = times[24], 0
                state.history_steps = pd.DataFrame({"position": []})
                np.testing.assert_array_equal(interpreter(state)["slot_prior_bps"],
                                              prior.features(STOCK, DATES[-1], 4, is_buy=True))

    def test_vanilla_initialization_and_trainable_prior(self):
        with TemporaryDirectory(dir=ROOT) as tmp, torch.random.fork_rng(devices=[]):
            root = Path(tmp)
            snapshot = root / "time_slot_prior.npz"
            build_prior(root).save(snapshot)
            space = TimeSlotStateInterpreter(8, 48, 5, MarketData(), slot_prior_path=str(snapshot)).observation_space
            torch.manual_seed(42)
            baseline = PPOActor(Recurrent(space), 5)
            torch.manual_seed(42)
            net = TimeSlotRecurrent(space)
            candidate = PPOActor(net, 5)
            obs = {"data_processed": torch.randn(2, 48, 5), "data_processed_prev": torch.zeros(2, 48, 5),
                   "cur_tick": torch.tensor([0, 24]), "cur_step": torch.tensor([0, 4]),
                   "position_history": torch.ones(2, 8), "target": torch.ones(2), "num_step": torch.full((2,), 8),
                   "acquiring": torch.zeros(2), "slot_prior_bps": torch.tensor([[10., 20.], [-5., 5.]])}
            vanilla_probs = baseline(obs)[0].detach()
            probs = candidate(obs)[0]
            torch.testing.assert_close(probs, vanilla_probs, rtol=0, atol=0)
            probs[0, 2].backward()
            grad = net.slot_prior_weight.grad
            self.assertTrue(torch.isfinite(grad).all() and grad.abs().sum() > 0)
            with torch.no_grad():
                net.slot_prior_weight.add_(grad * 100)
                self.assertFalse(torch.allclose(candidate(obs)[0], vanilla_probs))
                obs["slot_prior_bps"].zero_()
                torch.testing.assert_close(candidate(obs)[0], vanilla_probs, rtol=0, atol=0)
