"""OPDS ablation C: initialize the market GRU with the preceding trading session."""
from dataclasses import dataclass
from functools import cached_property, lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from gym import spaces
from qlib.rl.data.base import BaseIntradayProcessedData, ProcessedDataProvider
from qlib.rl.order_execution.interpreter import FullHistoryStateInterpreter
from qlib.rl.order_execution.network import Recurrent


@lru_cache(maxsize=4)
def _calendar_sessions(path):
    ticks = pd.DatetimeIndex(pd.read_csv(path, header=None, parse_dates=[0]).iloc[:, 0])
    if not ticks.is_unique or not ticks.is_monotonic_increasing:
        raise ValueError("Expected a strictly increasing exchange calendar")
    return ticks.groupby(ticks.normalize())


@dataclass
class SessionPair(BaseIntradayProcessedData):
    today: pd.DataFrame
    yesterday: pd.DataFrame
    has_history: bool


class PreviousSessionDataProvider(ProcessedDataProvider):
    def __init__(self, data_dir, feature_columns_today, calendar_path, data_ticks, history_lag=1):
        if not isinstance(history_lag, int) or history_lag < 1:
            raise ValueError("history_lag must be a positive number of trading sessions")
        self.feature_dir = Path(data_dir) / "feature"
        self.columns = list(feature_columns_today)
        self.data_ticks = data_ticks
        self.calendar = _calendar_sessions(Path(calendar_path).resolve())
        days = list(self.calendar)
        self.previous_dates = dict(zip(days[history_lag:], days))
        self._stock_days = {}
        self._pairs = {}

    def __deepcopy__(self, memo):
        # Qlib copies the interpreter for each dummy environment. Market data are read-only
        # and keyed by instrument/date, so the environments can share one archive cache.
        return self

    def session_pair(self, stock, date):
        key = (stock, date)
        if key in self._pairs:
            return self._pairs[key]
        if stock not in self._stock_days:
            dataset = pd.read_pickle(self.feature_dir / f"{stock}.pkl")
            features = dataset.handler.fetch(level=None).xs(stock, level="instrument")[self.columns].sort_index()
            self._stock_days[stock] = {day: frame for day, frame in features.groupby(features.index.normalize(), sort=False)}
        stock_days = self._stock_days[stock]
        today = stock_days[date]
        if len(today) != self.data_ticks or not today.index.equals(self.calendar[date]):
            raise ValueError(f"Invalid current-session bars for {stock} on {date}")
        prev_date = self.previous_dates.get(date)
        previous = stock_days.get(prev_date)
        available = (previous is not None and len(previous) == self.data_ticks
                     and previous.index.equals(self.calendar[prev_date])
                     and np.isfinite(previous.to_numpy()).all())
        if not available:
            previous = pd.DataFrame(0.0, index=today.index, columns=self.columns, dtype=np.float32)
        pair = SessionPair(today, previous, bool(available))
        self._pairs[key] = pair
        return pair

    def get_data(self, stock_id, date, feature_dim, time_index):
        if feature_dim != len(self.columns):
            raise ValueError("Feature count differs from the OPDS observation space")
        return self.session_pair(stock_id, date)

    def coverage(self, order_dir):
        result = {}
        for split in ("train", "valid"):
            orders = pd.concat([pd.read_pickle(p) for p in sorted((Path(order_dir) / split).glob("*.target"))])
            keys = orders.index.to_frame(index=False)
            covered = sum(self.session_pair(stock, pd.Timestamp(date)).has_history
                          for stock, date in zip(keys.instrument, keys.date))
            result[split] = {"orders": len(keys), "with_history": covered, "without_history": len(keys) - covered}
        return result


class PreviousSessionStateInterpreter(FullHistoryStateInterpreter):
    @cached_property
    def observation_space(self):
        return spaces.Dict({**super().observation_space.spaces, "has_previous_session": spaces.Discrete(2)})

    def interpret(self, state):
        obs = super().interpret(state)
        date = pd.Timestamp(state.order.start_time.date())
        pair = self.processed_data_provider.session_pair(state.order.stock_id, date)
        obs["has_previous_session"] = np.int32(pair.has_history)
        return obs


class PreviousSessionRecurrent(Recurrent):
    def _source_features(self, obs, device):
        # Use the same public encoder for both sessions, preserving Vanilla's parameter set.
        _, hidden = self.raw_rnn(self.raw_fc(obs["data_processed_prev"]))
        available = obs["has_previous_session"].reshape(1, -1, 1).bool()
        if isinstance(hidden, tuple):  # LSTM has both a hidden and a cell state.
            hidden = tuple(h.masked_fill(~available, 0) for h in hidden)
        else:
            hidden = hidden.masked_fill(~available, 0)
        today = obs["data_processed"]
        padded = torch.cat((torch.zeros_like(today[:, :1]), today), dim=1)
        market, _ = self.raw_rnn(self.raw_fc(padded), hidden)
        rows = torch.arange(today.size(0), device=device)

        # Vanilla's private and direction branches, including its decision-time indexing.
        position = obs["position_history"] / obs["target"].unsqueeze(-1)
        steps = torch.arange(position.size(-1), device=device) / obs["num_step"].float().unsqueeze(-1)
        private, _ = self.pri_rnn(self.pri_fc(torch.stack((position.float(), steps), dim=-1)))
        acquiring = obs["acquiring"]
        direction = self.dire_fc(torch.stack((acquiring, 1 - acquiring), dim=-1).float())
        return [market[rows, obs["cur_tick"].long()], private[rows, obs["cur_step"].long()], direction], market
