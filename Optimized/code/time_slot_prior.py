"""Historical stock-specific price advantages for the eight OPDS execution windows."""
from functools import lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd


SLOT_START_MINUTES = (570, 600, 630, 660, 780, 810, 840, 870)
# 09:30–14:54 in the archived exchange config. The last window ends after five bars.
_BAR_COUNTS = np.array([6, 6, 6, 6, 6, 6, 6, 5])
_BAR_MINUTES = np.concatenate([start + 5 * np.arange(count)
                               for start, count in zip(SLOT_START_MINUTES, _BAR_COUNTS)])
_BAR_STARTS = np.r_[0, _BAR_COUNTS.cumsum()[:-1]]


class TimeSlotPrior:
    """Running means from complete training days only; all values are gross PA in bp."""

    def __init__(self, order_dir, feature_root_dir):
        paths = sorted((Path(order_dir) / "train").glob("*.target"))
        if not paths:
            raise ValueError(f"No training order files found under {order_dir}/train")
        orders = pd.concat([pd.read_pickle(path) for path in paths])
        if orders.empty:
            raise ValueError("A time-slot prior requires training orders")
        self._table = {}
        for stock, group in orders.groupby(level="instrument"):
            days = pd.DatetimeIndex(group.index.get_level_values("date")).normalize().unique().sort_values()
            path = Path(feature_root_dir) / "backtest" / f"{stock}.pkl"
            handler = pd.read_pickle(path).handler
            end = days[-1] + pd.Timedelta(minutes=int(_BAR_MINUTES[-1]))
            frame = handler.fetch(pd.IndexSlice[stock, days[0]:end], level=None)
            quotes = frame.loc[frame.index.get_level_values("instrument") == stock, "$close0"].droplevel("instrument")
            ticks = days.to_numpy()[:, None] + _BAR_MINUTES.astype("timedelta64[m]")
            prices = quotes.reindex(ticks.ravel()).to_numpy(dtype=np.float64).reshape(len(days), -1)

            # Use a common complete price path for the window average and its daily TWAP.
            usable = (np.isfinite(prices) & (prices > 0)).all(axis=1)
            prices = prices[usable]
            slot_prices = np.add.reduceat(prices, _BAR_STARTS, axis=1) / _BAR_COUNTS
            daily_pa = 10000 * (slot_prices / prices.mean(axis=1, keepdims=True) - 1)
            running_mean = np.cumsum(daily_pa, axis=0) / np.arange(1, len(prices) + 1)[:, None]
            self._table[str(stock)] = (days[usable].to_numpy(dtype="datetime64[D]"), running_mean)

    def __deepcopy__(self, memo):
        # Dummy vector environments copy the interpreter; every environment can share this table.
        return self

    def features(self, stock_id, date, slot, *, is_buy=False):
        """Return current-slot PA and the advantage of the best still-available slot."""
        if not isinstance(slot, (int, np.integer)) or not 0 <= slot < len(SLOT_START_MINUTES):
            raise ValueError(f"Invalid 30-minute slot: {slot}")
        history = self._table.get(stock_id)
        if history is None:
            return np.zeros(2, dtype=np.float32)
        dates, until_day = history
        day = np.datetime64(pd.Timestamp(date).date(), "D")
        # Each row includes the closing prices from its date. Only earlier rows are visible.
        count = dates.searchsorted(day, side="left")
        if count == 0:
            return np.zeros(2, dtype=np.float32)
        remaining = until_day[count - 1, slot:]
        if is_buy:
            remaining = -remaining
        return np.array([remaining[0], remaining.max() - remaining[0]], dtype=np.float32)

    def save(self, path):
        """Atomically save the per-stock as-of tables so evaluation can reproduce a run."""
        path = Path(path)
        stocks, dates, means = [], [], []
        for stock, (trading_dates, running_mean) in self._table.items():
            stocks.extend([stock] * len(trading_dates))
            dates.append(trading_dates)
            means.append(running_mean)
        with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
            temporary = Path(tmp.name)
        try:
            with temporary.open("wb") as stream:
                np.savez_compressed(stream, version=1, stocks=np.asarray(stocks, dtype=str),
                                    dates=np.concatenate(dates), means=np.concatenate(means))
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)

    @classmethod
    def load(cls, path):
        path = Path(path).resolve(strict=True)
        stat = path.stat()
        return cls._load_snapshot(path, stat.st_mtime_ns, stat.st_size)

    @classmethod
    @lru_cache(maxsize=8)
    def _load_snapshot(cls, path, mtime_ns, size):
        with np.load(path, allow_pickle=False) as data:
            stocks, dates, means = data["stocks"], data["dates"], data["means"]
            if (data["version"].item() != 1 or stocks.ndim != 1 or stocks.dtype.kind != "U"
                    or dates.shape != stocks.shape or dates.dtype != np.dtype("datetime64[D]")
                    or means.shape != (len(stocks), len(SLOT_START_MINUTES))
                    or np.isnat(dates).any() or not np.isfinite(means).all()):
                raise ValueError(f"Invalid time-slot prior snapshot: {path}")
        instance = cls.__new__(cls)
        instance._table = {}
        for stock in np.unique(stocks):
            mask = stocks == stock
            trading_dates = dates[mask]
            if np.any(trading_dates[1:] <= trading_dates[:-1]):
                raise ValueError(f"Unordered or duplicate time-slot prior dates for {stock}")
            instance._table[str(stock)] = (trading_dates, means[mask])
        return instance
