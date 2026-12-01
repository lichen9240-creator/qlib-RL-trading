"""OPDS ablation D adds two historical stock-by-time-of-day features to Vanilla."""
from bisect import bisect_right
from functools import cached_property

import numpy as np
import torch
from gym import spaces
from qlib.rl.order_execution.interpreter import FullHistoryStateInterpreter
from qlib.rl.order_execution.network import Recurrent

from intraday_attention import IntradayAttentionRecurrent
from time_slot_prior import SLOT_START_MINUTES, TimeSlotPrior


class TimeSlotStateInterpreter(FullHistoryStateInterpreter):
    def __init__(self, max_step, data_ticks, data_dim, processed_data_provider, slot_prior_path):
        super().__init__(max_step, data_ticks, data_dim, processed_data_provider)
        self.slot_prior = TimeSlotPrior.load(slot_prior_path)

    @cached_property
    def observation_space(self):
        return spaces.Dict({
            **super().observation_space.spaces,
            "slot_prior_bps": spaces.Box(-np.inf, np.inf, shape=(2,), dtype=np.float32),
        })

    def interpret(self, state):
        obs = super().interpret(state)
        # The prior follows the exchange clock, also for orders starting later in the day.
        now = state.cur_time
        slot = max(0, bisect_right(SLOT_START_MINUTES, now.hour * 60 + now.minute) - 1)
        obs["slot_prior_bps"] = self.slot_prior.features(
            state.order.stock_id, now.date(), slot, is_buy=bool(obs["acquiring"])
        )
        return obs


class TimeSlotRecurrent(Recurrent):
    def _init_extra_branches(self):
        super()._init_extra_branches()
        # Keep Vanilla's initial state and RNG sequence, including its later PPO heads.
        self.slot_prior_weight = torch.nn.Parameter(self.raw_fc[0].weight.new_zeros((self.hidden_dim, 2)))

    def _source_features(self, obs, device):
        sources, market_history = super()._source_features(obs, device)
        # Use a fixed unit of 10 bp without fitting any scale on future days.
        scaled_prior = obs["slot_prior_bps"].to(dtype=self.slot_prior_weight.dtype) / 10.0
        sources[0] = sources[0] + torch.nn.functional.linear(scaled_prior, self.slot_prior_weight)
        return sources, market_history


class TimeSlotAttentionRecurrent(TimeSlotRecurrent, IntradayAttentionRecurrent):
    """Apply F to the visible GRU history, then add D's stock/time-slot features."""
