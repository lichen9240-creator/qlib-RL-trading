"""OPDS ablation F lets order progress select among completed intraday bars."""
import math

import torch
from qlib.rl.order_execution.network import Recurrent
from torch import nn


class IntradayAttentionRecurrent(Recurrent):
    def _init_extra_branches(self):
        # Qlib builds the extractor on CPU before moving the policy to its device.
        # Preserve the initialization of Vanilla's fusion layers and both PPO heads.
        with torch.random.fork_rng(devices=[]):
            self.attention_query = nn.Linear(self.hidden_dim, 8, bias=False)
            self.attention_key = nn.Linear(self.hidden_dim, 8, bias=False)
        self.attention_gate = nn.Parameter(self.raw_fc[0].weight.new_zeros(()))

    def _source_features(self, obs, device):
        sources, history = super()._source_features(obs, device)
        current, private, _ = sources
        query = self.attention_query(private)
        keys = self.attention_key(history)
        scores = torch.bmm(keys, query.unsqueeze(-1)).squeeze(-1) / math.sqrt(query.shape[-1])

        # Index 0 encodes the leading zero. Indices 1..cur_tick encode completed
        # bars. At the open, attend only to index 0 so every row has a valid score.
        indices = torch.arange(history.shape[1], device=device)
        cur_tick = obs["cur_tick"].long().unsqueeze(1)
        visible = (indices <= cur_tick) & ((indices > 0) | (cur_tick == 0))
        weights = scores.masked_fill(~visible, -torch.inf).softmax(dim=1)
        context = torch.bmm(weights.unsqueeze(1), history).squeeze(1)
        sources[0] = current + self.attention_gate.tanh() * (context - current)
        return sources, history
