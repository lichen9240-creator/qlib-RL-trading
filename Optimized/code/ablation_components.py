"""OPDS ablation components for relative scheduling and fee-adjusted rewards."""
import numpy as np
from gym.spaces import Discrete
from qlib.backtest.decision import OrderDir
from qlib.rl.interpreter import ActionInterpreter
from qlib.rl.order_execution.reward import PAPenaltyReward
from qlib.rl.order_execution.state import SAOEState


class RelativeScheduleActionInterpreter(ActionInterpreter[SAOEState, int, float]):
    def __init__(self, max_step: int):
        if max_step < 1:
            raise ValueError("max_step must be positive")
        self.max_step = max_step
        self._space = Discrete(5)

    @property
    def action_space(self) -> Discrete:
        return self._space

    def interpret(self, state: SAOEState, action: int) -> float:
        if not self._space.contains(action):
            raise ValueError(f"Invalid schedule action: {action}")
        remaining = state.position
        steps_left = self.max_step - state.cur_step
        if steps_left <= 1:
            return remaining
        unit = remaining / steps_left
        choices = (0.0, 0.5 * unit, unit, 2.0 * unit, remaining)
        return min(remaining, choices[action])


class FeeAdjustedPAPenaltyReward(PAPenaltyReward):
    """Charge exchange commissions on simulated five-minute fills (one child order per tick)."""

    def __init__(self, open_cost: float, close_cost: float, min_cost: float, **kwargs):
        super().__init__(**kwargs)
        self.rates = {OrderDir.BUY: open_cost, OrderDir.SELL: close_cost}
        self.min_cost = min_cost
        costs = (open_cost, close_cost, min_cost)
        if not all(np.isfinite(v) and v >= 0 for v in costs):
            raise ValueError("Commission rates and minimum fee must be finite and nonnegative")

    def fill_fees(self, trade_values, direction):
        values = np.abs(np.asarray(trade_values, dtype=float))
        if not np.isfinite(values).all():
            raise ValueError("Non-finite fill value")
        # Qlib Exchange._calc_trade_info_by_order treats values <= 1e-5 as unfilled.
        return np.where(values > 1e-5, np.maximum(values * self.rates[direction], self.min_cost), 0.0)

    def reward(self, simulator_state: SAOEState) -> float:
        gross_reward = super().reward(simulator_state)
        order = simulator_state.order
        # The simple simulator already calculated the same window TWAP used for gross PA.
        target_value = order.amount * self.env.simulator.twap_price
        if not np.isfinite(target_value) or target_value <= 0:
            raise ValueError("Fee reward requires a positive finite parent-order benchmark notional")
        history = simulator_state.history_exec
        first_fill = history.index.searchsorted(simulator_state.history_steps.index[-1])
        fees = self.fill_fees(history["trade_value"], order.direction)
        fee_bps = float(fees[first_fill:].sum() * 10000 / target_value)
        self.log("reward/step_fee_bps", fee_bps)
        if simulator_state.metrics is not None:
            self.log("order_fee_bps", float(fees.sum() * 10000 / target_value))
        return gross_reward - self.scale * fee_bps
