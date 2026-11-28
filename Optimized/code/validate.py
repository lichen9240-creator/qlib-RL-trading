"""Select an OPDS checkpoint by paired, fee-adjusted PA against validation TWAP."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from qlib.rl.contrib.backtest import backtest
from qlib.rl.contrib.naive_config_parser import get_backtest_config_fromfile
from qlib.rl.contrib.train_onpolicy import seed_everything
from qlib.rl.contrib.utils import read_order_file
from qlib.rl.order_execution.strategy import SAOEIntStrategy
from tianshou.data import Batch
import torch

from evaluate import ROOT, file_hash, metric_columns
from train import load_training_config


class OpeningProbabilityStrategy(SAOEIntStrategy):
    """Add the actor's opening probabilities to the existing decision trace."""

    def _generate_trade_details(self, act, exec_vols):
        details = super()._generate_trade_details(act, exec_vols)
        if self.trade_calendar.get_trade_step() == 0 and not details.empty:
            orders = self.outer_trade_decision.get_decision()
            observations = [self._state_interpreter.interpret(self.get_saoe_state_by_order(o)) for o in orders]
            with torch.no_grad():
                probabilities, _ = self._policy.actor(Batch(observations))
            for i, values in enumerate(probabilities.cpu().numpy().T):
                details[f"opening_prob_{i}"] = values
        return details


def order_size_groups(training, orders, market):
    """Fix notional terciles on the training orders, using prices in the execution window."""
    source = training["data"]["source"]
    train_dir = Path(source["order_dir"]) / "train"
    train = pd.concat([pd.read_pickle(p) for p in sorted(train_dir.glob("*.target"))])
    train = train.rename_axis(index={"date": "datetime"}).reorder_levels(["instrument", "datetime"])
    days = train.index.union(orders.index)
    prices = {}
    for stock in days.unique("instrument"):
        path = Path(source["feature_root_dir"]) / "backtest" / f"{stock}.pkl"
        quotes = pd.read_pickle(path).handler.fetch(level=None)["$close0"].xs(stock, level="instrument")
        quotes = quotes.between_time(market["start_time"], market["end_time"])
        prices[stock] = quotes.groupby(quotes.index.normalize()).mean()
    benchmark = pd.concat(prices, names=["instrument", "datetime"])
    parent_value = benchmark.reindex(days)
    if not np.isfinite(parent_value).all() or not parent_value.gt(0).all():
        raise ValueError("Missing or invalid benchmark price for order sizing")
    train_notional = train.amount.abs() * parent_value.reindex(train.index)
    low, high = train_notional.quantile([1 / 3, 2 / 3]).tolist()
    order_notional = orders.amount.abs() * parent_value.reindex(orders.index)
    groups = pd.cut(order_notional, [-np.inf, low, high, np.inf], labels=["small", "medium", "large"])
    return groups, [low, high]


def run_backtest(orders, expected, training, weights, output, record_steps=False):
    template = "backtest_opds.yml" if weights else "backtest_twap.yml"
    config = yaml.safe_load((ROOT / "configs" / template).read_text(encoding="utf-8"))
    config.update(order_file=orders.as_posix(), output_dir=output.as_posix(), concurrency=1)
    config["generate_report"] = record_steps
    if weights:
        if record_steps and training["network"]["class"] == "PreviousSessionRecurrent":
            config["strategies"]["1day"].update({"class": "OpeningProbabilityStrategy", "module_path": "validate"})
        strategy = config["strategies"]["1day"]["kwargs"]
        for key in ("action_interpreter", "state_interpreter"):
            strategy[key] = training[key]
        # SAOEIntStrategy injects obs_space into this mapping during the backtest.
        strategy["network"] = {"kwargs": {}, **training["network"]}
        strategy["policy"] = {
            **training["policy"],
            "kwargs": {**training["policy"]["kwargs"], "weight_file": weights.as_posix()},
        }
    output.mkdir()
    config_path = output / "config.yml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    parsed = get_backtest_config_fromfile(str(config_path))
    signature = {k: parsed[k] for k in ("order_file", "start_time", "end_time", "data_granularity", "qlib")}
    signature["exchange"] = parsed["exchange"].copy()
    seed_everything(training["runtime"]["seed"])
    backtest(parsed)
    if record_steps:
        reports = pd.read_pickle(output / "report.pkl")
        steps = pd.concat([report["30min"][1] for report in reports.values()]).sort_index()
        steps[["rl_action", "rl_exec_vol", "deal_amount"]].to_csv(output / "execution_steps.csv")
        if training["network"]["class"] == "PreviousSessionRecurrent":
            opening = steps.filter(regex="^opening_prob_").dropna(how="all")
            dates = opening.index.get_level_values("datetime").normalize().astype(expected.get_level_values("datetime").dtype)
            keys = pd.MultiIndex.from_arrays([opening.index.get_level_values("instrument"), dates])
            if (not keys.equals(expected) or opening.shape[1] != 5 or not np.isfinite(opening).all().all()
                    or not np.allclose(opening.sum(axis=1), 1)):
                raise ValueError("Missing or invalid opening action probabilities")
            opening.to_csv(output / "opening_probabilities.csv")
    frame = pd.read_csv(output / "backtest_result.csv", index_col=[0, 1], parse_dates=[1]).sort_index()
    if not frame.index.equals(expected):
        raise ValueError(f"Returned orders differ from the requested orders in {output}")
    if not frame.ffr.ge(0).all() or not frame.trade_cost.ge(0).all():
        raise ValueError(f"Invalid fulfillment or fees in {output}")
    if not np.allclose(frame.ffr, (frame.deal_amount / frame.amount).abs()) or not np.isfinite(frame.ffr).all():
        raise ValueError(f"Inconsistent fills in {output}")
    # Match the exchange's np.isclose comparison when selling the remaining position.
    excessive = frame.ffr.gt(1) & ~np.isclose(frame.deal_amount.abs(), frame.amount.abs())
    if excessive.any():
        raise ValueError(f"Material overfill in {output}: {frame.index[excessive].tolist()}")
    filled = frame.loc[frame.ffr.gt(0)]
    columns = metric_columns(filled).reindex(frame.index)
    columns["ffr"] = frame.ffr
    return columns, signature


def main():
    os.chdir(ROOT)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--orders", type=Path, default=Path("data/orders/valid_orders.pkl"))
    parser.add_argument("--run-dir", type=Path, help="Read training config and checkpoints from this run.")
    parser.add_argument("--weights", nargs="+", type=Path, help="Override the round 4, 8, ..., 32 checkpoints.")
    parser.add_argument("--output", type=Path, help="Fresh output directory, relative to Optimized.")
    parser.add_argument("--record-steps", action="store_true", help="Export policy actions, requests and fills.")
    parser.add_argument("--by-size", action="store_true", help="Report results in training-set notional terciles.")
    parser.add_argument("--history-lag", type=int, help="C only: evaluate with this many trading sessions of lag.")
    args = parser.parse_args()
    config_path = args.run_dir / "train_opds.yml" if args.run_dir else Path("configs/train_opds.yml")
    training = load_training_config(config_path)
    if args.history_lag is not None:
        if args.history_lag < 1 or training["state_interpreter"]["class"] != "PreviousSessionStateInterpreter":
            parser.error("--history-lag requires a positive lag and a scheme C run.")
        training["state_interpreter"]["kwargs"]["processed_data_provider"]["kwargs"]["history_lag"] = args.history_lag
    checkpoint_dir = args.run_dir / "outputs/checkpoints" if args.run_dir else Path("models/checkpoints")
    weights = args.weights or [checkpoint_dir / f"{epoch:03}.pth" for epoch in range(4, 33, 4)]
    weights = [w.resolve(strict=True) for w in weights]
    if len(set(w.stem for w in weights)) != len(weights):
        parser.error("Checkpoint names must be distinct within one comparison.")
    weights.sort(key=lambda w: (int(w.stem) if w.stem.isdecimal() else float("inf"), w.name))
    order_file = args.orders.resolve(strict=True)
    orders = read_order_file(order_file)
    orders["datetime"] = pd.to_datetime(orders["datetime"])
    orders = orders.set_index(["instrument", "datetime"]).sort_index()
    if orders.empty or not orders.index.is_unique:
        parser.error("Expected one order per instrument and date.")
    output = (args.output or Path("runs") / datetime.now().strftime("validation_%Y%m%d_%H%M%S_%f")).resolve()
    output.mkdir(parents=True, exist_ok=False)
    twap, reference = run_backtest(order_file, orders.index, training, None, output / "twap")
    groups, cutoffs = (None, None)
    if args.by_size or training["reward"]["class"] == "FeeAdjustedPAPenaltyReward":
        groups, cutoffs = order_size_groups(training, orders, reference)
    records = []
    for checkpoint in weights:
        directory = output / ("policy_" + checkpoint.stem)
        model, signature = run_backtest(order_file, orders.index, training, checkpoint, directory, args.record_steps)
        if signature != reference:
            raise ValueError("Policy and TWAP backtests used different market settings.")
        paired = model.add_prefix("policy_").join(twap.add_prefix("twap_"))
        delta = paired["policy_net_pa_bps"] - paired["twap_net_pa_bps"]
        paired["net_gain_vs_twap_bps"] = delta
        if groups is not None:
            paired["size_group"] = groups
            buckets = paired.groupby("size_group", observed=True)
            report = buckets[["policy_pa_bps", "policy_fee_bps", "policy_ffr", "twap_pa_bps",
                              "twap_fee_bps", "twap_ffr", "net_gain_vs_twap_bps"]].mean()
            report["orders"] = buckets.size()
            report["paired_fills"] = buckets["net_gain_vs_twap_bps"].count()
            report.loc[report.orders != report.paired_fills, "net_gain_vs_twap_bps"] = np.nan
            report.to_csv(directory / "by_size.csv")
        paired.to_csv(directory / "paired_orders.csv")
        eligible = bool(delta.notna().all())
        record = {
            "checkpoint": checkpoint.as_posix(), "sha256": file_hash(checkpoint),
            "orders": len(paired), "mean_ffr": model.ffr.mean(), "zero_fill_orders": int(model.ffr.eq(0).sum()),
            "twap_mean_ffr": twap.ffr.mean(), "twap_zero_fill_orders": int(twap.ffr.eq(0).sum()),
            "overfilled_orders": int(model.ffr.gt(1 + 1e-8).sum()),
            "twap_overfilled_orders": int(twap.ffr.gt(1 + 1e-8).sum()),
            "mean_pa_bps_on_fills": model.pa_bps.mean(), "mean_fee_bps_on_fills": model.fee_bps.mean(),
            "mean_net_gain_vs_twap_bps": delta.mean() if eligible else None,
            "weighted_net_gain_vs_twap_bps": None,
        }
        if eligible:
            # Use a common target notional so both policies give each order the same weight.
            record["weighted_net_gain_vs_twap_bps"] = np.average(delta, weights=orders.amount.abs() * twap.base_price)
        records.append(record)
        pd.DataFrame(records).to_csv(output / "comparison.csv", index=False)
        print(checkpoint.name, record["mean_net_gain_vs_twap_bps"], flush=True)
    candidates = [r for r in records if r["mean_net_gain_vs_twap_bps"] is not None]
    best = max(candidates, key=lambda r: r["mean_net_gain_vs_twap_bps"]) if candidates else None
    summary = {"orders_sha256": file_hash(order_file), "train_config_sha256": file_hash(config_path),
               "orders": len(orders), "best": best}
    if training["state_interpreter"]["class"] == "TimeSlotStateInterpreter":
        snapshot = Path(training["state_interpreter"]["kwargs"]["slot_prior_path"])
        summary["slot_prior_sha256"] = file_hash(snapshot)
    if training["state_interpreter"]["class"] == "PreviousSessionStateInterpreter":
        summary["history_lag"] = training["state_interpreter"]["kwargs"]["processed_data_provider"]["kwargs"]["history_lag"]
    if cutoffs is not None:
        summary["training_notional_tercile_cutoffs"] = cutoffs
    (output / "selection.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    print(f"Saved validation comparison to {output}", flush=True)


if __name__ == "__main__":
    main()
