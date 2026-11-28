"""Prepare the frozen 2022 Q1 orders and evaluate the validation-selected policies."""
import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import yaml
from qlib.contrib.data.highfreq_provider import HighFreqProvider
from qlib.data.dataset import DatasetH
from qlib.data.dataset.handler import DataHandlerLP
from qlib.utils import init_instance_by_config

from evaluate import ROOT, file_hash
from train import load_training_config
from validate import run_backtest


DATA = ROOT / "data/holdout_2022q1"
OUT = ROOT / "results/holdout_2022q1"
START = "2022-01-01"
END = "2022-03-31 14:55:00"
ORDER_FILE = DATA / "orders.pkl"
LOCK = OUT / "protocol.json"
EPOCHS = {"vanilla_42": 12, "bf_42": 20, "vanilla_43": 12, "bf_43": 32,
          "vanilla_44": 24, "bf_44": 12}


def freeze():
    valid_hash = file_hash(ROOT / "data/orders/valid_orders.pkl")
    models = {}
    for name, epoch in EPOCHS.items():
        model, seed = name.split("_")
        if name == "vanilla_42":
            selection = ROOT / "runs/vanilla_32_net_seed42/selection.json"
            config = ROOT / "configs/train_opds.yml"
            weight = ROOT / f"models/checkpoints/{epoch:03}.pth"
        else:
            screen = "baseline" if model == "vanilla" else model
            folder = "combo_bf_42" if name == "bf_42" else f"confirm_{screen}_{seed}"
            run = ROOT / "runs" / folder
            selection = run / "validation_net_ranking/selection.json"
            config = run / "train_opds.yml"
            weight = run / f"outputs/checkpoints/{epoch:03}.pth"
        chosen = json.loads(selection.read_text())
        best = chosen["best"]
        assert chosen["orders_sha256"] == valid_hash and Path(best["checkpoint"]).name == weight.name
        assert file_hash(weight) == best["sha256"] and file_hash(config) == chosen["train_config_sha256"]
        assert load_training_config(config)["runtime"]["seed"] == int(seed)
        models[name] = dict(epoch=epoch, checkpoint=weight.relative_to(ROOT).as_posix(),
                            sha256=best["sha256"], config=config.relative_to(ROOT).as_posix(),
                            config_sha256=file_hash(config), validation_net_bps=best["mean_pa_bps_on_fills"] -
                            best["mean_fee_bps_on_fills"])
    stocks = sorted(p.name.split(".")[0] for p in (ROOT / "data/orders/valid").glob("*.target"))
    stats = {p.name: file_hash(p) for p in sorted((ROOT / "data/stat").glob("*.npy"))}
    assert len(stats) == 8 and len(stocks) == 9
    protocol = dict(start=START, end=END, stocks=stocks, orders_seed=1234, models=models,
                    normalization_sha256=stats, validation_orders_sha256=valid_hash,
                    primary="Equal order mean net PA (bp), per-seed BF minus Vanilla, then equal seed mean.",
                    market_templates_sha256={p: file_hash(ROOT / "configs" / p) for p in
                                             ("backtest_opds.yml", "backtest_twap.yml", "pickle_data.yml")})
    if LOCK.exists():
        assert json.loads(LOCK.read_text()) == protocol, "Protocol differs from the frozen evaluation."
    else:
        OUT.mkdir(parents=True, exist_ok=True)
        LOCK.write_text(json.dumps(protocol, indent=2, allow_nan=False), encoding="utf-8")
    return protocol


def order_amounts(quotes, ratio):
    days = quotes.index.normalize()
    assert quotes.groupby(days).size().eq(48).all() and quotes["$volume0"].min() >= 1e-5
    # The original generator uses ticks 0..46 and one lognormal multiplier per stock.
    volumes = quotes["$volume0"].loc[quotes.groupby(days).cumcount() < 47]
    return volumes.groupby(volumes.index.normalize()).mean() * ratio


def prepare(protocol):
    if (DATA / "manifest.json").exists():
        verify_data()
        print("Verified existing Q1 dataset", flush=True)
        return
    conf = yaml.load((ROOT / "configs/pickle_data.yml").read_text(), Loader=yaml.FullLoader)
    HighFreqProvider(**conf)
    stocks = sorted(conf["instruments"])
    rng = np.random.RandomState(protocol["orders_seed"])
    rng.shuffle(stocks)
    calendar = pd.DatetimeIndex(pd.read_csv(ROOT / "data/bin/calendars/5min.txt", header=None)[0])
    ticks = calendar[(calendar >= START) & (calendar <= END)]
    assert len(ticks) == 58 * 48
    orders = []
    for stock in stocks:
        if stock not in protocol["stocks"]:
            continue
        ratio = rng.lognormal(-3.28, 1.14)
        for kind in ("feature", "backtest"):
            args = deepcopy(conf[kind + "_conf"]["kwargs"]["handler"])
            settings = args["kwargs"]
            # Include history for rolling inputs and a December overlap to check the original pipeline.
            settings.update(instruments=[stock], start_time="2021-06-01", end_time=END)
            settings["inst_processors"][0]["kwargs"].update(start_time=settings["start_time"], end_time=END)
            if kind == "feature":
                settings["infer_processors"][0]["kwargs"]["feature_save_dir"] = "data/stat/"
            handler = init_instance_by_config(args)
            frame = handler.fetch(level=None).xs(stock, level="instrument").sort_index()
            original = pd.read_pickle(ROOT / f"data/pickle/{kind}/{stock}.pkl")
            archived = original.handler.fetch(level=None).xs(stock, level="instrument").sort_index()
            overlap = archived.loc["2021-12-20":"2021-12-30"]
            assert len(overlap) >= 48 * 5
            pd.testing.assert_frame_equal(frame.loc[overlap.index], overlap, check_exact=True)
            q1 = frame.loc[START:END].copy()
            assert q1.index.is_unique and q1.index.equals(ticks) and np.isfinite(q1).all().all()
            if kind == "backtest":
                historic = pd.read_pickle(ROOT / f"data/orders/test/{stock}.pkl.target").xs(stock, level="instrument")
                check = order_amounts(overlap, ratio)
                np.testing.assert_allclose(check, historic.loc[check.index, "amount"], rtol=1e-6, atol=0)
                amount = order_amounts(q1, ratio)
                orders.append(amount.rename("amount").rename_axis("date").reset_index().assign(instrument=stock, order_type=0))
            data = pd.concat({stock: q1}, names=["instrument", "datetime"])
            dataset = DatasetH(handler=DataHandlerLP.from_df(data), segments={"test": (START, END)})
            directory = DATA / kind
            directory.mkdir(parents=True, exist_ok=True)
            dataset.config(dump_all=True, recursive=True)
            dataset.to_pickle(directory / f"{stock}.pkl")
        print("Prepared", stock, len(q1), "bars", flush=True)
    orders = pd.concat(orders).set_index(["date", "instrument"]).sort_index()
    assert orders.index.is_unique and len(orders) == 58 * 9 and orders.amount.gt(0).all()
    orders.to_pickle(ORDER_FILE)
    orders.to_csv(DATA / "orders.csv")
    (DATA / "manifest.json").write_text(json.dumps({
        "orders": len(orders), "days": 58, "orders_sha256": file_hash(ORDER_FILE),
        "feature_files_sha256": {f"{kind}/{stock}.pkl": file_hash(DATA / kind / f"{stock}.pkl")
                                 for kind in ("feature", "backtest") for stock in protocol["stocks"]},
    }, indent=2), encoding="utf-8")


def verify_data():
    manifest = json.loads((DATA / "manifest.json").read_text())
    assert file_hash(ORDER_FILE) == manifest["orders_sha256"]
    for path, digest in manifest["feature_files_sha256"].items():
        assert file_hash(DATA / path) == digest


def evaluate(protocol, name):
    if name != "twap" and name not in EPOCHS:
        raise ValueError(name)
    verify_data()
    orders = pd.read_pickle(ORDER_FILE).rename_axis(index={"date": "datetime"}).reorder_levels(["instrument", "datetime"]).sort_index()
    spec = protocol["models"]["vanilla_42" if name == "twap" else name]
    config = load_training_config(ROOT / spec["config"])
    config["state_interpreter"]["kwargs"]["processed_data_provider"]["kwargs"]["data_dir"] = DATA.as_posix()
    weight = None if name == "twap" else ROOT / spec["checkpoint"]
    # Publish only after a complete pass. An interrupted scratch run can be retried.
    with TemporaryDirectory(dir=OUT, prefix=name + "_") as tmp:
        destination = Path(tmp) / name
        columns, signature = run_backtest(ORDER_FILE, orders.index, config, weight, destination)
        raw = pd.read_csv(destination / "backtest_result.csv", index_col=[0, 1], parse_dates=[1]).sort_index()
        np.testing.assert_allclose(raw.amount.abs(), orders.amount, rtol=1e-6)
        assert raw.trade_dir.eq(0).all()
        columns.to_csv(destination / "order_metrics.csv")
        (destination / "market.json").write_text(json.dumps(signature, indent=2), encoding="utf-8")
        path = destination / "config.yml"
        archived = yaml.safe_load(path.read_text(encoding="utf-8"))
        archived["output_dir"] = (OUT / name).as_posix()
        path.write_text(yaml.safe_dump(archived), encoding="utf-8")
        destination.rename(OUT / name)


def plot_differences(paired):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.2, 3.4), layout="constrained")
    y = np.arange(len(paired))
    test = paired.holdout_delta_bps
    ax.axvline(0, color="#6d7378", linewidth=1, linestyle="--")
    ax.hlines(y + .10, paired.ci_day_low, paired.ci_day_high, color="#22736e", linewidth=1.8)
    ax.scatter(test, y + .10, marker="o", color="#16625d", label="2022 Q1 holdout", zorder=3)
    ax.scatter(paired.validation_delta_bps, y - .10, marker="D", facecolors="white",
               edgecolors="#985322", label="2021 Q3 validation", zorder=3)
    ax.set(yticks=y, yticklabels=["Seed 42", "Seed 43", "Seed 44", "Three-seed mean"],
           xlabel="B+F minus Vanilla, equal-order net price advantage (bp)")
    ax.invert_yaxis()
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.legend(loc="lower center", bbox_to_anchor=(.5, 1.0), ncol=2, frameon=False)
    fig.savefig(OUT / "validation_holdout.png", dpi=170)
    plt.close(fig)


def summarize(protocol):
    verify_data()
    orders = pd.read_pickle(ORDER_FILE).rename_axis(index={"date": "datetime"}).reorder_levels(["instrument", "datetime"]).sort_index()
    metrics = {}
    summary = []
    market = json.loads((OUT / "twap/market.json").read_text())
    for name in ["twap", *EPOCHS]:
        assert json.loads((OUT / name / "market.json").read_text()) == market
        frame = pd.read_csv(OUT / name / "order_metrics.csv", index_col=[0, 1], parse_dates=[1]).sort_index()
        assert frame.index.equals(orders.index)
        metrics[name] = frame
        spec = protocol["models"].get(name, {})
        fills = frame.ffr.gt(0)
        net = frame.net_pa_bps
        target = orders.amount * metrics["twap"].base_price
        np.testing.assert_allclose(frame.base_price[fills], metrics["twap"].base_price[fills])
        summary.append(dict(policy=name, epoch=spec.get("epoch"), orders=len(frame), zero_fills=int((~fills).sum()),
                            mean_ffr=frame.ffr.mean(), mean_gross_bps_on_fills=frame.pa_bps.mean(),
                            mean_fee_bps_on_fills=frame.fee_bps.mean(), mean_net_bps=net.mean(skipna=False),
                            vs_twap_bps=(net-metrics["twap"].net_pa_bps).mean(skipna=False),
                            weighted_net_bps=np.average(net, weights=target)))
    pd.DataFrame(summary).to_csv(OUT / "summary.csv", index=False)
    daily = {}
    pairs = []
    advances = {}
    for seed in (42, 43, 44):
        v, b = f"vanilla_{seed}", f"bf_{seed}"
        delta = metrics[b].net_pa_bps - metrics[v].net_pa_bps
        advances[seed] = delta
        daily[seed] = delta.groupby(level="datetime").agg(lambda x: x.mean(skipna=False))
        val = protocol["models"][b]["validation_net_bps"] - protocol["models"][v]["validation_net_bps"]
        pairs.append(dict(seed=seed, validation_delta_bps=val, gross_delta_bps=(metrics[b].pa_bps-metrics[v].pa_bps).mean(skipna=False),
                          fee_savings_bps=(metrics[v].fee_bps-metrics[b].fee_bps).mean(skipna=False),
                          holdout_delta_bps=delta.mean(skipna=False), weighted_delta_bps=np.average(delta, weights=target)))
    # Resample entire trading days, keeping all stocks and all seeds paired on each draw.
    day_means = pd.DataFrame(daily)
    day_means["seed_mean"] = day_means.mean(axis=1, skipna=False)
    rng = np.random.default_rng(42)
    draws = rng.integers(len(day_means), size=(20000, len(day_means)))
    paired = pd.DataFrame(pairs).set_index("seed")
    paired.loc["seed_mean"] = paired.mean(skipna=False)
    for key in day_means:
        estimates = day_means[key].to_numpy()[draws].mean(axis=1)
        paired.loc[key, ["ci_day_low", "ci_day_high"]] = np.quantile(estimates, [.025, .975])
    paired.to_csv(OUT / "paired_seeds.csv")
    day_means.to_csv(OUT / "paired_days.csv")
    plot_differences(paired)
    details = pd.concat([orders.amount, target.rename("target_notional"), *[
        frame.net_pa_bps.rename(name) for name, frame in metrics.items()
    ], *[delta.rename(f"bf_minus_vanilla_{seed}") for seed, delta in advances.items()]], axis=1)
    details.to_csv(OUT / "paired_orders.csv")
    print(pd.DataFrame(summary).to_string(index=False), flush=True)
    print(paired.to_string(), flush=True)


if __name__ == "__main__":
    os.chdir(ROOT)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "evaluate", "summarize", "twap", *EPOCHS])
    stage = parser.parse_args().stage
    protocol = freeze()
    if stage == "prepare":
        prepare(protocol)
    elif stage == "evaluate":
        for name in ["twap", *EPOCHS]:
            if not (OUT / name).exists():
                print("Evaluating", name, flush=True)
                evaluate(protocol, name)
        summarize(protocol)
    elif stage == "summarize":
        summarize(protocol)
    else:
        evaluate(protocol, stage)
