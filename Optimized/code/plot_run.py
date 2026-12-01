"""Plot completed OPDS epochs from a run directory; --watch refreshes the same PNG."""
import argparse
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import sleep

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import yaml


def read_metrics(run, name, count):
    if count == 0:
        return pd.DataFrame()
    metrics = pd.read_csv(run / "outputs" / name, index_col=0, nrows=count)
    if metrics.index.tolist() != list(range(count)):
        raise ValueError(f"Expected {count} consecutive rows in {name}")
    return metrics


def draw(run, config, epoch):
    interval = config["trainer"]["val_every_n_epoch"]
    total = config["trainer"]["max_epoch"]
    train = read_metrics(run, "train_result.csv", epoch)
    valid = read_metrics(run, "validation_result.csv", epoch // interval if interval else 0)
    network = config["network"]["class"]
    components = [
        ("A", "相对拆单动作", config["action_interpreter"]["class"] == "RelativeScheduleActionInterpreter"),
        ("B", "扣费奖励", config["reward"]["class"] == "FeeAdjustedPAPenaltyReward"),
        ("C", "前一交易日行情", network == "PreviousSessionRecurrent"),
        ("D", "股票 × 时段", network in ("TimeSlotRecurrent", "TimeSlotAttentionRecurrent")),
        ("E", "等效委托动作去重", config["policy"]["class"] == "UniqueActionPPO"),
        ("F", "订单进度与日内注意力", network in ("IntradayAttentionRecurrent", "TimeSlotAttentionRecurrent")),
    ]
    active = [(key, label) for key, label, enabled in components if enabled]
    title = "OPDS 订单执行"
    if active:
        title = "方案 " + "+".join(key for key, _ in active) + " · " + "、".join(label for _, label in active)
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "Noto Sans CJK SC", "DejaVu Sans"]
    panels = [("pa", "价格优势 PA（bp）"), ("reward", "平均奖励"), ("steps_per_episode", "每笔订单平均决策步数")]
    if "order_fee_bps" in train:
        panels.append(("order_fee_bps", "每笔订单的模拟手续费（bp）"))
    fig, axes = plt.subplots(len(panels), 1, sharex=True, figsize=(9.2, 1.4 + 2 * len(panels)), layout="constrained")
    fig.suptitle(f"{title}    |    已完成 {epoch}/{total} 轮", fontsize=17)
    for ax, (key, label) in zip(axes, panels):
        ax.plot(train.index + 1, train[key], ".-", color="#235E89", label="训练（每轮）")
        if not valid.empty:
            ax.scatter((valid.index + 1) * interval, valid["val/" + key], marker="D", s=42,
                       color="#C75C22", zorder=3, label=f"验证（每 {interval} 轮）")
        if key in ("pa", "reward"):
            ax.axhline(0, color="#939CA2", linewidth=0.8)
        ax.set_title(label, loc="left", fontsize=11)
        ax.grid(axis="y", alpha=0.18)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(loc="best", frameon=False, ncol=2)
    axes[-1].set(xlabel="训练轮次（Epoch）", xlim=(0.5, total + 0.5))
    ticks = sorted({1, total, *range(interval or 4, total + 1, interval or 4)})
    axes[-1].set_xticks(ticks)
    target = run / "epoch_curves.png"
    with NamedTemporaryFile(dir=run, suffix=".png", delete=False) as tmp:
        temporary = Path(tmp.name)
    try:
        fig.savefig(temporary, dpi=150)
        temporary.replace(target)
    finally:
        plt.close(fig)
        temporary.unlink(missing_ok=True)
    print(f"Epoch {epoch}/{total}: {target}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--watch", action="store_true")
    args = parser.parse_args()
    config = yaml.safe_load((args.run / "train_opds.yml").read_text(encoding="utf-8"))
    plotted = 0
    while True:
        status = json.loads((args.run / "status.json").read_text(encoding="utf-8"))
        epoch = status["completed_iterations"]
        if epoch > plotted:
            try:
                draw(args.run, config, epoch)
            except (PermissionError, pd.errors.EmptyDataError):
                if not args.watch:
                    raise
                sleep(2)
                continue
            plotted = epoch
        if not args.watch or epoch >= config["trainer"]["max_epoch"] or status["phase"] in ("complete", "failed"):
            break
        sleep(15)


if __name__ == "__main__":
    main()
