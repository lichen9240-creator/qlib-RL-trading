"""Combine the seed-42 B/D/F screens using their paired validation orders."""
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
COMBINATIONS = {"BD": "combo_bd_42", "BF": "combo_bf_42", "DF": "combo_df_42_retry1", "BDF": "combo_bdf_42"}


def read_orders(path):
    frame = pd.read_csv(path, index_col=["instrument", "datetime"], parse_dates=["datetime"]).sort_index()
    if not frame.index.is_unique:
        raise ValueError(f"Duplicate orders in {path}")
    return frame


def main():
    full = ROOT / "runs/combo_bdf_42/validation_net_ranking"
    controls = read_orders(full / "winning_paired_controls.csv")
    by_date = controls.groupby(level="datetime").size()
    assert len(by_date) == 64 and by_date.eq(9).all()
    target = controls.target_notional
    assert target.gt(0).all()
    order_hash = hashlib.sha256((ROOT / "data/orders/valid_orders.pkl").read_bytes()).hexdigest()
    singles = pd.read_csv(RESULTS / "single_scheme_winners_seed42.csv").set_index("scheme")
    rng = np.random.default_rng(42)
    resample = rng.integers(len(by_date), size=(20000, len(by_date)))
    records, net, fees = [], {}, {}

    def contrast(a, b):
        delta = net[a] - net[b]
        daily = delta.groupby(level="datetime").mean().reindex(by_date.index).to_numpy()
        lo, hi = np.quantile(daily[resample].mean(axis=1), [.025, .975])
        return {"net_difference_bps":delta.mean(), "weighted_difference_bps":np.average(delta, weights=target),
                "ci_low":lo, "ci_high":hi}

    for name in ("Vanilla", "B", "D", "F"):
        row = singles.loc[name]
        assert row.orders == len(controls) and row.zero_fills == 0 and row.orders_sha256 == order_hash
        net[name] = controls[name + "_net_pa_bps"]
        np.testing.assert_allclose(net[name].mean(), row.net_pa_bps)
        records.append(dict(model=name, seed=42, epoch=int(row.epoch), gross_bps=row.gross_pa_bps, fee_bps=row.fee_bps,
                            net_bps=row.net_pa_bps, ffr=row.mean_ffr, zero_fills=0, checkpoint_sha256=row.checkpoint_sha256))

    for name, folder in COMBINATIONS.items():
        run = ROOT / "runs" / folder
        out = run / "validation_net_ranking"
        selected = json.loads((out / "selection.json").read_text())
        assert selected["orders_sha256"] == order_hash and selected["orders"] == len(controls)
        comparison = pd.read_csv(out / "comparison.csv")
        comparison["epoch"] = [int(Path(p).stem) for p in comparison.checkpoint]
        assert sorted(comparison.epoch) == list(range(4, 33, 4))
        eligible = comparison[(comparison.zero_fill_orders == 0) & comparison.mean_net_gain_vs_twap_bps.notna()]
        row = eligible.sort_values(["mean_net_gain_vs_twap_bps", "epoch"], ascending=[False, True]).iloc[0]
        weight = run / f"outputs/checkpoints/{row.epoch:03}.pth"
        assert row.sha256 == selected["best"]["sha256"] == hashlib.sha256(weight.read_bytes()).hexdigest()
        frame = read_orders(out / f"policy_{row.epoch:03}/paired_orders.csv")
        assert frame.index.equals(controls.index) and frame.policy_ffr.gt(0).all()
        np.testing.assert_allclose(frame.twap_net_pa_bps, controls.TWAP_net_pa_bps)
        net[name] = frame.policy_net_pa_bps
        fees[name] = frame.policy_fee_bps
        np.testing.assert_allclose((net[name]-controls.TWAP_net_pa_bps).mean(), row.mean_net_gain_vs_twap_bps)
        records.append(dict(model=name, seed=42, epoch=int(row.epoch), gross_bps=frame.policy_pa_bps.mean(),
                            fee_bps=fees[name].mean(), net_bps=net[name].mean(), ffr=frame.policy_ffr.mean(),
                            zero_fills=0, checkpoint_sha256=row.sha256))

    for record in records:
        name = record["model"]
        record.update(orders=len(controls), orders_sha256=order_hash, weighted_net_bps=np.average(net[name], weights=target),
                      **{"vs_vanilla_" + k:v for k,v in contrast(name, "Vanilla").items()})
    winners = pd.DataFrame(records).sort_values("net_bps", ascending=False)
    winners.to_csv(RESULTS / "factorial_seed42_models.csv", index=False, encoding="utf-8-sig")
    effects = []
    for feature, reduced in (("B","DF"), ("D","BF"), ("F","BD")):
        result = contrast("BDF", reduced)
        savings = (fees[reduced] - fees["BDF"]).mean()
        effects.append(dict(added=feature, full="BDF", reduced=reduced, **result,
                            gross_change_bps=result["net_difference_bps"]-savings, fee_savings_bps=savings))
    effects = pd.DataFrame(effects)
    effects.to_csv(RESULTS / "factorial_seed42_effects.csv", index=False, encoding="utf-8-sig")

    labels = {"Vanilla":"Vanilla", "B":"B", "D":"D", "F":"F", "BD":"B+D", "BF":"B+F", "DF":"D+F", "BDF":"B+D+F"}
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4.5), layout="constrained", gridspec_kw={"width_ratios":[1.2, 1]})
    y = np.arange(len(winners))
    left.barh(y, winners.vs_vanilla_net_difference_bps, color=["#176970" if v > 0 else "#ad795d" for v in winners.vs_vanilla_net_difference_bps])
    left.set(yticks=y, yticklabels=winners.model.map(labels), xlabel="Net PA difference vs Vanilla (bp)", title="Best validation checkpoint for each model")
    left.invert_yaxis()
    for i, row in effects.iterrows():
        right.plot([row.ci_low, row.ci_high], [i, i], color="#41555f", lw=1.5)
        right.scatter(row.net_difference_bps, i, color="#176970")
    right.set(yticks=range(3), yticklabels=["Add B to D+F", "Add D to B+F", "Add F to B+D"],
              xlabel="Net PA difference (bp), 95% interval", title="Conditional contribution of each feature", ylim=(2.5,-.5))
    for ax in (left, right):
        ax.axvline(0, color="#737373", ls="--", lw=1)
        ax.spines[["top","right"]].set_visible(False)
    fig.savefig(RESULTS / "factorial_seed42.png", dpi=150)
    plt.close(fig)
    print(winners[["model","epoch","net_bps","vs_vanilla_net_difference_bps","vs_vanilla_weighted_difference_bps",
                   "vs_vanilla_ci_low","vs_vanilla_ci_high","weighted_net_bps"]].to_string(index=False))
    print(effects.to_string(index=False))


if __name__ == "__main__":
    main()
