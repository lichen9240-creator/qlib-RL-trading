"""Export one row per completed epoch of the seed-42 ablation experiments."""
import csv
import json
from itertools import islice
from pathlib import Path
from tempfile import NamedTemporaryFile

import yaml


ROOT = Path(__file__).resolve().parents[1]
RUNS = {
    "Vanilla": None,
    "A": "relative_schedule_42_retry1",
    "B": "fee_adjusted_42_retry1",
    "C": "previous_session_42_retry1",
    "D": "stock_time_slot_42",
}


def read_rows(path, count):
    # Read a completed snapshot even if training appends another epoch meanwhile.
    if not count:
        return []
    with path.open(encoding="utf-8-sig", newline="") as source:
        rows = list(islice(csv.DictReader(source), count))
    if len(rows) != count:
        raise ValueError(f"Expected {count} records in {path}, found {len(rows)}")
    for i, row in enumerate(rows):
        if row.pop("") != str(i) or None in row or None in row.values():
            raise ValueError(f"Incomplete or out-of-sequence record {i} in {path}")
    return rows


def main():
    records = []
    runs = RUNS.copy()
    optional = {"E": "unique_actions_42", "F": "intraday_attention_42",
                **{key.upper(): f"combo_{key}_42" for key in ("bd", "bf", "df", "bdf")}}
    if (ROOT / "runs/combo_df_42_retry1/status.json").is_file():
        optional["DF"] = "combo_df_42_retry1"
    for scheme, name in optional.items():
        if (ROOT / "runs" / name / "status.json").is_file():
            runs[scheme] = name
    for scheme, name in runs.items():
        if name is None:
            logs = ROOT / "results"
            config_path = ROOT / "configs/train_opds.yml"
            status_path = ROOT / "provenance/training_status.json"
        else:
            run = ROOT / "runs" / name
            logs = run / "outputs"
            config_path = run / "train_opds.yml"
            status_path = run / "status.json"
        config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        seed = config["runtime"]["seed"]
        completed = json.loads(status_path.read_text(encoding="utf-8"))["completed_iterations"]
        interval = config["trainer"]["val_every_n_epoch"]
        train = read_rows(logs / "train_result.csv", completed)
        valid = read_rows(logs / "validation_result.csv", completed // interval if interval else 0)
        for epoch, row in enumerate(train, start=1):
            record = {"scheme": scheme, "seed": seed, "epoch": epoch}
            record.update({f"train/{key}": value for key, value in row.items()})
            if interval and epoch % interval == 0:
                record.update(valid[epoch // interval - 1])
            records.append(record)

    fields = list(dict.fromkeys(key for record in records for key in record))
    target = ROOT / "results/ablation_epoch_metrics.csv"
    tmp = NamedTemporaryFile(dir=target.parent, delete=False, suffix=".csv", mode="w",
                             encoding="utf-8-sig", newline="")
    temporary = Path(tmp.name)
    try:
        with tmp:
            writer = csv.DictWriter(tmp, fieldnames=fields)
            writer.writeheader()
            writer.writerows(records)
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)
    print(f"Saved {len(records)} epochs to {target}")


if __name__ == "__main__":
    main()
