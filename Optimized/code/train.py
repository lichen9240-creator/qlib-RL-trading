"""Train a fresh OPDS policy with the frozen official configuration."""
import argparse
from copy import deepcopy
import ctypes
from datetime import datetime
import json
import os
from pathlib import Path
from time import perf_counter
import traceback

import torch
import yaml
from qlib.config import C
from qlib.log import set_log_with_config
from qlib.rl.contrib import train_onpolicy
from qlib.rl.contrib.naive_config_parser import get_backtest_config_fromfile
from qlib.rl.trainer.callbacks import Callback


PROJECT = Path(__file__).resolve().parents[1]
COMBINATION_SCREENS = {
    "bd": ("fee-adjusted", "stock-time-slot"),
    "bf": ("fee-adjusted", "intraday-attention"),
    "df": ("stock-time-slot", "intraday-attention"),
    "bdf": ("fee-adjusted", "stock-time-slot", "intraday-attention"),
}


def load_training_config(path):
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    state = config["state_interpreter"]
    if state["class"] == "TimeSlotStateInterpreter":
        kwargs = state["kwargs"]
        kwargs["slot_prior_path"] = str((path.parent / kwargs["slot_prior_path"]).resolve(strict=True))
    return config


def save_run_config(config, run_dir):
    saved = deepcopy(config)
    state = config["state_interpreter"]
    if state["class"] == "TimeSlotStateInterpreter":
        from time_slot_prior import TimeSlotPrior

        kwargs = state["kwargs"]
        source = config["data"]["source"]
        prior = (TimeSlotPrior.load(kwargs["slot_prior_path"]) if "slot_prior_path" in kwargs
                 else TimeSlotPrior(source["order_dir"], source["feature_root_dir"]))
        snapshot = run_dir / "time_slot_prior.npz"
        prior.save(snapshot)
        kwargs["slot_prior_path"] = str(snapshot.resolve())
        saved["state_interpreter"]["kwargs"]["slot_prior_path"] = snapshot.name
    (run_dir / "train_opds.yml").write_text(yaml.safe_dump(saved), encoding="utf-8")


class Progress(Callback):
    def __init__(self, run_dir, history_order_dir=None):
        self.run_dir = run_dir
        self.history_order_dir = history_order_dir
        self.started = perf_counter()
        self.status = {"pid": os.getpid(), "completed_iterations": 0}

    def write(self, **changes):
        self.status.update(changes)
        self.status["updated_at"] = datetime.now().astimezone().isoformat()
        self.status["elapsed_seconds"] = round(perf_counter() - self.started, 2)
        temporary = self.run_dir / "status.tmp"
        temporary.write_text(json.dumps(self.status, indent=2), encoding="utf-8")
        temporary.replace(self.run_dir / "status.json")

    def on_fit_start(self, trainer, vessel):
        device = next(vessel.policy.parameters()).device
        if device.type != "cuda":
            raise RuntimeError(f"Expected a CUDA policy, got {device}")
        # Save the exact initialization before the first collected episode.
        torch.save(vessel.policy.state_dict(), self.run_dir / "initial_model.pth")
        if self.history_order_dir is not None:
            provider = vessel.state_interpreter.processed_data_provider
            self.write(history_coverage=provider.coverage(self.history_order_dir))
        self.write(phase="training", device=str(device), gpu=torch.cuda.get_device_name(device))

    def on_iter_start(self, trainer, vessel):
        self.iteration_started = perf_counter()
        self.write(current_iteration=trainer.current_iter + 1)

    def on_iter_end(self, trainer, vessel):
        self.write(
            completed_iterations=trainer.current_iter,
            episode_counter_including_validation=trainer.current_episode,
            last_iteration_seconds=round(perf_counter() - self.iteration_started, 2),
            peak_tensor_mib=round(torch.cuda.max_memory_allocated() / 2**20, 2),
        )

    def on_fit_end(self, trainer, vessel):
        self.write(phase="trained", training_seconds=round(perf_counter() - self.started, 2))


def configure_screen(config, screen):
    if screen in COMBINATION_SCREENS:
        components = COMBINATION_SCREENS[screen]
        for component in components:
            configure_screen(config, component)
        if "stock-time-slot" in components and "intraday-attention" in components:
            config["network"].update({"class": "TimeSlotAttentionRecurrent", "module_path": "time_slot_policy"})
        return
    config["trainer"]["max_epoch"] = 32
    if screen == "relative-schedule":
        config["action_interpreter"] = {
            "class": "RelativeScheduleActionInterpreter",
            "module_path": "ablation_components",
            "kwargs": {"max_step": config["state_interpreter"]["kwargs"]["max_step"]},
        }
    elif screen == "fee-adjusted":
        exchange = get_backtest_config_fromfile(str(PROJECT / "configs/backtest_opds.yml"))["exchange"]
        fees = {name: exchange[name] for name in ("open_cost", "close_cost", "min_cost")}
        config["reward"] = {
            "class": "FeeAdjustedPAPenaltyReward",
            "module_path": "ablation_components",
            "kwargs": {**config["reward"]["kwargs"], **fees},
        }
    elif screen == "previous-session":
        state = config["state_interpreter"]
        state.update({"class": "PreviousSessionStateInterpreter", "module_path": "previous_session"})
        provider = state["kwargs"]["processed_data_provider"]
        provider_kwargs = provider["kwargs"]
        state["kwargs"]["processed_data_provider"] = {
            "class": "PreviousSessionDataProvider", "module_path": "previous_session",
            "kwargs": {"data_dir": provider_kwargs["data_dir"], "feature_columns_today": provider_kwargs["feature_columns_today"],
                       "calendar_path": "./data/bin/calendars/5min.txt", "data_ticks": state["kwargs"]["data_ticks"],
                       "history_lag": 1},
        }
        config["network"].update({"class": "PreviousSessionRecurrent", "module_path": "previous_session"})
    elif screen == "stock-time-slot":
        state = config["state_interpreter"]
        state.update({"class": "TimeSlotStateInterpreter", "module_path": "time_slot_policy"})
        config["network"].update({"class": "TimeSlotRecurrent", "module_path": "time_slot_policy"})
    elif screen == "unique-actions":
        action = config["action_interpreter"]
        state_steps = config["state_interpreter"]["kwargs"]["max_step"]
        if (action["class"] != "CategoricalActionInterpreter" or action["kwargs"].get("values") != 4
                or action["kwargs"].get("max_step") != state_steps):
            raise ValueError("unique-actions requires the five Vanilla fractions and a shared final step")
        config["policy"].update({"class": "UniqueActionPPO", "module_path": "unique_action_policy"})
    elif screen == "intraday-attention":
        config["network"].update({"class": "IntradayAttentionRecurrent", "module_path": "intraday_attention"})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT / "configs/train_opds.yml")
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--seed", type=int, help="Override runtime.seed in the saved run configuration.")
    parser.add_argument("--screen", choices=("baseline", "relative-schedule", "fee-adjusted", "previous-session",
                                              "stock-time-slot", "unique-actions", "intraday-attention", *COMBINATION_SCREENS),
                        help="Run a 32-round ablation without accessing the test orders.")
    args = parser.parse_args()
    os.chdir(PROJECT)
    config = load_training_config(args.config)
    if args.seed is not None:
        if not 0 <= args.seed < 2**32:
            parser.error("--seed must be between 0 and 4294967295")
        config["runtime"]["seed"] = args.seed
    if args.screen:
        configure_screen(config, args.screen)
    run_dir = args.run_dir or PROJECT / "runs" / datetime.now().strftime("train_%Y%m%d_%H%M%S")
    run_dir = run_dir.resolve()
    try:
        run_dir.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        parser.error(f"Run directory already exists: {run_dir}. Choose a new --run-dir to train from epoch 1. "
                     "The existing checkpoints and logs are preserved.")
    config["trainer"]["checkpoint_path"] = str(run_dir / "outputs")
    history_orders = (config["data"]["source"]["order_dir"]
                      if config["state_interpreter"]["class"] == "PreviousSessionStateInterpreter" else None)
    progress = Progress(run_dir, history_orders)
    set_log_with_config(C.logging_config)
    torch.set_num_threads(2)
    original_train = train_onpolicy.train

    def train_with_progress(**kwargs):
        kwargs["trainer_kwargs"]["callbacks"].append(progress)
        return original_train(**kwargs)

    train_onpolicy.train = train_with_progress
    kernel = ctypes.windll.kernel32 if os.name == "nt" else None
    if kernel is not None:
        kernel.SetThreadExecutionState(0x80000001)
    print(f"Run directory: {run_dir}", flush=True)
    try:
        save_run_config(config, run_dir)
        progress.write(phase="starting", max_iterations=config["trainer"]["max_epoch"])
        train_onpolicy.main(config, run_training=True, run_backtest=args.screen is None)
        progress.write(phase="complete")
    except BaseException:
        progress.write(phase="failed", error=traceback.format_exc())
        raise
    finally:
        if kernel is not None:
            kernel.SetThreadExecutionState(0x80000000)


if __name__ == "__main__":
    main()
