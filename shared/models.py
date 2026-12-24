"""Locate checkpoint pairs and keep each Conti run's outputs together."""

from datetime import datetime, timezone
from itertools import count
from pathlib import Path

from shared.paths import project_path


CONTI_ROOT = "logs/conti"
_CONTI_OUTPUTS = {
    "models": "checkpoint",
    "evaluations": "results",
    "tensorboard": "tracking/tensorboard",
    "wandb": "tracking/wandb",
    "monitor_logs": "tracking/monitor_logs",
    "validation": "tracking/validation",
}


def output_path(config, category, timestamp=None):
    """Resolve an output without creating directories or consulting old runs."""
    timestamp = config["timestamp"] if timestamp is None else timestamp
    if config.get("robot") == "conti":
        if not timestamp or timestamp in (".", "..") or Path(timestamp).name != timestamp:
            raise ValueError("A Conti timestamp must be a single run directory name.")
        return project_path(config.get("output_root", CONTI_ROOT)) / timestamp / _CONTI_OUTPUTS[category]
    return project_path(config.get("output_root", ".")) / category / config["algo"] / timestamp


def model_paths(config, timestamp=None, trained_model_path=None):
    """Resolve the policy and its adjacent statistics, never mixing runs."""
    if trained_model_path is not None:
        model_path = project_path(trained_model_path)
    elif config.get("robot") == "conti" or config.get("output_root"):
        checkpoint = output_path(config, "models", timestamp)
        # Training omits the timestamp argument and must never reuse a legacy run.
        if config.get("robot") == "conti" and timestamp is not None and not checkpoint.exists():
            for root in (config.get("output_root", CONTI_ROOT), "robots/conti"):
                old = project_path(root) / "models" / config["algo"] / timestamp
                if (old / "best_model.zip").is_file():
                    checkpoint = old
                    break
        model_path = checkpoint / "best_model.zip"
    else:
        timestamp = config["timestamp"] if timestamp is None else timestamp
        model_path = project_path(
            f"models/{config['algo']}_training/best_models/best_model_{timestamp}/best_model.zip"
        )
    return model_path, model_path.with_name("vec_normalize.pkl")


def result_directory(model_path, kind):
    """Reserve a unique report directory without modifying archived checkpoints."""
    if kind not in ("test", "replay"):
        raise ValueError("Report kind must be 'test' or 'replay'.")
    checkpoint = project_path(model_path).parent
    if checkpoint.name == "checkpoint":
        run = checkpoint.parent
    else:
        run = project_path(CONTI_ROOT) / checkpoint.resolve().name
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%f")
    for index in count():
        suffix = f"-{index}" if index else ""
        report = run / "results" / f"{kind}-{stamp}{suffix}"
        try:
            report.mkdir(parents=True, exist_ok=False)
            return report
        except FileExistsError:
            # Concurrent evaluations can share the same clock tick.
            continue
