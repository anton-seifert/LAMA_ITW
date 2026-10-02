"""Locations of trained policies and their matching normalization data."""

from shared.paths import project_path


def output_path(config, category, timestamp=None):
    """Robot-local outputs when configured, independent of the working directory."""
    timestamp = config["timestamp"] if timestamp is None else timestamp
    return project_path(config.get("output_root", ".")) / category / config["algo"] / timestamp


def model_paths(config, timestamp=None, trained_model_path=None):
    if trained_model_path is None:
        timestamp = config["timestamp"] if timestamp is None else timestamp
        if config.get("output_root"):
            trained_model_path = output_path(config, "models", timestamp) / "best_model.zip"
        else:
            trained_model_path = (
                f"models/{config['algo']}_training/best_models/"
                f"best_model_{timestamp}/best_model.zip"
            )
    model_path = project_path(trained_model_path)
    return model_path, model_path.with_name("vec_normalize.pkl")
