"""Locations of trained policies and their matching normalization data."""

from shared.paths import project_path


def model_paths(config, timestamp=None, trained_model_path=None):
    if trained_model_path is None:
        timestamp = config["timestamp"] if timestamp is None else timestamp
        trained_model_path = (
            f"models/{config['algo']}_training/best_models/"
            f"best_model_{timestamp}/best_model.zip"
        )
    model_path = project_path(trained_model_path)
    return model_path, model_path.with_name("vec_normalize.pkl")
