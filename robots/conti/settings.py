"""Load the local Conti experiment without modifying existing settings.

Run `python -m robots.conti.settings` to initialize config.py before editing
it. For reproducible reference runs import config_baseline directly.
"""

import argparse
from pathlib import Path
import runpy
from tempfile import NamedTemporaryFile
from threading import Lock


_DIR = Path(__file__).resolve().parent
_LOAD_LOCK = Lock()

# Environment contribution → local weight. Keep the historical checkpoint keys.
REWARD_WEIGHTS = {
    "distance_reward": "distance_reward",
    "in_range_reward": "in_range_reward",
    "goal_reward": "goal_reward",
    "truncated_distance": "truncated_distance_reward",
    "floor_crash_reward": "crash_reward",
    "floor_distance": "floor_distance_reward",
    "bending_reward": "bending_reward_weight",
    "energy_reward": "energy_reward",
    "singularity_reward": "singularity_reward_factor",
}


def _initialize(template: Path, local: Path):
    if local.exists():
        return
    # Publish a complete copy atomically. Concurrent launches cannot overwrite
    # a user's file or read the other process's partially written config.
    contents = template.read_bytes()
    staging = NamedTemporaryFile(dir=local.parent, delete=False)
    path = Path(staging.name)
    try:
        with staging:
            staging.write(contents)
        try:
            local.hardlink_to(path)
        except FileExistsError:
            pass
    finally:
        path.unlink()


def _missing_keys(expected, actual, prefix=""):
    for key, value in expected.items():
        name = f"{prefix}{key}"
        if key not in actual:
            yield name
        elif isinstance(value, dict) and isinstance(actual[key], dict):
            yield from _missing_keys(value, actual[key], name + ".")


def get_config():
    """Create config.py once, then read the current local Python settings."""
    template = _DIR / "config_template.py"
    local = _DIR / "config.py"
    _initialize(template, local)
    # runpy reloads same-second edits but temporarily changes sys.modules.
    with _LOAD_LOCK:
        expected = runpy.run_path(str(template), run_name="robots.conti._template")["Settings"]
        factory = runpy.run_path(str(local), run_name="robots.conti._local").get("get_config")
    if not callable(factory):
        raise ValueError(f"{local} needs get_config(). See {template} for the current format.")
    config = factory()
    if not isinstance(config, dict):
        raise ValueError(f"{local} get_config() must return a dictionary.")
    missing = list(_missing_keys(expected, config))
    if missing:
        raise ValueError(
            f"{local} is missing: {', '.join(missing)}. "
            f"Copy the required settings manually from {template}."
        )
    return config


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rewards", action="store_true", help="List local weights and their replay keys.")
    args = parser.parse_args()
    config = get_config()
    print(f"Local Conti config: {_DIR / 'config.py'}")
    if args.rewards:
        print(f"{'Config':<28} {'Weight':>10}   Replay")
        for name, key in REWARD_WEIGHTS.items():
            print(f"{key:<28} {config[key]:>10g}   {name}")
