"""Continuum entry point: python -m robots.conti.run or direct script execution.

Train, save, then evaluate on the fixed continuum test set.
"""

import sys
import argparse
from pathlib import Path


if __package__ in (None, ""):
    # Direct execution puts robots/conti, rather than the repository root, on sys.path.
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from robots.conti.settings import get_config
from robots.conti.train import train
from robots.conti.testing import test
from robots.conti.test_set import load_cases


def main(config=None, *, evaluate=True, cases_path=None):
    """Run the continuum pipeline with supplied settings or fresh defaults."""
    config = get_config() if config is None else config
    if evaluate:
        suite = load_cases(cases_path, config=config)
        if not 1 <= config.get("test_cases", 500) <= len(suite["cases"]):
            raise ValueError("test_cases must be between 1 and the size of the fixed suite.")
        def final_evaluation(model_path):
            return test(config, trained_model_path=model_path, cases_path=cases_path,
                        limit=config.get("test_cases", 500))
        return train(config=config, final_evaluation=final_evaluation)
    return train(config=config)


def cli():
    parser = argparse.ArgumentParser(description="Train continuum, then evaluate on 500 fixed cases.")
    parser.add_argument("--skip-test", action="store_true", help="Train without running the held-out evaluation.")
    parser.add_argument("--cases", type=Path, help="Separate matching benchmark for another robot model.")
    args = parser.parse_args()
    main(evaluate=not args.skip_test, cases_path=args.cases)


if __name__ == "__main__":
    cli()
