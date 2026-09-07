"""Run the dof3 training pipeline from the repository root."""

import argparse
from robots.dof3.config import Settings
from robots.dof3.train import train
from shared.render import render
from robots.dof3.testing import test
from robots.dof3.test_set import test_start_config


def main(config=None):
    config = Settings.copy() if config is None else config
    train(config=config)
    test(start_configs=test_start_config, general_config=config)
    render(config=config)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the dof3 robot using robots/dof3/config.py.")
    parser.parse_args()
    main()
