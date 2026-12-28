"""Run the dof2 training pipeline from the repository root."""

import argparse
from robots.dof2.config import Settings
from robots.dof2.train import train
from shared.render import render


def main(config=None):
    config = Settings.copy() if config is None else config
    train(config=config)
    render(config=config)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the dof2 robot using robots/dof2/config.py.")
    parser.parse_args()
    main()
