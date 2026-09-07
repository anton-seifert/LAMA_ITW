"""Run the conti training pipeline from the repository root."""

import argparse
from robots.conti.config import Settings
from robots.conti.train import train


def main(config=None):
    config = Settings.copy() if config is None else config
    train(config=config)
    # Continuum evaluation is still experimental; training saves the model.


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the conti robot using robots/conti/config.py.")
    parser.parse_args()
    main()
