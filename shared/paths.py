"""Resolve repository assets independently of the process working directory."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def project_path(path):
    path = Path(path)
    return path if path.is_absolute() else PROJECT_ROOT / path
