"""Format Conti's per-worker SB3 monitors without modifying the source CSVs."""

import argparse
from bisect import bisect_left
from collections import defaultdict
import csv
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np


_LABELS = {
    "worker": "Worker", "episode": "Episode", "local": "Lokal", "step": "Vektorstep",
    "r": "Return", "l": "Schritte", "t": "Zeit_s", "distance": "Distanz_m",
    "energy": "Delta_a²", "reached_target": "Im_Ziel", "truncated_distance": "Stagnation",
    "stayed_in_target": "Erfolg", "is_success": "Erfolg", "floor_crash": "Boden",
}
_FORMATS = {"r": ".6f", "t": ".3f", "distance": ".6f", "energy": ".5g",
            "peak_compression_mm": ".3f", "peak_bend_deg": ".3f", "min_tcp_height_m": ".6f"}


def _workers(folder):
    columns = []
    rows = []
    paths = sorted(folder.glob("*.monitor.csv"))
    for path in paths:
        worker = int(path.name.split(".")[0])
        with path.open(newline="") as stream:
            if not stream.readline().startswith("#"):
                raise ValueError(f"Missing SB3 monitor metadata in {path}")
            reader = csv.DictReader(stream)
            if not {"r", "l", "t"}.issubset(reader.fieldnames or ()):
                raise ValueError(f"Missing SB3 monitor columns in {path}")
            columns.extend(key for key in reader.fieldnames if key not in columns)
            step = 0
            for local, row in enumerate(reader, 1):
                if None in row or None in row.values():
                    raise ValueError(f"Incomplete row {local} in {path}")
                step += int(row["l"])
                rows.append(dict(row, worker=worker, local=local, step=step))
    return columns, rows, len(paths)


def _training(rows, workers, timesteps):
    # Each worker advances once per vector step. Episodes crossing a boundary
    # belong to the evaluation interval in which the terminal step occurred.
    groups = [[] for _ in range(len(timesteps) + 1)]
    rows.sort(key=lambda row: (row["step"], row["worker"]))
    for index, row in enumerate(rows, 1):
        row["episode"] = index
        groups[bisect_left(timesteps, row["step"] * workers)].append(row)
    for i, t in enumerate(timesteps):
        yield f"Bis Eval {i + 1} · {t} Transitions", groups[i]
    if groups[-1] or not timesteps:
        yield ("Nach der letzten Eval" if timesteps else "Ohne gespeicherte Eval"), groups[-1]


def _validation(rows, archive):
    if not archive:
        for index, row in enumerate(rows, 1):
            row["episode"] = index
        yield "Ohne evaluations.npz · alle Rohzeilen, Wertung und Eval-Grenzen unbekannt", rows
        return

    # SB3 may finish extra episodes on faster workers. Only the entries in
    # evaluations.npz counted, in this order. The worker CSVs add diagnostics.
    matches = defaultdict(list)
    for row in rows:
        matches[float(row["r"]), int(row["l"])].append(row)
    successes = archive.get("successes")
    for i, t in enumerate(archive["timesteps"]):
        group = []
        for j, (reward, length) in enumerate(zip(archive["results"][i], archive["ep_lengths"][i], strict=True)):
            candidates = matches[reward, length]
            # Do not guess the worker when identical returns and lengths recur.
            row = candidates[0].copy() if len(candidates) == 1 else {}
            row.update(episode=j + 1, r=reward, l=length)
            if successes is not None:
                row["stayed_in_target"] = successes[i, j]
            group.append(row)
        yield f"Eval {i + 1} · {t} Transitions · {len(group)} gewertete Episoden", group


def _cell(key, value):
    if value is None:
        return "—"
    if key in _FORMATS:
        return format(float(value), _FORMATS[key])
    return str(value)


def _write(path, columns, groups):
    header = [_LABELS.get(key, key) for key in columns]
    widths = list(map(len, header))
    blocks = []
    for title, rows in groups:
        lines = [[_cell(key, row.get(key)) for key in columns] for row in rows]
        for line in lines:
            widths = [max(width, len(cell)) for width, cell in zip(widths, line)]
        blocks.append((title, lines))

    def aligned(line):
        return "  ".join(cell.rjust(width) for cell, width in zip(line, widths)) + "\n"

    # VS Code can keep the table open during training. Publish complete files.
    stream = NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", delete=False)
    temporary = Path(stream.name)
    try:
        with stream:
            for title, lines in blocks:
                stream.write(title + "\n")
                stream.write(aligned(header))
                stream.writelines(map(aligned, lines))
                stream.write("\n")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def write_tables(run, output=None):
    """Regenerate aligned tables after validation, at training end or on demand."""
    tracking = Path(run) / "tracking"
    monitors = tracking / "monitor_logs"
    if not monitors.is_dir():
        raise FileNotFoundError(f"No monitor directory at {monitors}")
    output = Path(output) if output is not None else monitors
    output.mkdir(parents=True, exist_ok=True)
    source = tracking / "validation" / "evaluations.npz"
    archive = {}
    if source.is_file():
        with np.load(source, allow_pickle=False) as saved:
            archive = dict(saved)
    timesteps = archive["timesteps"].tolist() if archive else []
    train_columns, train, workers = _workers(monitors / "train")
    config = Path(run) / "checkpoint" / "config.json"
    if config.is_file():
        workers = json.loads(config.read_text()).get("n_train_envs") or workers
    common = ["episode", "worker", "local"]
    _write(output / "train.txt", [*common, "step", *train_columns], _training(train, workers, timesteps))
    columns, check, _ = _workers(monitors / "check")
    if archive:
        columns = list(dict.fromkeys(["r", "l", *columns]))
        if "successes" in archive and "stayed_in_target" not in columns:
            columns.append("stayed_in_target")
    _write(output / "check.txt", [*common, *columns], _validation(check, archive))
    return output


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Run folder, e.g. logs/conti/20261224-224230-smoke")
    parser.add_argument("--output", type=Path, help="Destination folder. Default: tracking/monitor_logs in the run.")
    args = parser.parse_args()
    try:
        folder = write_tables(args.run, args.output)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))
    print(folder / "check.txt")
    print(folder / "train.txt")


if __name__ == "__main__":
    cli()
