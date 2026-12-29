"""Automate fixed-bank, multi-seed PPO comparisons and cross-backend replay."""

from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
import time
import uuid

import numpy as np

from robots.conti.modular_torch_config import load_config, validate_config
from robots.conti.modular_train import _sha256, evaluate_checkpoint, train
from robots.conti.modular_torch_env import load_goal_bank


BACKENDS = {
    "mujoco-cpu": {"physics_backend": "mujoco-cpu", "physics_device": "cpu", "device": "cpu"},
    "warp-cpu": {"physics_backend": "warp", "physics_device": "cpu", "device": "cpu"},
    "warp-cuda": {"physics_backend": "warp", "physics_device": "cuda", "device": "cuda"},
}
REPLAY_TOLERANCES = {
    "observation": 3e-4,
    "action": 3e-4,
    "reward": 3e-4,
    "reward_components": 3e-4,
    "tcp_m": 1e-5,
    "target_m": 0.0,
    "distance_m": 1e-5,
}
EXACT_FIELDS = (
    "episode_offsets", "goal_cell", "start_index", "episode_index", "done",
    "reward_names", "goal_cells_are_disjoint_from_training",
)
QUALITY_FIELDS = (
    "success_rate", "floor_failure_rate", "timeout_rate", "mean_end_distance_m",
    "p90_end_distance_m", "mean_return", "mean_effort_nm2_step_sum",
    "mean_peak_module_bend_deg",
)


def _read_replay(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key].copy() for key in archive.files}


def compare_replays(reference: dict[str, np.ndarray], candidate: dict[str, np.ndarray]) -> dict:
    """Compare a fixed trace with predeclared numeric limits and exact episode keys."""
    exact = {}
    for key in EXACT_FIELDS:
        if key not in reference or key not in candidate:
            exact[key] = False
        else:
            exact[key] = bool(np.array_equal(reference[key], candidate[key]))
    metrics = {}
    for key, tolerance in REPLAY_TOLERANCES.items():
        if key not in reference or key not in candidate:
            metrics[key] = {"finite": False, "same_shape": False,
                            "max_abs": None, "tolerance": tolerance,
                            "within_tolerance": False}
            continue
        left = np.asarray(reference[key])
        right = np.asarray(candidate[key])
        same_shape = left.shape == right.shape
        finite = bool(np.issubdtype(left.dtype, np.number)
                      and np.issubdtype(right.dtype, np.number)
                      and np.isfinite(left).all() and np.isfinite(right).all())
        delta = float(np.max(np.abs(left - right))) if same_shape and finite and left.size else 0.0
        metrics[key] = {
            "finite": finite,
            "same_shape": same_shape,
            "max_abs": delta if finite and same_shape else None,
            "tolerance": tolerance,
            "within_tolerance": bool(finite and same_shape and delta <= tolerance),
        }
    return {
        "exact_episode_fields": exact,
        "numeric_fields": metrics,
        "within_tolerance": (all(exact.values())
                             and all(item["within_tolerance"] for item in metrics.values())),
        "tolerances_max_abs": dict(REPLAY_TOLERANCES),
    }


def _aggregate(rows: list[dict], key_fields: tuple[str, ...], value_fields: tuple[str, ...]) -> list[dict]:
    grouped: dict[tuple, list[dict]] = {}
    for row in rows:
        key = tuple(row[field] for field in key_fields)
        grouped.setdefault(key, []).append(row)
    summaries = []
    for key, group in sorted(grouped.items()):
        summary = {field: value for field, value in zip(key_fields, key)}
        summary["seed_count"] = len(group)
        for field in value_fields:
            values = np.asarray([row[field] for row in group if row.get(field) is not None], dtype=np.float64)
            if len(values):
                summary[f"{field}_mean"] = float(values.mean())
                summary[f"{field}_std"] = float(values.std(ddof=1)) if len(values) > 1 else 0.0
            else:
                summary[f"{field}_mean"] = None
                summary[f"{field}_std"] = None
        summaries.append(summary)
    return summaries


def _parse_hourly_rates(values: list[str]) -> dict[str, float]:
    rates = {}
    for value in values:
        try:
            backend, raw_rate = value.split("=", 1)
            rate = float(raw_rate)
        except (ValueError, TypeError) as error:
            raise ValueError("hourly rates must use BACKEND=USD_PER_HOUR.") from error
        if backend not in BACKENDS or not math.isfinite(rate) or rate < 0:
            raise ValueError("hourly rates need a supported backend and finite non-negative USD rate.")
        rates[backend] = rate
    return rates


def _validate_test_episode_limit(value: int | None, available: int) -> int:
    if value is None:
        return available
    if type(value) is not int or value < 1 or value > available:
        raise ValueError(f"test_episodes must be between 1 and the {available} saved test cases.")
    return value


def _validated_evaluation_episode_count(evaluation: dict, expected: int) -> int:
    """Reject a replay report that silently contains fewer than the requested cases."""
    metrics = evaluation.get("metrics")
    rows = evaluation.get("episodes")
    counts = {
        "evaluation_test_episodes": evaluation.get("evaluation_test_episodes"),
        "metrics.episodes": metrics.get("episodes") if isinstance(metrics, dict) else None,
        "episode rows": len(rows) if isinstance(rows, list) else None,
    }
    mismatches = {name: count for name, count in counts.items() if count != expected}
    if mismatches:
        details = ", ".join(f"{name}={count!r}" for name, count in mismatches.items())
        raise RuntimeError(
            f"Backend replay evaluated {details}; expected exactly {expected} test episodes."
        )
    return expected


def run_comparison(*, config_path: Path | None, bank_path: Path, seeds: tuple[int, ...],
                   train_backends: tuple[str, ...], replay_backends: tuple[str, ...],
                   output_dir: Path, total_timesteps: int | None = None,
                   num_envs: int | None = None, n_steps: int | None = None,
                   batch_size: int | None = None, max_episode_steps: int | None = None,
                   test_episodes: int | None = None,
                   hourly_rates: dict[str, float] | None = None,
                   code_revision: str | None = None, run_prefix: str = "issue27-g") -> dict:
    if not seeds or len(set(seeds)) != len(seeds) or any(type(seed) is not int or seed < 0 for seed in seeds):
        raise ValueError("seeds must be a non-empty sequence of unique non-negative integers.")
    if not train_backends or not replay_backends:
        raise ValueError("At least one training backend and replay backend are required.")
    if any(name not in BACKENDS for name in (*train_backends, *replay_backends)):
        raise ValueError(f"Backends must be selected from {', '.join(BACKENDS)}.")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}", run_prefix):
        raise ValueError("run_prefix must be a short filesystem-safe identifier.")
    bank_path = Path(bank_path).expanduser().resolve()
    if not bank_path.is_file():
        raise FileNotFoundError(f"A verified measured goal bank is required: {bank_path}")
    test_episodes = _validate_test_episode_limit(test_episodes, len(load_goal_bank(bank_path).test))
    output_dir = Path(output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    config = load_config(config_path)
    if total_timesteps is not None:
        config["total_timesteps"] = int(total_timesteps)
    if num_envs is not None:
        config["num_envs"] = int(num_envs)
    if n_steps is not None:
        config["ppo"]["n_steps"] = int(n_steps)
    if batch_size is not None:
        config["ppo"]["batch_size"] = int(batch_size)
    if max_episode_steps is not None:
        config["max_episode_steps"] = int(max_episode_steps)
    validate_config(config)
    rates = hourly_rates or {}
    runs = []
    replay_rows = []
    parity_rows = []
    matrix = {}

    for train_backend in train_backends:
        for seed in seeds:
            run_id = (f"{run_prefix}-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}-"
                      f"s{seed}-{train_backend}-{uuid.uuid4().hex[:6]}")
            run_config = deepcopy(config)
            run_config.update(
                run_id=run_id,
                seed=seed,
                physics_backend=BACKENDS[train_backend]["physics_backend"],
                physics_device=BACKENDS[train_backend]["physics_device"],
                device=BACKENDS[train_backend]["device"],
            )
            if code_revision is not None:
                run_config["code_revision_override"] = code_revision
            started = time.perf_counter()
            run_dir = train(run_config, reuse_goal_bank_path=bank_path)
            wall_s = time.perf_counter() - started
            resolved = json.loads((run_dir / "resolved_config.json").read_text(encoding="utf-8"))
            train_eval = json.loads((run_dir / "results" / "final_eval.json").read_text(encoding="utf-8"))
            train_rate = rates.get(train_backend)
            run_row = {
                "run_id": run_id,
                "seed": seed,
                "training_backend": train_backend,
                "simulation_backend": resolved.get("simulation_backend"),
                "run_dir": str(run_dir),
                "run_manifest_sha256": _sha256(run_dir / "run_manifest.json"),
                "code_revision": resolved.get("code_revision"),
                "code_dirty": resolved.get("code_dirty"),
                "source_tree_sha256": resolved.get("source_tree_sha256"),
                "snapshot_xml_sha256": resolved.get("snapshot_xml_sha256"),
                "profile_sha256": resolved.get("source_profile_sha256"),
                "transitions": int(train_eval["training_transitions"]),
                "training_wall_s": float(wall_s),
                "training_transitions_per_s": float(train_eval["training_transitions"] / max(wall_s, 1e-9)),
                "hourly_rate_usd": train_rate,
                "training_cost_estimate_usd": (None if train_rate is None
                                                else float(wall_s * train_rate / 3600.0)),
            }
            runs.append(run_row)
            matrix[run_id] = {"run": run_row, "replays": {}}

            for replay_backend in replay_backends:
                replay_dir = output_dir / "replays" / run_id / replay_backend
                replay_started = time.perf_counter()
                result_dir = evaluate_checkpoint(
                    run_dir / "checkpoint" / "policy.npz",
                    device_override=BACKENDS[replay_backend]["device"],
                    physics_backend_override=BACKENDS[replay_backend]["physics_backend"],
                    physics_device_override=BACKENDS[replay_backend]["physics_device"],
                    output_dir=replay_dir,
                    test_episode_limit=test_episodes,
                )
                replay_wall_s = time.perf_counter() - replay_started
                evaluation = json.loads((result_dir / "final_eval.json").read_text(encoding="utf-8"))
                evaluated_episodes = _validated_evaluation_episode_count(evaluation, test_episodes)
                metrics = evaluation["metrics"]
                rate = rates.get(replay_backend)
                replay_row = {
                    "run_id": run_id,
                    "seed": seed,
                    "training_backend": train_backend,
                    "replay_backend": replay_backend,
                    "evaluation_test_episodes": evaluated_episodes,
                    "metrics": metrics,
                    "replay_wall_s": float(replay_wall_s),
                    "replay_sha256": _sha256(result_dir / "replay.npz"),
                    "hourly_rate_usd": rate,
                    "replay_cost_estimate_usd": (None if rate is None
                                                  else float(replay_wall_s * rate / 3600.0)),
                    "result_dir": str(result_dir),
                }
                replay_rows.append(replay_row)
                matrix[run_id]["replays"][replay_backend] = replay_row

            replay_costs = [row["replay_cost_estimate_usd"]
                            for row in matrix[run_id]["replays"].values()]
            train_cost = run_row["training_cost_estimate_usd"]
            run_row["total_cost_estimate_usd"] = (
                None if train_cost is None or any(value is None for value in replay_costs)
                else float(train_cost + sum(replay_costs))
            )

            if "mujoco-cpu" in matrix[run_id]["replays"]:
                reference = _read_replay(Path(matrix[run_id]["replays"]["mujoco-cpu"]["result_dir"]) / "replay.npz")
                for replay_backend in replay_backends:
                    if replay_backend == "mujoco-cpu":
                        continue
                    candidate = _read_replay(Path(matrix[run_id]["replays"][replay_backend]["result_dir"]) / "replay.npz")
                    parity = compare_replays(reference, candidate)
                    parity_rows.append({"run_id": run_id, "seed": seed,
                                        "reference_backend": "mujoco-cpu",
                                        "candidate_backend": replay_backend, **parity})

    quality_rows = []
    for row in replay_rows:
        quality_rows.append({
            "training_backend": row["training_backend"],
            "replay_backend": row["replay_backend"],
            **{name: row["metrics"].get(name) for name in QUALITY_FIELDS},
        })
    runtime_rows = [{
        "backend": row["training_backend"],
        "training_wall_s": row["training_wall_s"],
        "training_transitions_per_s": row["training_transitions_per_s"],
        "training_cost_estimate_usd": row["training_cost_estimate_usd"],
        "total_cost_estimate_usd": row.get("total_cost_estimate_usd"),
    } for row in runs]
    replay_runtime_rows = [{
        "backend": row["replay_backend"],
        "replay_wall_s": row["replay_wall_s"],
        "replay_cost_estimate_usd": row["replay_cost_estimate_usd"],
    } for row in replay_rows]
    report = {
        "schema_version": 1,
        "kind": "modular_multi_seed_backend_comparison",
        "status": "complete",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "config": {
            "profile_id": config.get("profile_id") or Path(config["profile_path"]).stem,
            "snapshot_xml_sha256": runs[0]["snapshot_xml_sha256"] if runs else None,
            "goal_bank_sha256": _sha256(bank_path),
            "test_episodes": int(config["goal_bank"]["test_cells"]),
            "replay_test_episodes": test_episodes,
            "seeds": list(seeds),
            "training_backends": list(train_backends),
            "replay_backends": list(replay_backends),
            "total_timesteps": int(config["total_timesteps"]),
            "num_envs": int(config["num_envs"]),
            "ppo_n_steps": int(config["ppo"]["n_steps"]),
            "max_episode_steps": int(config["max_episode_steps"]),
            "hourly_rates_usd": rates,
            "cost_basis": "estimated from measured wall time × supplied all-in hourly rate; not a billed invoice",
        },
        "replay_tolerances_max_abs": dict(REPLAY_TOLERANCES),
        "runs": runs,
        "replays": replay_rows,
        "replay_parity": parity_rows,
        "quality_summary": _aggregate(quality_rows,
                                       ("training_backend", "replay_backend"), QUALITY_FIELDS),
        "runtime_cost_summary": _aggregate(runtime_rows, ("backend",),
                                            ("training_wall_s", "training_transitions_per_s",
                                             "training_cost_estimate_usd",
                                             "total_cost_estimate_usd")),
        "replay_runtime_cost_summary": _aggregate(replay_runtime_rows, ("backend",),
                                                  ("replay_wall_s", "replay_cost_estimate_usd")),
        "limitations": [
            "Costs are estimates unless a separately verified invoice is provided.",
            "Multi-seed comparisons measure the configured profile and held-out bank only.",
            "Replay parity is a separate fixed-tolerance gate and does not imply policy quality or hardware readiness.",
        ],
    }
    report_path = output_dir / "comparison.json"
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n",
                           encoding="utf-8")
    return report


def cli(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--bank", type=Path, required=True,
                        help="Verified results/goal_bank.npz shared across every seed and backend.")
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--train-backends", nargs="+", choices=tuple(BACKENDS),
                        default=("mujoco-cpu", "warp-cpu"))
    parser.add_argument("--replay-backends", nargs="+", choices=tuple(BACKENDS),
                        default=("mujoco-cpu", "warp-cpu"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--total-timesteps", type=int)
    parser.add_argument("--num-envs", type=int)
    parser.add_argument("--n-steps", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--max-episode-steps", type=int)
    parser.add_argument("--test-episodes", type=int,
                        help="Replay only the first N saved test cases (local smoke; default: all).")
    parser.add_argument("--hourly-rate", action="append", default=[], metavar="BACKEND=USD_PER_HOUR")
    parser.add_argument("--code-revision", help="Explicit commit id for source bundles without .git metadata.")
    parser.add_argument("--run-prefix", default="issue27-g")
    args = parser.parse_args(argv)
    try:
        report = run_comparison(
            config_path=args.config, bank_path=args.bank, seeds=tuple(args.seeds),
            train_backends=tuple(args.train_backends), replay_backends=tuple(args.replay_backends),
            output_dir=args.output_dir, total_timesteps=args.total_timesteps,
            num_envs=args.num_envs, n_steps=args.n_steps, batch_size=args.batch_size,
            max_episode_steps=args.max_episode_steps,
            test_episodes=args.test_episodes,
            hourly_rates=_parse_hourly_rates(args.hourly_rate),
            code_revision=args.code_revision, run_prefix=args.run_prefix,
        )
    except (OSError, RuntimeError, ValueError, NotImplementedError) as error:
        parser.exit(2, f"error: {error}\n")
    print(f"Comparison written to {Path(args.output_dir).expanduser().resolve() / 'comparison.json'}")
    print(f"Runs: {len(report['runs'])}; replays: {len(report['replays'])}; parity checks: {len(report['replay_parity'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(cli())
