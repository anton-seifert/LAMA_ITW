"""Analyze V3.4 patterns and build the all-series interactive comparison card."""

from __future__ import annotations

import argparse
from itertools import combinations
import json
from pathlib import Path
import time

import numpy as np

from robots.conti import sweep_v3_3_compare as compare
from robots.conti import sweep_v3_4_patterns as patterns

V33 = Path("logs/conti/experiments/sweep-v3.3-intervals-20261228")
DEFAULT_RUN = Path("logs/conti/experiments/sweep-v3.4-patterns-20261228")
FOLD_BITS = 2500
VOLUME_BITS = 500_000
N = 50


def _union(rows, field, size):
    out = np.zeros(size, dtype=np.uint8)
    for row in rows:
        out |= compare._decode_bits(row[field])[:size]
    return out


def _count(bits):
    return int(np.count_nonzero(bits))


def _gap(bits):
    return int(sum(bits[x * N + z] for x in range(2, 8) for z in range(42, 50)))


def _outer(bits):
    return int(sum(bits[x * N + z] for x in range(35, 50) for z in range(50)))


def _metric_set(rows):
    fold = _union(rows, "fold", FOLD_BITS)
    signed = _union(rows, "signed", 5000)
    ring = _union(rows, "ring", VOLUME_BITS)
    direct = _union(rows, "direct", VOLUME_BITS)
    return dict(fold=fold, signed=signed, ring=ring, direct=direct,
                folded_count=_count(fold), signed_count=_count(signed),
                ring_count=_count(ring), direct_count=_count(direct),
                gap_count=_gap(fold), outer_count=_outer(fold))


def _delta_metrics(base, extra, *, elapsed_s):
    folded_new = int(np.count_nonzero(extra["fold"] & ~base["fold"]))
    ring_new = int(np.count_nonzero(extra["ring"] & ~base["ring"]))
    return dict(folded_abs=extra["folded_count"], signed_abs=extra["signed_count"],
                ring_abs=extra["ring_count"], direct_abs=extra["direct_count"],
                gap_abs=extra["gap_count"], outer_abs=extra["outer_count"],
                new_folded=folded_new, new_ring=ring_new,
                total_folded_after=_count(base["fold"] | extra["fold"]),
                total_ring_after=_count(base["ring"] | extra["ring"]),
                gap_after=_gap(base["fold"] | extra["fold"]),
                outer_after=_outer(base["fold"] | extra["fold"]),
                elapsed_s=float(elapsed_s))


def build_series(run_folder):
    run_folder = Path(run_folder)
    manifest_path = run_folder / "sweep.json"
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("status") != "measured":
        raise ValueError("V3.4 experiment is not complete.")
    if manifest.get("patterns") != list(patterns.PATTERNS):
        raise ValueError("V3.4 experiment's pattern registry differs from this analyzer.")
    if len(manifest.get("traces", [])) != len(patterns.PATTERNS) * len(manifest["seeds"]):
        raise AssertionError("Expected every V3.4 pattern/seed pair exactly once.")
    if any(int(r["control_steps"]) != manifest["control_budget"] for r in manifest["traces"]):
        raise AssertionError("Control budgets differ across V3.4 traces.")
    if len({r["command_sha256"] for r in manifest["traces"]}) != len(manifest["traces"]):
        raise AssertionError("Duplicate V3.4 command traces found.")
    old_rows, model_hash = compare.build_series(V33)
    if manifest.get("model_sha256") != model_hash:
        raise ValueError("V3.4 source model differs from all old comparison rows.")
    rows = list(old_rows)
    labels = manifest.get("labels", patterns.LABELS)
    pattern_rows = {}
    for pattern in patterns.PATTERNS:
        records = [dict(r, file=r["file"]) for r in manifest["traces"] if r["pattern"] == pattern]
        if len(records) != len(manifest["seeds"]):
            raise AssertionError(f"Pattern {pattern} does not have all paired seeds.")
        label = labels.get(pattern, pattern)
        aggregate = compare._series_row(
            f"v34_{pattern}", "V3.4 · Mustergruppen", label + " · Seed-Vereinigung",
            f"{len(records)} Seeds · je {manifest['control_budget']:,} Controls".replace(",", "."),
            run_folder, records)
        rows.append(aggregate)
        pattern_rows[pattern] = aggregate
        for record in records:
            rows.append(compare._series_row(
                f"v34_{pattern}_{record['seed']}", f"V3.4 · Seeds · {pattern}",
                label + f" · Seed {record['seed']}",
                f"{record['control_steps']:,} Controls · {record['elapsed_s']:.1f} s".replace(",", "."),
                run_folder, [record]))
    return rows, pattern_rows, manifest, model_hash


def analyze(rows, pattern_rows, manifest):
    by_id = {row["id"]: row for row in rows}
    core_rows = [by_id["v31_slow"], by_id["v31_fast"]]
    old_rows = [row for row in rows if not row["id"].startswith("v34_")]
    core = _metric_set(core_rows)
    old = _metric_set(old_rows)
    per_pattern = {}
    for name in patterns.PATTERNS:
        row = pattern_rows[name]
        extra = _metric_set([row])
        before_core = _delta_metrics(core, extra, elapsed_s=row["runtime_s"])
        before_old = _delta_metrics(old, extra, elapsed_s=row["runtime_s"])
        child = [r for r in rows if r["id"].startswith(f"v34_{name}_")]
        child_metrics = [_metric_set([r]) for r in child]
        metrics = dict(
            pattern=name, label=patterns.LABELS[name], seeds=[int(r["seed"]) for r in manifest["traces"]
                if r["pattern"] == name], **before_core,
            new_folded_vs_all_old=before_old["new_folded"],
            new_ring_vs_all_old=before_old["new_ring"],
            gap_after_all_old=before_old["gap_after"],
            outer_after_all_old=before_old["outer_after"],
            per_seed=dict(
                folded=[m["folded_count"] for m in child_metrics],
                ring=[m["ring_count"] for m in child_metrics],
                gap=[m["gap_count"] for m in child_metrics],
                outer=[m["outer_count"] for m in child_metrics],
                direct=[m["direct_count"] for m in child_metrics],
                elapsed_s=[float(r["runtime_s"]) for r in child]),
        )
        for metric in ("folded", "ring", "gap", "outer", "direct", "elapsed_s"):
            values = np.asarray(metrics["per_seed"][metric], dtype=float)
            metrics["per_seed"][metric + "_mean"] = float(values.mean())
            metrics["per_seed"][metric + "_sd"] = float(values.std(ddof=1)) if len(values) > 1 else 0.0
        per_pattern[name] = metrics

    pair_rows = []
    for a, b in combinations(patterns.PATTERNS, 2):
        selected = [pattern_rows[a], pattern_rows[b]]
        union = _metric_set(selected)
        row = _delta_metrics(core, union, elapsed_s=sum(pattern_rows[p]["runtime_s"] for p in (a, b)))
        old_row = _delta_metrics(old, union, elapsed_s=row["elapsed_s"])
        pair_rows.append(dict(patterns=[a, b], labels=[patterns.LABELS[a], patterns.LABELS[b]],
                              **row, new_folded_vs_all_old=old_row["new_folded"],
                              new_ring_vs_all_old=old_row["new_ring"],
                              gap_after_all_old=old_row["gap_after"],
                              outer_after_all_old=old_row["outer_after"]))
    rank_key = lambda r: (-r["gap_after"], -r["new_folded"], -r["new_ring"], r["elapsed_s"])
    ranked_single = sorted(per_pattern.values(), key=rank_key)
    ranked_pair = sorted(pair_rows, key=rank_key)

    greedy = []
    selected_names = []
    current_fold, current_ring = core["fold"].copy(), core["ring"].copy()
    remaining = set(patterns.PATTERNS)
    for _ in range(3):
        candidates = []
        for name in remaining:
            row = _metric_set([pattern_rows[name]])
            delta_gap = _gap(current_fold | row["fold"]) - _gap(current_fold)
            delta_rz = int(np.count_nonzero(row["fold"] & ~current_fold))
            delta_ring = int(np.count_nonzero(row["ring"] & ~current_ring))
            candidates.append((-delta_gap, -delta_rz, -delta_ring,
                               pattern_rows[name]["runtime_s"], name, row))
        if not candidates:
            break
        delta_gap_neg, delta_rz_neg, delta_ring_neg, elapsed, name, chosen = min(candidates)
        if delta_gap_neg == 0 and delta_rz_neg == 0 and delta_ring_neg == 0:
            break
        selected_names.append(name)
        current_fold |= chosen["fold"]
        current_ring |= chosen["ring"]
        remaining.remove(name)
        greedy.append(dict(pattern=name, label=patterns.LABELS[name],
                           marginal_gap=-delta_gap_neg, marginal_folded=-delta_rz_neg,
                           marginal_ring=-delta_ring_neg, worker_seconds=float(elapsed),
                           total_gap=_gap(current_fold), total_folded=_count(current_fold),
                           total_ring=_count(current_ring)))
    old_union = _metric_set(old_rows)
    v34_rows = [pattern_rows[p] for p in patterns.PATTERNS]
    all_new = _metric_set(v34_rows)
    total = _metric_set(old_rows + v34_rows)
    return dict(
        baseline_slow_fast={k: int(v) for k, v in core.items() if isinstance(v, (int, np.integer))},
        baseline_all_old={k: int(v) for k, v in old_union.items() if isinstance(v, (int, np.integer))},
        all_v34={k: int(v) for k, v in all_new.items() if isinstance(v, (int, np.integer))},
        all_rows={k: int(v) for k, v in total.items() if isinstance(v, (int, np.integer))},
        patterns=per_pattern, rank_single=ranked_single, rank_pair=ranked_pair[:24],
        greedy_combination=greedy, recommended_single=ranked_single[0] if ranked_single else None,
        recommended_pair=ranked_pair[0] if ranked_pair else None,
        selected_pattern_names=selected_names,
    )


def build(run_folder=DEFAULT_RUN):
    run_folder = Path(run_folder)
    started = time.monotonic()
    rows, pattern_rows, manifest, model_hash = build_series(run_folder)
    checks = compare._validate_catalog(rows)
    results = analyze(rows, pattern_rows, manifest)
    results["version"] = "V3.4 pattern comparison 1"
    results["model_sha256"] = model_hash
    results["source_runs"] = dict(v2=str(compare.V2), v3=str(compare.V3), v31=str(compare.V31),
                                  v32=str(compare.V32), v33=str(V33), v34=str(run_folder))
    results["unique_command_hashes_per_seed"] = manifest["pattern_unique_command_hashes"]
    results["patterns_count"] = len(patterns.PATTERNS)
    results["series_count"] = len(rows)
    results["trace_count"] = len(manifest["traces"])
    results["controls_total"] = int(sum(r["control_steps"] for r in manifest["traces"]))
    results["tcp_samples_total"] = int(sum(r["tcp_samples"] for r in manifest["traces"]))
    results["measurement_worker_seconds"] = float(sum(r["elapsed_s"] for r in manifest["traces"]))
    results["measurement_wall_seconds"] = float(manifest.get("wall_elapsed_s", 0))
    results["ram_pauses"] = int(manifest.get("pauses", 0))
    results["source_catalog_checks"] = checks
    base_rows = [row for row in rows if not row["id"].startswith("v34_")]
    compare.render_card(base_rows, model_hash, V33, output=V33 / "gesamtvergleich.html",
                        version="V3.3 radial comparison 2", checks=checks)
    destination, _ = compare.render_card(
        rows, model_hash, run_folder, output=run_folder / "gesamtvergleich.html",
        version="V3.4 radial all-series comparison 1",
        source_runs=results["source_runs"], checks=checks)
    results["analysis_elapsed_s"] = float(time.monotonic() - started)
    (run_folder / "vergleich-analyse.json").write_text(json.dumps(results, indent=2, allow_nan=False))
    return destination, results


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=DEFAULT_RUN)
    args = parser.parse_args()
    output, result = build(args.run)
    print(f"[V3.4 Vergleich] {result['patterns_count']} Muster · {result['trace_count']} Spuren · "
          f"{result['series_count']} Reihen · HTML {output} · "
          f"Empfehlung {result['recommended_pair']['patterns']} · "
          f"{result['analysis_elapsed_s']:.1f} s", flush=True)


if __name__ == "__main__":
    cli()
