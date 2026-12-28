"""Build the self-contained interactive V2/V3/V3.1–V3.3 comparison card."""

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path
import time

import numpy as np

from robots.conti import sweep_v3 as sweep_v3
from robots.conti import sweep_v3_1 as sweep_v3_1

ROOT = Path("logs/conti")
V2 = ROOT / "workspaces/4947a9680f606c169c20"
V3 = ROOT / "experiments/sweep-v3-20261227-1620"
V31 = ROOT / "experiments/sweep-v3.1-20261227-174400"
V32 = ROOT / "experiments/sweep-v3.1-random-20261227-191910"
EDGE_M = .01
RADIUS_M = .5
N = 50
FOLD_BITS = 2500
SIGNED_BITS = 5000
VOLUME_BITS = 500_000


def _b64_bits(ids, size):
    bits = np.zeros(size, dtype=np.uint8)
    valid = [int(i) for i in ids if 0 <= int(i) < size]
    if valid:
        bits[valid] = 1
    packed = np.packbits(bits, bitorder="little")
    return base64.b64encode(packed.tobytes()).decode("ascii")


def _decode_bits(value):
    return np.unpackbits(np.frombuffer(base64.b64decode(value), dtype=np.uint8), bitorder="little")


def voxel_linear_id(x, y, z):
    """Linear ID for a 100×100×50 upper-hemisphere 10-mm voxel grid."""
    if not (-N <= x < N and -N <= y < N and 0 <= z < N):
        raise ValueError("Voxel coordinates are outside the 500-mm upper workspace.")
    return (int(x) + N) * (2 * N) * N + (int(y) + N) * N + int(z)


def top_linear_id(voxel_id):
    """Project a packed volume ID to its x/y top-view cell."""
    voxel_id = int(voxel_id)
    if not 0 <= voxel_id < VOLUME_BITS:
        raise ValueError("Packed voxel ID is outside the volume grid.")
    return (voxel_id // ((2 * N) * N)) * (2 * N) + ((voxel_id // N) % (2 * N))


def union_bitsets(rows, field):
    """Return exact deduplicated bitset union for an iterable of packed rows."""
    rows = list(rows)
    if not rows:
        return np.zeros(0, dtype=np.uint8)
    out = np.zeros_like(_decode_bits(rows[0][field]))
    for row in rows:
        out |= _decode_bits(row[field])[:len(out)]
    return out


def union_count(rows, field):
    return int(np.count_nonzero(union_bitsets(rows, field)))


def _folded_rz_cells(points):
    """Use horizontal radius r=hypot(x,y), consistently with the polar sweep."""
    tcp = np.asarray(points)
    valid = (np.isfinite(tcp).all(axis=1) & (tcp[:, 2] >= 0) &
             (np.sum(tcp * tcp, axis=1) <= RADIUS_M * RADIUS_M))
    p = tcp[valid]
    if not len(p):
        return set()
    radial = np.hypot(p[:, 0], p[:, 1])
    rbin = np.floor(radial / EDGE_M).astype(int)
    zbin = np.floor(p[:, 2] / EDGE_M).astype(int)
    mask = (rbin >= 0) & (rbin < N) & (zbin >= 0) & (zbin < N)
    return set((rbin[mask] * N + zbin[mask]).tolist())


def _cell_ids(points):
    folded = set()
    signed = set()
    ring_profile = set()
    direct = set()
    lower = np.full(90, np.inf, dtype=float)
    upper = np.full(90, -np.inf, dtype=float)
    for raw in points:
        tcp = np.asarray(raw)
        folded.update(_folded_rz_cells(tcp))
        for xbin, zbin in sweep_v3_1._xz_cells(tcp, EDGE_M, upper_only=True):
            if -N <= xbin < N and 0 <= zbin < N:
                signed.add((int(xbin) + N) * N + int(zbin))
        ring_profile.update(sweep_v3_1._ring_profile(tcp, EDGE_M, RADIUS_M))
        direct.update(map(tuple, sweep_v3.cells_from_points(tcp, EDGE_M, RADIUS_M).tolist()))
        valid = (tcp[:, 2] >= 0) & (np.sum(tcp * tcp, axis=1) <= RADIUS_M * RADIUS_M)
        p = tcp[valid]
        if len(p):
            radial = np.hypot(p[:, 0], p[:, 1])
            angle = np.clip(np.floor(np.degrees(np.arctan2(radial, np.maximum(p[:, 2], 0)))).astype(int), 0, 89)
            distance = np.hypot(radial, p[:, 2])
            np.minimum.at(lower, angle, distance)
            np.maximum.at(upper, angle, distance)
    ring = sweep_v3_1._rotate_profile(ring_profile, EDGE_M, RADIUS_M)
    ring_ids = {voxel_linear_id(x, y, z) for x, y, z in ring
                if -N <= x < N and -N <= y < N and 0 <= z < N}
    direct_ids = {voxel_linear_id(x, y, z) for x, y, z in direct
                  if -N <= x < N and -N <= y < N and 0 <= z < N}
    return dict(fold=folded, signed=signed, ring=ring_ids, direct=direct_ids,
                lower=lower, upper=upper)


def _trace_data(folder, records):
    def points_iter():
        for record in records:
            with np.load(folder / record["file"]) as archive:
                yield archive["tcp"]

    points = list(points_iter())
    if not points:
        raise ValueError(f"No traces found under {folder}.")
    cells = _cell_ids(points)
    paths = []
    for record, tcp in zip(records, points, strict=True):
        control_dt = .01
        physics_dt = .0001
        archive_path = folder / record["file"]
        with np.load(archive_path) as archive:
            if "control_dt" in archive.files:
                control_dt = float(archive["control_dt"])
            if "physics_dt" in archive.files:
                physics_dt = float(archive["physics_dt"])
            elif "dt" in archive.files and "stride" in archive.files:
                physics_dt = float(archive["dt"])
                control_dt = physics_dt * int(archive["stride"])
        stride = max(1, round(control_dt / physics_dt))
        sampled = tcp[::stride]
        step = max(1, int(np.ceil(len(sampled) / 260)))
        sampled = sampled[::step]
        if len(sampled) and len(tcp) and not np.allclose(sampled[-1], tcp[-1]):
            sampled = np.vstack((sampled, tcp[-1]))
        paths.append(np.round(sampled[:, (0, 1, 2)] * 1000, 1).tolist())
    return cells, paths


def _series_row(series_id, group, label, detail, folder, records, *, default=False,
                default_core=False, elapsed_s=None):
    cells, paths = _trace_data(folder, records)
    lower, upper = cells.pop("lower"), cells.pop("upper")
    polar_lo = [None if not np.isfinite(v) else round(float(v * 1000), 3) for v in lower]
    polar_hi = [None if not np.isfinite(v) else round(float(v * 1000), 3) for v in upper]
    fold = cells["fold"]
    gap = sum(1 for cell in fold if 2 <= cell // N < 8 and 42 <= cell % N < 50)
    outer = sum(1 for cell in fold if cell // N >= 35)
    out = dict(id=series_id, group=group, label=label, detail=detail,
               default=default, defaultCore=default_core,
               fold=_b64_bits(fold, FOLD_BITS), signed=_b64_bits(cells["signed"], SIGNED_BITS),
               ring=_b64_bits(cells["ring"], VOLUME_BITS), direct=_b64_bits(cells["direct"], VOLUME_BITS),
               top=_b64_bits({top_linear_id(voxel) for voxel in cells["ring"]}, (2 * N) * (2 * N)),
               polar=[polar_lo, polar_hi], paths=paths,
               folded_count=len(fold), signed_count=len(cells["signed"]),
               ring_count=len(cells["ring"]), direct_count=len(cells["direct"]),
               gap_count=gap, outer_count=outer,
               runtime_s=float(elapsed_s if elapsed_s is not None else sum(float(r.get("elapsed_s", 0)) for r in records)),
               trace_count=len(records))
    return out


def _find_records(manifest, predicate):
    return [dict(r, file=r.get("file", f"{r.get('name')}.npz")) for r in manifest.get("traces", []) if predicate(r)]


def _check_model_hashes():
    v2 = json.loads((V2 / "sweep.json").read_text())
    v3 = json.loads((V3 / "sweep.json").read_text())
    v31 = json.loads((V31 / "sweep.json").read_text())
    v32 = json.loads((V32 / "sweep.json").read_text())
    hashes = [v2["physics"]["effective_xml_sha256"], v3["source_xml_sha256"],
              v31["model_sha256"], v32["model_sha256"]]
    if len(set(hashes)) != 1:
        raise ValueError(f"The compared experiment hashes differ: {hashes}")
    return hashes[0]


def build_series(v33_folder):
    model_hash = _check_model_hashes()
    rows = []
    v2_manifest = json.loads((V2 / "sweep.json").read_text())
    if v2_manifest["physics"]["max_control_torque_nm"] != .2:
        raise ValueError("V2 workspace is not the 0.2 N·m reference.")
    for i in range(8):
        name = f"mix{i}"
        rows.append(_series_row(f"v2_{name}", "V2 · Mix · 0,2 N·m", f"V2 {name}",
                                "direkt gemessene V2-Spur", V2,
                                [dict(name=name, file=f"{name}.npz")]))
    v2rows = [r for r in rows if r["id"].startswith("v2_")]
    v2aggregate = dict(id="v2_mix_all", group="V2 · Mix · 0,2 N·m", label="V2 mix0–7 · Vereinigung",
                       detail="alle acht Originalspuren", default=False, defaultCore=False)
    for key in ("fold", "signed", "ring", "direct", "top"):
        v2aggregate[key] = base64.b64encode(np.packbits(union_bitsets(v2rows, key), bitorder="little").tobytes()).decode("ascii")
    for key in ("folded_count", "signed_count", "ring_count", "direct_count"):
        if key == "folded_count": v2aggregate[key] = union_count(v2rows, "fold")
        elif key == "signed_count": v2aggregate[key] = union_count(v2rows, "signed")
        elif key == "ring_count": v2aggregate[key] = union_count(v2rows, "ring")
        elif key == "direct_count": v2aggregate[key] = union_count(v2rows, "direct")
    # Recompute aggregate region metrics from the packed folded occupancy.
    fold_v2 = union_bitsets(v2rows, "fold")
    v2aggregate["gap_count"] = sum(1 for x in range(2, 8) for z in range(42, 50) if fold_v2[x * N + z])
    v2aggregate["outer_count"] = sum(1 for x in range(35, 50) for z in range(50) if fold_v2[x * N + z])
    polar_lo, polar_hi = [], []
    for angle in range(90):
        values_lo = [r["polar"][0][angle] for r in v2rows if r["polar"][0][angle] is not None]
        values_hi = [r["polar"][1][angle] for r in v2rows if r["polar"][1][angle] is not None]
        polar_lo.append(min(values_lo) if values_lo else None)
        polar_hi.append(max(values_hi) if values_hi else None)
    v2aggregate.update(polar=[polar_lo, polar_hi], paths=[p for r in v2rows for p in r["paths"]],
                       runtime_s=sum(r["runtime_s"] for r in v2rows), trace_count=8)
    rows.append(v2aggregate)

    v3_manifest = json.loads((V3 / "sweep.json").read_text())
    v3_analysis = json.loads((V3 / "analysis.json").read_text())
    v3_records = [dict(name=name, file=f"{name}.npz") for name in v3_analysis["measured_traces"]]
    v3row = _series_row("v3_direct", "V3 · direkte Messung · 0,2 N·m", "V3 direkt · alle Messspuren",
                        f"{len(v3_records)} Spuren · direkte 3D-Zellen: {v3_analysis['direct']['cells']:,}".replace(",", "."),
                        V3, v3_records, elapsed_s=v3_analysis.get("total_measurement_runtime_s", 0))
    if v3row["direct_count"] != int(v3_analysis["direct"]["cells"]):
        raise AssertionError(f"V3 direct 3D count mismatch: {v3row['direct_count']} != {v3_analysis['direct']['cells']}")
    rows.append(v3row)

    v31_manifest = json.loads((V31 / "sweep.json").read_text())
    for category, label, selected, core in (
            ("slow", "V3.1 langsam · 2 Spuren", "slow", True),
            ("fast", "V3.1 schnell · 2 Spuren", "fast", True),
            ("random", "V3.1 altes random_2d", "random", False)):
        records = _find_records(v31_manifest, lambda r, c=selected: r.get("category") == c)
        rows.append(_series_row(f"v31_{category if category != 'random' else 'old_random'}", "V3.1 · langsame/schnelle Referenz · 0,2 N·m",
                                label, "gepaarte 2D-Rampe" if category != "random" else "alte random_commands-Spur",
                                V31, records, default=core, default_core=core))

    v32_manifest = json.loads((V32 / "sweep.json").read_text())
    variant_labels = v32_manifest.get("method_labels", {})
    for variant in v32_manifest["variants"]:
        records = _find_records(v32_manifest, lambda r, v=variant: r.get("variant") == v)
        rows.append(_series_row(f"v32_{variant}", "V3.2 Random · Drei-Seeds-Vereinigung",
                                variant_labels.get(variant, variant) + " · alle Seeds",
                                "Vereinigung der drei gepaarten Seeds", V32, records))
        for record in records:
            rows.append(_series_row(f"v32_{variant}_{record['seed']}", "V3.2 Random · Einzelne Seeds",
                                    variant_labels.get(variant, variant) + f" · Seed {record['seed']}",
                                    f"{record['control_steps']:,} Control-Schritte".replace(",", "."), V32, [record]))

    v33_folder = Path(v33_folder)
    v33_manifest = json.loads((v33_folder / "sweep.json").read_text())
    if v33_manifest.get("status") != "measured" or v33_manifest.get("model_sha256") != model_hash:
        raise ValueError("V3.3 run is incomplete or uses a different model.")
    for side in ("m3", "m1"):
        records = _find_records(v33_manifest, lambda r, s=side: r.get("side") == s)
        label = "Intervallwanderung M3" if side == "m3" else "Intervallwanderung M1 · gespiegelt"
        rows.append(_series_row(f"v33_{side}", "V3.3 Intervall · Drei-Seeds-Vereinigung", label,
                                "0–200 mN·m, zurück · gleiche Vorspannung", v33_folder, records))
        for record in records:
            rows.append(_series_row(f"v33_{side}_{record['seed']}", "V3.3 Intervall · Einzelne Seeds",
                                    label + f" · Seed {record['seed']}",
                                    f"{record['control_steps']:,} Control-Schritte".replace(",", "."), v33_folder, [record]))
    return rows, model_hash


def _validate_catalog(rows):
    by_id = {row["id"]: row for row in rows}
    historical = [by_id["v31_slow"], by_id["v31_fast"], by_id["v31_old_random"]]
    old_count = union_count(historical, "ring")
    if old_count != 105320:
        raise AssertionError(f"Historical V3.1 count did not reproduce: {old_count} != 105320")
    core = [by_id["v31_slow"], by_id["v31_fast"]]
    core_count = union_count(core, "ring")
    if core_count != 104544:
        raise AssertionError(f"Slow+fast reference did not reproduce: {core_count} != 104544")
    # Aggregate rows and their component rows must produce the same unions.
    for aggregate in ("v32_baseline", "v32_single_m1", "v32_single_m3", "v32_fine_low",
                      "v32_fast_independent", "v33_m3", "v33_m1"):
        parent = by_id[aggregate]
        prefix = aggregate + "_"
        children = [row for row in rows if row["id"].startswith(prefix) and
                    row["id"].split("_")[-1].isdigit()]
        if children and union_count(children, "ring") != parent["ring_count"]:
            raise AssertionError(f"Aggregate/component mismatch in {aggregate}.")
    return dict(v31_slow_fast_rotated=core_count, v31_all_rotated=old_count)


def render_card(rows, model_hash, folder, *, output=None, version="V3.3 comparison 1",
                source_runs=None, checks=None):
    folder = Path(folder)
    template = Path(__file__).with_name("sweep_v3_3_compare_template.html").read_text()
    payload = json.dumps(dict(series=rows, radius_mm=500, edge_mm=10, model_sha256=model_hash),
                         separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    destination = Path(output) if output else folder / "gesamtvergleich.html"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(template.replace("SERIES_DATA", payload))
    analysis = dict(version=version, model_sha256=model_hash,
                    source_runs=source_runs or {"v2": str(V2), "v3": str(V3), "v31": str(V31),
                                                "v32": str(V32), "v33": str(folder)},
                    series_count=len(rows), series=[{k: row[k] for k in (
                        "id", "group", "label", "folded_count", "signed_count", "ring_count",
                        "direct_count", "gap_count", "outer_count", "runtime_s", "trace_count")}
                        for row in rows], reproduction_checks=checks or _validate_catalog(rows))
    (folder / "vergleich-analyse.json").write_text(json.dumps(analysis, indent=2, allow_nan=False))
    return destination, analysis


def build(folder, *, output=None):
    folder = Path(folder)
    rows, model_hash = build_series(folder)
    checks = _validate_catalog(rows)
    return render_card(rows, model_hash, folder, output=output, checks=checks)


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=Path("logs/conti/experiments/sweep-v3.3-intervals-20261228"))
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    started = time.monotonic()
    output, result = build(args.run, output=args.out)
    print(f"[V3.3 Vergleich] {len(result['series'])} Reihen · HTML {output} · "
          f"Baseline={result['reproduction_checks']['v31_slow_fast_rotated']} · "
          f"V3.1 komplett={result['reproduction_checks']['v31_all_rotated']} · "
          f"{time.monotonic()-started:.1f} s", flush=True)


if __name__ == "__main__":
    cli()
