"""Build the separate interactive V3.4 smoothed-envelope comparison card."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re

import mujoco
import numpy as np

RUN = Path("logs/conti/experiments/sweep-v3.4-patterns-20261228")
TEMPLATE = Path(__file__).with_name("sweep_v3_4_hulls_template.html")
CURVE_JS = Path(__file__).with_name("sweep_v3_4_hulls.js")


def straight_lengths(xml_path: Path) -> dict[str, float]:
    """Measure the straight kinematic length at qpos_spring with gravity disabled."""
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    model.opt.gravity[:] = 0.0
    base_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "boundary_0_center")
    tcp_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "tcp")
    if base_id < 0 or tcp_id < 0 or not hasattr(model, "qpos_spring"):
        raise ValueError("The V3.1 XML needs qpos_spring, boundary_0_center and tcp.")

    def length_at(qpos: np.ndarray) -> float:
        data = mujoco.MjData(model)
        data.qpos[:] = qpos
        data.ctrl[:] = 0.0
        mujoco.mj_forward(model, data)
        return float(np.linalg.norm(data.site_xpos[tcp_id] - data.site_xpos[base_id]) * 1000.0)

    return {
        "length_mm": length_at(model.qpos_spring),
        "reset_qpos0_mm": length_at(model.qpos0),
    }


def extract_data(card_path: Path) -> dict:
    html = card_path.read_text()
    start = html.index("const DATA = ") + len("const DATA = ")
    end = html.index(";\nconst N=", start)
    return json.loads(html[start:end])


def build(run: Path = RUN, output: Path | None = None) -> Path:
    run = Path(run)
    manifest = json.loads((run / "sweep.json").read_text())
    if manifest.get("status") != "measured":
        raise ValueError("The V3.4 pattern experiment is not complete.")
    original_card = run / "gesamtvergleich.html"
    data = extract_data(original_card)
    if data.get("model_sha256") != manifest.get("model_sha256"):
        raise ValueError("The comparison card and sweep use different model hashes.")
    lengths = straight_lengths(run / "robot.xml")
    if not np.isclose(lengths["length_mm"], 500.0, atol=1e-6):
        raise AssertionError(f"Expected qpos_spring reference length 500 mm, got {lengths['length_mm']:.9f} mm.")
    lengths = {key: round(value, 6) for key, value in lengths.items()}
    data.update(lengths)
    data["length_basis"] = "qpos_spring · zero gravity · boundary_0_center to tcp"
    data["reset_reference_note"] = "qpos0 reset length is displayed for clarity and is not used as L."
    payload = json.dumps(data, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    template = TEMPLATE.read_text()
    script = CURVE_JS.read_text()
    html = template.replace("SERIES_DATA", payload).replace("HULL_JS", script)
    if "SERIES_DATA" in html or "HULL_JS" in html:
        raise AssertionError("Template placeholders were not fully rendered.")
    destination = Path(output) if output else run / "huellenvergleich.html"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(html)
    return destination


def cli() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=RUN)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    output = build(args.run, args.out)
    info = straight_lengths(Path(args.run) / "robot.xml")
    print(f"[V3.4 Hüllenvergleich] {output} · L(qpos_spring)={info['length_mm']:.1f} mm · "
          f"qpos0 reset={info['reset_qpos0_mm']:.1f} mm · keine neue Simulation", flush=True)


if __name__ == "__main__":
    cli()

