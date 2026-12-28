"""Render time-synchronized robot geometry, TCP tracks and four motor commands from a sweep."""
import argparse
from functools import lru_cache
import json
import math
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from robots.conti.sweep import comparison, trace

BG, PANEL, TEXT, MUTED, GRID = "#0b1725", "#12253a", "#f0f7fd", "#a0b7cd", "#274157"
TEAL, AMBER = "#47e3c2", "#ffba60"
COLORS = (TEAL, "#87afff", AMBER, "#f393b9")


@lru_cache(None)
def font(size, bold=False):
    return ImageFont.truetype("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf", size)


def dot(draw, pt, radius, color):
    x, y = pt
    draw.ellipse((x-radius, y-radius, x+radius, y+radius), fill=color)


def text(draw, x, y, value, size=17, color=TEXT, bold=False, anchor="lm"):
    draw.text((x, y), value, font=font(size, bold), fill=color, anchor=anchor)


def _tick_step(low, high, count=5):
    raw = max((high-low) / count, 1e-9)
    power = 10 ** math.floor(math.log10(raw))
    scaled = raw / power
    factor = 1 if scaled <= 1 else 2 if scaled <= 2 else 5 if scaled <= 5 else 10
    return factor * power


def ticks(low, high, count=5):
    step = _tick_step(low, high, count)
    first = math.ceil((low - step*1e-8) / step) * step
    last = math.floor((high + step*1e-8) / step) * step
    return np.arange(first, last + step*.25, step).tolist()


def chart(draw, x, y, width, height, values, maximum, index, colors):
    maximum = max(float(maximum), 1e-9)
    for k in (0, .5, 1):
        yy = y + (1-k)*height
        draw.line((x, yy, x+width, yy), fill=GRID)
        text(draw, x-10, yy, f"{maximum*k:g}", 13, MUTED, anchor="rm")
    for v, c in zip(values.T, colors):
        points = list(zip(np.linspace(x, x+width, len(v)), y+height-height*v/maximum))
        draw.line(points, fill=c, width=2)
    cursor = x + index / max(1, len(values)-1) * width
    draw.line((cursor, y-6, cursor, y+height+6), fill=TEXT, width=2)


def _physics_dt(folder, name):
    with np.load(folder / f"{name}.npz") as f:
        return float(f["dt"])


def frames(folder, arc, speed, fps):
    meta = json.loads((folder / "sweep.json").read_text())
    if arc:
        spine, u, dt, ref, direction, error = comparison(folder)
        physics_dt = _physics_dt(folder, "arc")
    else:
        spine, u, dt = trace(folder, "drive1")
        physics_dt = _physics_dt(folder, "drive1")
    tip = spine[:, -1]
    modules = spine.shape[1] - 1
    physics = meta.get("physics", meta.get("mechanics", {})) or {}
    torque_limit = float(physics.get("max_control_torque_nm", np.max(u))) * 1000
    torque_limit = max(torque_limit, float(np.max(u)), 1e-9)
    radius_mm = float(meta.get("radius_m", np.max(np.linalg.norm(tip, axis=1))/1000)) * 1000
    lateral = (np.cos(np.radians(direction))[:, None]*spine[:, :, 0] +
               np.sin(np.radians(direction))[:, None]*spine[:, :, 1]) if arc else spine[:, :, 0]

    # Include the full vertical sweep and reference silhouette before fitting the arm panel.
    arm_z = spine[:, :, 2].ravel()
    arm_lateral = lateral.ravel()
    if arc:
        reference_lateral = (np.cos(np.radians(direction))[:, None]*ref[:, :, 0] +
                             np.sin(np.radians(direction))[:, None]*ref[:, :, 1])
        arm_z = np.r_[arm_z, ref[:, :, 2].ravel()]
        arm_lateral = np.r_[arm_lateral, reference_lateral.ravel()]
    z_pad = max(float(np.ptp(arm_z))*.04, radius_mm*.01, 1.0)
    zlo, zhi = float(arm_z.min())-z_pad, float(arm_z.max())+z_pad
    arm_zlo = zlo
    x_span = max(float(np.max(np.abs(arm_lateral))), 1.0)
    arm_scale = min(.8, 140/x_span, 365/(zhi-zlo))
    arm_y = lambda value: 614 - arm_scale*(value-arm_zlo)

    base = Image.new("RGB", (1280, 720), BG)
    d = ImageDraw.Draw(base)
    text(d, 36, 34, "CONTI    /    02   ROTATION" if arc else "CONTI    /    01   VORSPANNUNG", 15, TEAL, True)
    text(d, 36, 76, "Azimut 0° bis 90°   ·   Simulation und gedrehte Referenz" if arc else
         "Motor 1   ·   Zugverlauf und TCP-Bahn", 28, TEXT, True)
    for box in [(32, 114, 378, 661), (394, 114, 864, 661), (880, 114, 1248, 661)]:
        d.rounded_rectangle(box, 16, fill=PANEL)
    text(d, 54, 144, "Arm  /  mitgedrehte Ansicht" if arc else "Arm  /  Seitenansicht", 19, TEXT, True)
    text(d, 54, 174, f"{modules} Module   ·   {modules + 1} Messpunkte", 15, MUTED)
    text(d, 417, 144, "TCP  /  Draufsicht" if arc else "TCP  /  Seitenansicht", 19, TEXT, True)
    text(d, 417, 174, "Simulation", 15, TEAL, True)
    text(d, 543, 174, "Rotierte Referenz" if arc else "Gesamte Bahn", 15, AMBER if arc else MUTED)
    text(d, 901, 144, "Drehmoment  /  mN·m", 19, TEXT, True)
    text(d, 901, 174, f"Grenze {torque_limit:g} mN·m", 14, MUTED)

    for value in ticks(arm_zlo, zhi):
        y = arm_y(value)
        d.line((82, y, 347, y), fill=GRID)
        text(d, 75, y, f"{value:g}", 13, MUTED, anchor="rm")
    base_y = arm_y(0)
    d.line((213, 214, 213, 615), fill=GRID)
    d.rounded_rectangle((183, base_y-5, 243, base_y+5), 4, fill=MUTED)
    text(d, 54, 640, "Höhe in mm", 14, MUTED)

    if arc:
        all_xy = np.vstack((tip[:, :2], ref[:, -1, :2]))
        padding = max(radius_mm*.02, float(np.ptp(all_xy, axis=0).max())*.08, 1.0)
        xlo, ylo = np.minimum(all_xy.min(axis=0), 0) - padding
        xhi, yhi = np.maximum(all_xy.max(axis=0), 0) + padding
        scale = min(350/(xhi-xlo), 350/(yhi-ylo))
        X = lambda v: 470 + (v-xlo)*scale
        Y = lambda v: 565 - (v-ylo)*scale
        coords = np.stack((X(tip[:, 0]), Y(tip[:, 1])), axis=1)
        theory = np.stack((X(ref[:, -1, 0]), Y(ref[:, -1, 1])), axis=1)
        x_ticks, y_ticks = ticks(xlo, xhi), ticks(ylo, yhi)
        axis_caption = "X und Y in mm"
    else:
        padding_x = max(float(np.ptp(tip[:, 0]))*.12, radius_mm*.01, 1.0)
        padding_z = max(float(np.ptp(tip[:, 2]))*.12, radius_mm*.02, 1.0)
        xlo, xhi = float(tip[:, 0].min())-padding_x, float(tip[:, 0].max())+padding_x
        zlo, zhi = float(tip[:, 2].min())-padding_z, float(tip[:, 2].max())+padding_z
        X = lambda v: 470 + (v-xlo)/(xhi-xlo)*370
        Y = lambda v: 565 - (v-zlo)/(zhi-zlo)*350
        coords = np.stack((X(tip[:, 0]), Y(tip[:, 2])), axis=1)
        x_ticks, y_ticks = ticks(xlo, xhi), ticks(zlo, zhi)
        axis_caption = "X und Höhe in mm"
    for value in x_ticks:
        d.line((X(value), 210, X(value), 565), fill=GRID)
        text(d, X(value), 585, f"{value:g}", 14, MUTED, anchor="mm")
    for value in y_ticks:
        d.line((470 if arc else 441, Y(value), 843, Y(value)), fill=GRID)
        text(d, 458 if arc else 433, Y(value), f"{value:g}", 14, MUTED, anchor="rm")
    text(d, 417, 616, f"{axis_caption}  ·  Azimut in Grad" if arc else axis_caption, 14, MUTED)
    if not arc:
        d.line(list(map(tuple, coords)), fill="#58748d", width=2)

    text(d, 901, 406, "TCP-Abweichung in mm" if arc else "Motor 1 über die gesamte Zeit", 16, TEXT, True)
    series = error if arc else u[:, 0]
    chart_max = max(.5, np.ceil(float(np.max(series))*2)/2) if arc else torque_limit
    frame_count = max(2, round((len(tip)-1)*dt*fps/speed))
    for i in np.rint(np.linspace(0, len(tip)-1, frame_count)).astype(int):
        frame = base.copy()
        d = ImageDraw.Draw(frame)
        pts = list(zip(213+arm_scale*lateral[i], arm_y(spine[i, :, 2])))
        if arc:
            radial = np.linalg.norm(ref[i, :, :2], axis=1)
            d.line(list(zip(213+arm_scale*radial, arm_y(ref[i, :, 2]))), fill=AMBER, width=13)
            d.line(list(map(tuple, theory[:i+1])), fill=AMBER, width=6)
        d.line(pts, fill="#7f9bb5", width=9)
        for k, pt in enumerate(pts):
            dot(d, pt, 7, TEAL if k == modules else TEXT)
        d.line(list(map(tuple, coords[:i+1])), fill=TEAL, width=3)
        if arc:
            dot(d, theory[i], 9, AMBER)
            text(d, 417, 641, f"Azimut {direction[i]:5.1f}°    ·    Fehler {error[i]:.3f} mm", 16, TEXT, True)
        else:
            text(d, 417, 641, f"X {tip[i,0]:+.1f} mm    ·    Z {tip[i,2]:.1f} mm", 16, TEXT, True)
        dot(d, coords[i], 6, TEAL)
        for j, color in enumerate(COLORS):
            y = 194+j*51
            text(d, 902, y, f"M{j+1} {('+X','+Y','−X','−Y')[j]}", 15, color, True)
            d.rounded_rectangle((970, y-6, 1154, y+6), 5, fill=GRID)
            if u[i, j] > 0:
                d.rounded_rectangle((970, y-6, 970+184*min(u[i,j]/torque_limit, 1), y+6), 5, fill=color)
            text(d, 1227, y, f"{u[i,j]:.2f}", 18, TEXT, True, "rm")
        chart(d, 940, 446, 279, 93, series[:, None], chart_max, i, [AMBER if arc else TEAL])
        text(d, 901, 579, f"Simulationszeit   {i*dt:05.2f} / {(len(u)-1)*dt:.2f} s", 16, TEXT)
        text(d, 901, 620, f"Tempo  {speed:g}×     ·     Physikschritt {physics_dt*1e6:g} µs", 16, MUTED)
        d.rounded_rectangle((32, 683, 1248, 690), 3, fill=GRID)
        d.rounded_rectangle((32, 683, 32+1216*i/max(1, len(u)-1), 690), 3, fill=TEAL)
        yield np.asarray(frame)


def output_path(folder, name):
    path = folder / f"{name}.mp4"
    index = 2
    while path.exists():
        path = folder / f"{name}-{index}.mp4"
        index += 1
    return path


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, help="Workspace or recording directory; defaults to the last workspace.")
    parser.add_argument("--out", type=Path, default=Path("logs/conti/videos"),
                        help="Separate output directory (existing video names get a numeric suffix).")
    parser.add_argument("--speed", type=float, default=.5)
    args = parser.parse_args()
    if not 0 < args.speed <= 10:
        parser.error("Expected speed in (0, 10].")
    from robots.conti.sweep_view import recording
    try:
        folder = recording(args.folder)
    except (ValueError, OSError) as error:
        parser.error(str(error))
    args.out.mkdir(parents=True, exist_ok=True)
    for arc, name in [(True, "rotation"), (False, "preload")]:
        dest = output_path(args.out, name)
        print(f"[Video] {dest}", flush=True)
        with imageio.get_writer(dest, fps=30, codec="libx264", quality=8,
                                ffmpeg_params=["-threads", "3", "-movflags", "+faststart"]) as out:
            for frame in frames(folder, arc, args.speed, 30):
                out.append_data(frame)


if __name__ == "__main__":
    cli()
