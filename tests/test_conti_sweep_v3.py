import numpy as np

from robots.conti import sweep_v3


def _trace(folder, name, tcp, dt=0.1):
    np.savez_compressed(folder / f"{name}.npz", tcp=np.asarray(tcp, dtype=np.float32),
                        physics_dt=np.float64(dt), ctrl=np.zeros((1, 4), dtype=np.float32))


def test_dense_reference_has_19_planes_and_plane_commands_are_bounded():
    angles = sweep_v3.dense_angles()
    assert len(angles) == 19
    assert angles[0] == 0
    assert angles[-1] == 45
    values = sweep_v3.plane_commands(22.5, 0.2)
    assert values.ndim == 2 and values.shape[1] == 4
    assert values.min() >= 0
    assert values.max() <= 0.2
    assert len(values) > len(sweep_v3.plane_commands(22.5, 0.2, reduced=True))


def test_dynamic_mix4_scaling_only_changes_motor_four_after_step_1970():
    baseline = sweep_v3.dynamic_commands(0.2)
    scaled = sweep_v3.dynamic_commands(0.2, scale_m4=0.6)
    assert baseline.shape == (3645, 4)
    np.testing.assert_array_equal(baseline[:1970], scaled[:1970])
    np.testing.assert_array_equal(baseline[1970:, :3], scaled[1970:, :3])
    np.testing.assert_allclose(scaled[1970:, 3], baseline[1970:, 3] * 0.6)


def test_full_plan_includes_dense_planes_independent_directions_and_mix4_changes():
    jobs = sweep_v3.trace_jobs(0.2)
    names = {name for name, _, _ in jobs}
    assert len(jobs) == 33
    assert {f"plane_{angle:g}" for angle in sweep_v3.dense_angles()} <= names
    assert {f"control_{angle}" for angle in (90, 135, 180, 225, 270, 315)} <= names
    assert {"mix4", "mix4_m4_95", "mix4_m4_90", "mix4_m4_80", "mix4_m4_60",
            "mix4_rot90", "mix4_rot180", "mix4_rot270"} <= names


def test_cells_clip_the_spherical_endpoint_and_drop_lower_half():
    points = np.array([[0.5, 0.0, 0.0], [0.0, 0.0, -0.02], [0.0, 0.0, 0.1],
                       [0.5, 0.01, 0.0]])
    cells = set(map(tuple, sweep_v3.cells_from_points(points, 0.01, 0.5).tolist()))
    assert (49, 0, 0) in cells
    assert (0, 0, 10) in cells
    assert (0, 0, -2) not in cells
    assert len(cells) == 2


def test_fold_and_rotation_preserve_height_and_apply_expected_azimuth():
    point = np.array([[0.2, 0.0, 0.1]])
    source_angle, folded = sweep_v3._fold_for_symmetry(point, 90)
    rotated = sweep_v3._rotate_points(point, 90)
    assert source_angle == 0
    np.testing.assert_allclose(folded, rotated, atol=1e-12)
    assert folded[0, 2] == point[0, 2]
    np.testing.assert_allclose(folded[0, :2], [0.0, 0.2], atol=1e-12)


def test_four_cut_interpolation_uses_measured_endpoints_and_midpoint(tmp_path):
    for angle, value in ((0, 0.0), (15, 15.0), (30, 30.0), (45, 45.0)):
        _trace(tmp_path, f"plane_{angle}", [[value, 0.0, 0.1], [value, 0.01, 0.1]])
    np.testing.assert_allclose(sweep_v3._interpolated_trace(tmp_path, 15),
                               [[15.0, 0.0, 0.1], [15.0, 0.01, 0.1]])
    np.testing.assert_allclose(sweep_v3._interpolated_trace(tmp_path, 22.5),
                               [[22.5, 0.0, 0.1], [22.5, 0.01, 0.1]])


def test_dwell_uses_consecutive_samples_and_threshold(tmp_path):
    points = [[0.001, 0.001, 0.1]] * 3 + [[0.011, 0.001, 0.1]] + [[0.001, 0.001, 0.1]] * 2
    _trace(tmp_path, "plane_0", points, dt=0.05)
    durations, held = sweep_v3._dwell_metrics(tmp_path, ["plane_0"], 0.01, 0.5)
    assert np.isclose(durations[(0, 0, 10)], 0.15)
    assert np.isclose(durations[(1, 0, 10)], 0.05)
    assert held == {(0, 0, 10)}


def test_initial_tcp_sample_is_forwarded_before_analysis(tmp_path):
    (tmp_path / "robot.xml").write_text(
        '<mujoco><worldbody><body><site name="tcp" pos="0 0 0.1"/></body></worldbody></mujoco>')
    _trace(tmp_path, "plane_0", [[0.0, 0.0, 0.0], [0.0, 0.0, 0.1]])
    manifest = {"traces": [{"file": "plane_0.npz"}]}
    sweep_v3._repair_initial_samples(tmp_path, manifest)
    with np.load(tmp_path / "plane_0.npz") as trace:
        np.testing.assert_allclose(trace["tcp"][0], [0.0, 0.0, 0.1])
    assert manifest["initial_sample_corrected"] is True


def test_hull_fills_radial_gap_as_unverified_cells():
    n_z = 50
    bounds = (np.full(144 * n_z, np.inf), np.full(144 * n_z, -np.inf))
    points = np.array([[0.101, 0.001, 0.101], [0.151, 0.001, 0.101]])
    sweep_v3._hull_accumulate(bounds, points, 0.01, 0.5)
    cells = sweep_v3._fill_hull(bounds, 0.01, 0.5)
    assert len(cells) >= 3
    assert all(cell[2] == 10 for cell in cells)

