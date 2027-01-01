import numpy as np
import pytest

from robots.conti.sweep_model import SweepModel


@pytest.mark.parametrize(("variant", "modules", "length"), [
    ("four-local-axial", 4, .4),
    ("five-v35", 5, .5),
])
def test_sweep_model_replays_integration_checkpoint(variant, modules, length):
    simulation = SweepModel(variant)
    assert simulation.length_m == pytest.approx(length)
    assert simulation.control_steps * simulation.dt == pytest.approx(.01)
    assert simulation.sample().module_bend_deg.shape == (modules,)

    simulation.data.ctrl[:] = .02
    for _ in range(10):
        simulation.advance()
    checkpoint = simulation.checkpoint()
    simulation.advance()
    expected = simulation.sample()

    simulation.restore(checkpoint)
    simulation.advance()
    actual = simulation.sample()
    assert actual.finite
    np.testing.assert_array_equal(actual.tcp_m, expected.tcp_m)
    np.testing.assert_array_equal(actual.module_bend_deg, expected.module_bend_deg)


@pytest.mark.parametrize("variant", ["four-local-axial", "five-v35"])
def test_compiled_block_matches_every_python_sample(variant, tmp_path):
    from robots.conti.sweep_blocks import SweepBlocks, build_kernel

    simulation = SweepModel(variant)
    command = np.array([.02, .01, 0, 0])
    blocks = SweepBlocks(simulation, build_kernel(tmp_path))
    simulation.data.ctrl[:] = command
    for _ in range(2500):
        simulation.advance()
    state = simulation.checkpoint()
    expected = []
    for _ in range(simulation.control_steps):
        simulation.advance()
        expected.append(simulation.sample())

    simulation.restore(state)
    xyz, bends, flags = blocks.advance(command, simulation.control_steps)
    np.testing.assert_array_equal(xyz, [sample.tcp_m for sample in expected])
    np.testing.assert_array_equal(bends, [sample.module_bend_deg for sample in expected])
    assert not flags.any()


def test_calibration_height_and_selected_sweep_height_use_separate_contracts(tmp_path):
    from robots.conti.sweep_blocks import SweepBlocks, build_kernel
    from robots.conti.sweep_trace import _check_block

    simulation = SweepModel("four-local-axial")
    blocks = SweepBlocks(simulation, build_kernel(tmp_path))
    result = blocks.calibrate_load([.10859375, 0, 0, 0])
    assert result["passed"]
    assert result["minimum_mm"] < 2
    assert result["peak_angle_sum_deg"] < 180

    xyz = np.array([[0, 0, .002]])
    angles = np.array([[45.0, 45, 45, 44]])
    flags = np.zeros(1, dtype=np.uint8)
    assert _check_block(xyz, angles, flags)
    xyz[0, 2] = .00199
    assert not _check_block(xyz, angles, flags)
    xyz[0, 2] = .002
    angles[0, -1] = 45
    assert not _check_block(xyz, angles, flags)


def test_pulse_prefix_reuse_matches_independent_continuation(tmp_path):
    from robots.conti.sweep_blocks import SweepBlocks, build_kernel
    from robots.conti.sweep_search import Pulse, Search
    from robots.conti.sweep_trace import SweepTrace

    simulation = SweepModel("five-v35")
    kernel = build_kernel(tmp_path)
    sample = simulation.sample()
    commands = np.empty((0, simulation.model.nu))
    trace = SweepTrace(sample.tcp_m[None], sample.module_bend_deg[None],
                       commands, simulation.checkpoint()[None], commands)
    search = Search(simulation, SweepBlocks(simulation, kernel), trace, None, None)
    pulse = Pulse(0, (.02, 0, 0, 0), 40, (.01, .01, .01, .01), 60)
    assert search.replay(pulse, .01).valid
    steps_before = search.physics_steps
    reused = search.replay(pulse, .02)
    assert search.physics_steps - steps_before == 200
    independent = search.replay(pulse, .02, independent=True)
    assert reused.valid and independent.valid
    np.testing.assert_array_equal(reused.tcp_m, independent.tcp_m)
    np.testing.assert_array_equal(reused.angles_deg, independent.angles_deg)


def test_area_selects_complementary_lanes_using_exact_raster_union():
    from robots.conti.sweep_area import select_verified
    from robots.conti.sweep_search import Candidate, Pulse

    def candidate(*radii):
        return Candidate(Pulse(0, (), 0, ()), np.array([[r, 0, .003] for r in radii]),
                         np.empty((len(radii), 0)), True)

    overlapping = candidate(.015, .025)
    complement = candidate(.035)
    selected = select_verified(frozenset(), {
        "first": [overlapping, complement],
        "second": [overlapping],
    })
    assert selected["first"] is complement
    assert selected["second"] is overlapping
