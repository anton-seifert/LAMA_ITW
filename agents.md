# Repository context

LAMA_ITW explores reinforcement learning for 2DOF and 3DOF rigid arms
and a tendon-driven continuum robot.

The priority is reliable Conti sim-to-real transfer. Rigid arms are
maintained experimental baselines.

The stack is Python, Gymnasium, MuJoCo, Stable-Baselines3, and PyTorch.
PPO is the baseline algorithm. Existing experiments also expose SAC.

All three pipelines are integrated under robots/dof2, robots/dof3, and
robots/conti. Shared rendering and utilities are in shared/. Check the
actual branch and working tree before working. Hardware design context
is in Continum-Robot-Info.

Start with robots/conti/README.md for the continuum pipeline, current
observation/action contracts, and behavior follow-ups. Keep fixes to the
remaining RL/API issues separate from structural cleanup.

Conti terminal commands are editable-install entry points in pyproject.toml.
Keep score and the watched suites on the same evaluator. The diagnostic
shortcuts use the saved checkpoint for target generation. Session choices
are local to logs/conti/.shortcuts/. Leave the shell builtin test intact.
Use model for policy-free inspection. Keep model 1 (arm) and model 2
(local config) stable. Inspecting a run must not change rr. Keep the
conti-view flags for existing scripts. Keep the SB3 monitor CSVs
intact. robots.conti.monitor derives check.txt and train.txt from them and
validation/evaluations.npz. Timeline rewards include the raw per-step
contributions and undiscounted return with a zero row for the reset.

Continuum outputs use logs/conti/<timestamp>/{checkpoint,results,tracking}/.
Initialize ignored config.py with python -m robots.conti.settings. Keep
config_template.py and config_baseline.py separate. Tests use the baseline.
The runner trains then evaluates test_cases_v2.json (500 fixed cases).
Keep these cases out of training and validation. test_cases.json is the
legacy suite. Use --smoke for a short baseline run or --skip-test for training.
The nominal model uses 1 ms implicitfast physics and 10 ms control. Map each
action in [-1, 1] linearly to [0, 0.1] N m (provisional), with a separate
4.6 N m actuator ceiling and 10 mm pulley (gear=-100, pulling only).
The nominal and spring viewer sliders use the baseline operating limit.
New suites match the effective XML checksum after transmission overrides.
Keep diagnostic cases 17/18 on the same 3D ray within each model. Their
goal regions overlap. Compare signed radial error alongside success.
Monitor TCP and per-DOF velocities for 100 ms before accepting a reset.
Use runtime.make_envs for train, validation, evaluation and replay. Only
training updates normalization. Load saved checkpoints with matching config,
XML and statistics. New pairs include checksums. Legacy snapshots retain
their physics, observation layout, reset and action conventions.
Keep GUI changes isolated from the policy. The native replay viewer receives
a one-way copy of the running physics state. Configure GLFW before importing
MuJoCo in the viewer CLIs.
Baseline inputs are 12 motor values, 6 local TCP IMU channels, and world
target XYZ. The dual-IMU experiment requires a second instrumented XML site.

# Working practices

- Read the robot's environment, XML, config, and evaluation code together.
- Keep robot pipelines independent; check duplicated helpers when fixing
  a defect that may affect multiple robots.
- Separate structural refactoring from changes to RL behavior.
- Resolve assets relative to source files, not the working directory.
- Do not select robot behavior through literal asset-path comparisons.
- Preserve baseline checkpoints and their exact configurations.
- Report what was inspected, executed, and left unverified.

# Environment and RL contracts

- Document observation order, dimensions, dtype, units, coordinate frames,
  sensor sources, and timing.
- Keep simulator-only truth out of deployable actor observations.
  Simulator truth may be used for rewards and diagnostics.
- Document action units, scaling, sign, saturation, and transmission.
  Tendon actuator force is not automatically motor torque.
- Treat nq, nv, and nu separately. Ball-joint quaternions are not
  independent hinge angles.
- Fully reset simulator state, counters, action history, and episode info.
- Support deterministic reset seeds and explicit reset options.
- Return independent info snapshots, including terminal diagnostics.
- Keep rewards and observations finite, including at zero target error.
- Distinguish successful termination, failures, and time-limit truncation.
- Define success using sustained task achievement and explicit failure
  exclusion. Log each reward component.
- Label action smoothness, effort, velocity, and energy accurately.
- Bound rejection sampling and document target reachability assumptions.
- Record physics timestep, control period, and episode duration.

# Training and evaluation

- Seed the algorithm, environments, and experiment samplers.
- State whether budgets and callback intervals count transitions,
  vector steps, episodes, or optimizer updates.
- Keep training, validation, and held-out test scenarios separate.
- Count vectorized evaluation episodes correctly across workers.
- Report success, collision rate, tracking error, settling/hold behavior,
  and effort alongside return.
- Compare RL changes across multiple seeds and fixed scenario sets.
- Save policy, normalization statistics, resolved configuration, model
  identity, dependency versions, seed, and code revision together.
- Freeze normalization updates during evaluation.
- Fail clearly if a normalized policy lacks its matching statistics.
- Make tracking optional and ensure offline smoke runs work.
- Run short checks before long training; do not equate successful
  execution or an attractive video with improved policy quality.

# Sim-to-real

- The opt-in parametric continuum model is generated by `robots/conti/model_generator.py`
  from `robots/conti/segment_parameters.json`; see `robots/conti/parametric_model.md`.
  Do not hand-edit `assets/continuum_parametric.xml`. Parameters describe whole
  physical segments; stiffness and damping scale with discretization count.
  The generated model uses 5 µs physics and 0.6 mm axial margin per segment.
  Its 45° threshold is a soft per-module penalty. Keep axial stops independent
  from bending. Run `tests/test_conti_model_generator.py` after changes.
  Axial stiffness, damping, travel stops, and per-segment interpretation of the
  Info repo's bending stiffness still require physical calibration.
  The original parameter set tips under small disturbances. Keep the uncalibrated
  segment_parameters_upright_trial.json separate. Use robots.conti.check_starts
  to measure settling and drift without a policy before changing physics.
- Calibrate nominal physics before expanding randomization.
- Version randomization distributions and their measurement basis.
- Model relevant sensor noise, bias, delay, actuator response, tendon
  slack/compliance, and payload variation.
- Verify actuator direction and limits before learned control.
- Keep physical limits, watchdogs, fault handling, and emergency stopping
  independent of the policy and reward.
- Do not infer hardware readiness from simulation performance.

# Validation

Before accepting behavior changes, check:
- Gymnasium API and observation/action contracts.
- Deterministic resets and finite rollouts.
- Action endpoints, units, and saturation.
- Success, failure, hold duration, and timeout boundaries.
- Checkpoint and normalization reload equivalence.
- Fixed-scenario and robustness regressions.

Update this document when repository structure or contracts change.
