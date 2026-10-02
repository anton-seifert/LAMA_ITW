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

Continuum outputs use robots/conti/<category>/<algorithm>/<timestamp>/.
The continuum runner trains then evaluates test_cases.json (500 fixed cases);
train.py runs training only. Keep this benchmark out of training and validation.
Continuum actuators use 4.6 N m maximum torque and a 0.01 m ideal pulley radius
(gear=-100, pulling only), with 0.001 s implicitfast physics and 0.01 s control.
New checkpoints include configuration, XML and version/seed manifests; old
continuum policies need their original physics and observation units.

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
