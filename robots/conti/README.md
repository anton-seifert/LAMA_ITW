# Continuum robot: start here

Read `config.py` for the experiment settings, then `env.py` for the task.
`train.py` connects the environment to Stable-Baselines3, and `run.py` is the
small entry point. Shared checkpoint rendering is in `shared/render.py`.

From the repository root, with the dependencies installed:

```bash
WANDB_MODE=disabled python -m robots.conti.run
python -m robots.conti.testing --timestamp YOUR_RUN_TIMESTAMP
python -m shared.render conti --timestamp YOUR_RUN_TIMESTAMP
```

The first command trains, then evaluates the saved checkpoint on 500 fixed cases.
Use `python -m robots.conti.train` or `python -m robots.conti.run --skip-test`
for training only. This is not a quick smoke test.
Defaults use 26 training workers and 500,000 transitions per worker. Adjust
`PC`, `timesteps_per_env`, and the PPO rollout size before a small experiment.
Use `python -m unittest discover -s tests -v` for the existing short checks.

For an experiment configured in Python:

```python
from robots.conti.config import get_config
from robots.conti.run import main

config = get_config()
config["model_kwargs_PPO"]["learning_rate"] = 1e-4
main(config)
```

`get_config()` copies nested settings and creates a fresh run timestamp. Explicit
configuration dictionaries keep the timestamp you provide. `Settings` and its
flat key names remain available for older callers and experiment snapshots.

## Environment flow

`reset()` clears MuJoCo state, samples actuator controls, settles the robot, and
samples a target. `_settle_robot()` is shared by random starts and replay starts.
A reset advances physics while finding the initial pose; episode step counting
begins afterward.

`step()` applies one action, advances ten physics substeps, updates goal/progress
counters, and calculates the reward. Rendering is optional. Both continuum XMLs
use a 0.001-second timestep and `implicitfast`; the control period remains
0.01 seconds. The old 0.01-second physics step was unstable at full torque. 500 control steps
represent 5 seconds, excluding reset settling.

Observations keep the existing ordering and dtypes:

| Key | Default shape / dtype | Contents |
| --- | --- | --- |
| `agent` | 16 / float32 | Four actuator lengths, four actuator velocities, four actuator forces, four previous actions, in that order |
| `sensors` | 6 / float32 | TCP accelerometer XYZ, then gyro XYZ, in XML order |
| `target` | 3 / float64 | Target XYZ in world coordinates, metres |

With the pulley transmission, actuator length is signed motor-side radians
(`-tendon_length / radius`), velocity is radians/second, and actuator force is
ideal motor torque in N·m. These are simulated quantities, not calibrated
motor encoders or measured torque. Accelerometer values
are in metres/second² and gyro values in radians/second, in the TCP site's local
axes. Observations are read after the physics step, with that step's action as
the action history for the next policy decision. TCP position is simulator
truth used in rewards and diagnostics; it is not an actor observation.

Actions have four components in `[-1, 1]`. Controls are
`clip(action, 0, 1) * max_motor_torque_nm`: -1 and 0 release, +1 pulls at 4.6 N·m.
The 1 cm pulley radius gives `gear = -1 / 0.01 = -100`, so maximum ideal tendon
tension is `4.6 / 0.01 = 460 N`. The negative sign makes positive torque shorten
the tendon. This is a transmission scale in inverse metres, not a 100:1 gearbox.
Both XML variants enforce motor control and force limits of `[0, 4.6]`.
`max_motor_torque_nm` and `pulley_radius_m` override those defaults in the environment.
See the [MuJoCo transmission reference](https://mujoco.readthedocs.io/en/3.4.0/XMLreference.html#actuator-general-gear).

This changes physics and observation units; retrain continuum policies.
The model assumes an ideal pulley without motor speed limits, efficiency losses,
or spool inertia. Random starts use up to 25% of maximum torque per motor.

Reward keys are also preserved for compatibility. `energy`/`energy_reward`
refer to squared action changes, and `singularity_reward` penalizes squared
generalized velocity. `floor_distance` measures TCP clearance only.

Explicit starts currently use the persistent replay interface:

```python
env.set_reset_options({"start_torque": [1, 1, 1, 1], "target_pos": [0.3, 0.0, 0.3]})
env.reset(seed=42)
env.set_reset_options(None)  # Return to random starts.
```

`start_torque` now contains ideal motor torques in N·m. `reset(options=...)`
also accepts these values for one reset, overriding persistent replay defaults.
Inputs are validated. Every reset clears diagnostics and rewards; returned
info dictionaries are independent snapshots, including terminal info.

## Training and outputs

The training flow is: validate the environment → create evaluation/training
workers → build callbacks and the PPO/SAC model → learn → upload artifacts →
close resources. Cleanup also runs if validation or training fails.

Training environments use the configured seed; evaluation environments use
`1111`. The algorithm uses the configured `seed` unless its hyperparameters override it.
`eval_freq` counts vector steps, so total transitions between evaluations are
`eval_freq * training_workers`. `n_eval_episodes` is the total across evaluation
workers. Normalization is frozen during evaluation and synchronized by the
SB3 evaluation callback. Early stopping remains 20 evaluations without
improvement, after at least 5 evaluations.

All new continuum outputs resolve from the repository, independently of cwd:

```text
robots/conti/
  models/PPO/<TIMESTAMP>/         best_model.zip, vec_normalize.pkl,
                                 config.pkl, config.json, robot.xml, manifest.json
  monitor_logs/PPO/<TIMESTAMP>/   train/ and check/
  tensorboard/PPO/<TIMESTAMP>/
  wandb/PPO/<TIMESTAMP>/
  evaluations/PPO/<TIMESTAMP>/    validation/ and test-<UTC timestamp>/
  videos/PPO/<TIMESTAMP>/
  render_infos/PPO/<TIMESTAMP>/
```

SAC uses equivalent `SAC` folders. `output_root` can redirect these outputs.
Existing output folders are preserved. Reusing an existing checkpoint timestamp
fails instead of overwriting it. A budget shorter than the first validation
callback saves the final policy and normalization as the checkpoint pair.
The manifest records dependency versions, seeds, code revision and dirty-tree
status; it does not archive uncommitted source changes. W&B can be disabled or
put in offline mode through `WANDB_MODE`.

## Fixed 500-case evaluation

`test_cases.json` contains 500 fixed start-torque/target pairs from seed 20260911.
Targets are TCP poses reached in simulation inside the training spherical sector
(radius 0.2–0.55 m, polar angle 0.07–π/2). Goal-generation torques use log-spaced
effort to cover less folded poses. Starts use the training reset torque range.
The suite excludes colliding or unstable samples and starts already near the goal.
An observed target pose does not prove static hold feasibility or a collision-free
path from every start. This benchmark samples a reachable subset, with a different
target density from training; it is not a complete workspace/reachability test.

```bash
python -m robots.conti.testing --timestamp YOUR_RUN_TIMESTAMP
python -m robots.conti.testing --algo SAC --timestamp YOUR_RUN_TIMESTAMP
python -m robots.conti.testing --model robots/conti/models/PPO/YOUR_RUN_TIMESTAMP/best_model.zip --limit 5
python -m robots.conti.testing --timestamp YOUR_RUN_TIMESTAMP --replay-case 42
python -m robots.conti.test_set --output /tmp/new-conti-cases.json --count 500 --seed 20260912
```

Evaluation loads the checkpoint's saved settings and XML, requires its matching
normalization, freezes statistics, and runs deterministic actions. Load only
trusted checkpoint files. The benchmark's physics fingerprint must match; use
a separate suite when changing physics. Training and validation never use these cases.

Each report saves `episodes.csv`, `summary.json`, `cases.json`, and `failures.json`.
Metrics include success, floor collision, raw return, final/mean/RMS target error,
first entry, longest uninterrupted hold, mean squared motor torque (N²·m², not
energy), action changes, timeout and stalled episodes. Success requires the
configured target hold and no floor collision. The existing hold boundary is
`duration_in_target` elapsed control intervals after first entry (51 in-range
observations for the default 50 intervals).

500 fixed cases are useful for repeatable policy comparisons: at a 50% success
rate the reported 95% Wilson interval is approximately ±4.4 percentage points,
under a binomial sampling interpretation. Compare several training seeds and keep
this set out of tuning/checkpoint selection. Repeated optimization against it
turns it into validation; reserve a fresh final set for the final comparison.
The suite is a simulation benchmark, not a hardware qualification test.

## XML assets

- `assets/continuum_parametric.xml`: generated five-segment model with distributed bending and compression. Edit `segment_parameters.json` and run `python -m robots.conti.model_generator --parameters robots/conti/segment_parameters.json --output assets/continuum_parametric.xml`. See [the parameter and calibration guide](parametric_model.md) for units, numerical extension limits, and validation. This model is opt-in and uses a 10 µs physics timestep.
- `assets/continuums_robot.xml`: nominal six-ball-joint, four-tendon robot used by the default config. `nq=24`, `nv=18`, `nu=4`.
- `assets/continuums_robot_spring.xml`: experimental variant with additional axial slide joints for compression. It is not selected by default.
- `assets/joint_feder_test.xml`: isolated sliding-joint spring experiment, not a complete training environment.

Geometry and sensor ordering are preserved. Both variants now use the pulley
transmission, torque limits and smaller physics timestep. The shared renderer
supports both variants and loads saved continuum configuration/XML snapshots.

## Behavior follow-ups

- Training still samples geometric targets without proving reachability; rejection sampling is now bounded.
- Calibrate actuator and sensor behavior before hardware transfer, including sustainable versus peak torque.
- Add held-out robustness distributions (payload, friction, noise and delay) alongside this nominal benchmark.
