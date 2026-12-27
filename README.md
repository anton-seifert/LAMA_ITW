# LAMA_ITW

Robotics with reinforcement learning in MuJoCo: 2DOF, 3DOF, and an experimental continuum robot.

## [Conti shortcuts](robots/conti/README.md#shortcuts)

Activate the project environment with `source .venv/bin/activate`. For an
existing installation, run `python -m pip install -e .` once from this directory.

| Command | Action |
| --- | --- |
| `model` · `model 1` · `model run` | Choose a model, inspect the parametric arm or view the selected run without a policy |
| `rr` · `rr TIMESTAMP` | Select the latest complete checkpoint or a specific run |
| `speed 05` · `speed 1` | Set half speed or real time for this terminal |
| `diagnostics` · `diagnostics 05` | Watch all 20 diagnostic cases in one viewer |
| `dia 12` · `dia 12 05` | Open the interactive timeline for diagnostic case 12 |
| `score` | Run the final 500 cases without a viewer |
| `tests` · `tests 05` | Watch the final 500 cases and save a report |
| `train` · `train --smoke` | Start training with W&B and final evaluation, or run a short offline check |

A trailing speed applies once. `05` means 0.5× and `025` means 0.25×.

## Setup

Use Python 3.12. Run the commands below from the repository root.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

For a CPU-only installation:

```bash
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements_only_cpu.txt
```

Training uses Weights & Biases. Configure your account for tracking, or set
`WANDB_MODE=disabled` to run without uploading a training run.

## Conti quick checks

From the repository root, check nine starts with constant motor torques,
then run two short PPO rollouts and reload the checkpoint. These commands
leave W&B and the final 500-case evaluation off.

```bash
source .venv/bin/activate
python -m robots.conti.settings
python -m robots.conti.check_starts
python -m robots.conti.run --smoke
```

[Start poses, XML and regression tests](robots/conti/README.md#startposen-und-tests) ·
[Watch test cases at a chosen speed](robots/conti/README.md#tests-im-viewer) ·
[Training with W&B](robots/conti/README.md#training-mit-wb-und-abschlusstest) ·
[Handover](docs/experiments/conti-uebergabe-2026-12-24.md)

## Robot packages

```text
robots/
    dof2/       config.py, env.py, train.py, run.py
    dof3/       config.py, env.py, train.py, run.py, testing.py, test_set.py, tune.py
    conti/      settings.py, config_template.py, config_baseline.py, env.py, runtime.py, run.py
shared/
    render.py   rendering for all three robots
    utils.py    normalization callback, evaluation metrics, reward plotting
    paths.py    repository-relative asset resolution
    models.py   policy and matching normalization paths
    viewer.py   graphical display and GLFW setup
assets/         MuJoCo XML models, including continuum experiments
Media&Models/   archived trained models, their configs/normalization, and videos
tests/         package and pipeline smoke tests
```

The rigid arms use a tracked `config.py`. For Conti, run
`python -m robots.conti.settings` to initialize a local, ignored `config.py`
from the template. Back it up before switching to or from older branches that
track the same file. See [Conti quickstart](robots/conti/README.md) for the
versioned baseline, simulation limits and a short offline smoke run.

The old `envs/`, `train/`, `testing/`, and `configurations/` modules have moved into
these packages. For example, `envs.DOF3_env` is now `robots.dof3.env`, and
`testing.testing3DOF` is now `robots.dof3.testing`. Local configs from an older
checkout should be copied into the corresponding robot's `config.py` before
removing the old local files. Archived model configs remain alongside their models.

## Training and evaluation

```bash
python -m robots.dof2.run
python -m robots.dof3.run
python -m robots.conti.run
```

The 2DOF runner trains and renders. The 3DOF runner trains, evaluates against its
approximately 500 saved start configurations, and renders. Continuum trains,
then evaluates on its own 500 fixed cases. Use `--skip-test` on the continuum
runner to skip evaluation, or use
`python -m robots.<robot>.train` to run only that robot's training stage.

Training creates vectorized environments, saves the best model together with
its `VecNormalize` statistics, and uses evaluation callbacks and early stopping.
Continuum outputs live under `logs/conti/<TIMESTAMP>/`. The `checkpoint/`,
`tracking/` and `results/` folders stay together regardless of working directory.
The rigid-arm pipelines retain their existing root output paths.
XML asset paths are resolved relative to the repository even when the process
starts elsewhere.

```bash
python -m robots.dof3.testing --timestamp YOUR_RUN_TIMESTAMP --no-replay
python -m robots.dof3.testing --model "Media&Models/3DOF/Model/best_model.zip" --no-replay
python -m robots.dof3.tune
python -m robots.conti.testing --timestamp YOUR_RUN_TIMESTAMP
```

Omit `--no-replay` to be prompted to replay failed evaluations. Optuna stores its
study in `optuna_tune.db`. If installed separately, `optuna-dashboard
sqlite:///optuna_tune.db` opens the dashboard.

## Rendering saved policies

```bash
python -m shared.render dof2 --model "Media&Models/2DOF/Model/best_model.zip"
python -m shared.render dof3 --timestamp YOUR_RUN_TIMESTAMP --mode video
python -m shared.render conti --timestamp YOUR_RUN_TIMESTAMP
python -m mujoco.viewer --mjcf=assets/continuums_robot.xml
```

An explicit policy ZIP loads `vec_normalize.pkl` from the same directory. A
timestamp resolves both files under
`models/<ALGO>_training/best_models/best_model_<TIMESTAMP>/`. Model directories
no longer need to be recreated just to render an archived policy.
Continuum timestamps resolve to `logs/conti/<TIMESTAMP>/checkpoint/`
with a fallback to `robots/conti/models/<ALGO>/<TIMESTAMP>/` for older runs.

The continuum renderer requires the saved `config.pkl`, `robot.xml` and
`vec_normalize.pkl`. Other command-line rendering uses the robot's current config. For reproduction of
an archived experiment, load its adjacent configuration snapshot explicitly:

```python
import runpy
from shared.render import render

config = runpy.run_path("Media&Models/3DOF/Model/config_3DOF.py")["Settings"]
render(config=config, trained_model_path="Media&Models/3DOF/Model/best_model.zip")
```

Each robot keeps its own observation/action format and reward behavior. Existing
models require the corresponding environment and matching normalization data.
The continuum environment uses actuator measurements and has different
observations from 3DOF.

## Verification

```bash
python -m unittest discover -s tests -v
```

The tests check all robot environments, config and XML loading from another
working directory, module entry points, spawned environment processes, archived model loading,
saved 3DOF evaluation, and short PPO
training/checkpoint round trips for each robot. The training tests use one
in-process environment and replace W&B calls; renderer tests replace the GUI,
plotting, and delays while exercising policy loading and rollout logic.

# Results:
## 2DOF:
https://github.com/user-attachments/assets/a6fa7798-8fcc-4f1a-b95a-a6b7a500cf3e

## 3DOF:
https://github.com/user-attachments/assets/b82c641a-1b1a-471a-a547-05567a681654

## Continuums:
https://github.com/user-attachments/assets/5c74fa2f-3a0a-4862-86f0-3aa226b92965



