"""Publish the simulator used for a run and keep validation separate from testing."""

import hashlib
import json
from pathlib import Path
import warnings
import xml.etree.ElementTree as ET

import mujoco
from stable_baselines3.common.callbacks import EvalCallback
import wandb

from robots.conti.monitor import write_tables


def wandb_config(config):
    """Keep the split identity while excluding large coordinate payloads."""
    result = {key: value for key, value in config.items()
              if key not in ("training_voxels", "voxel_starts")}
    if "training_voxels" in config:
        result["training_voxel_count"] = len(config["training_voxels"])
    if "voxel_starts" in config:
        result["voxel_start_count"] = len(config["voxel_starts"])
    return result


def _robot_parameters(snapshot: Path, config: dict):
    xml = snapshot.read_bytes()
    root = ET.fromstring(xml)
    model = mujoco.MjModel.from_xml_path(str(snapshot))
    custom = {item.get("name"): item.get("data") for item in root.findall("custom/text")}
    if "parameters_json" in custom:
        # A generated segment can span many hinges and slides. Use its series stiffness.
        segments = json.loads(custom["parameters_json"])
        calibration = custom.get("calibration", "Generator inputs, calibration unspecified.")
    else:
        # Only the moving links belong to the arm. The target marker and base have mass too.
        slide = model.jnt_type == mujoco.mjtJoint.mjJNT_SLIDE
        segments = {
            "masses_kg": model.body_mass[model.body_dofnum > 0].tolist(),
            "bending_stiffness_nm_per_rad": model.jnt_stiffness[~slide].tolist(),
            "axial_stiffness_n_per_m": model.jnt_stiffness[slide].tolist(),
        }
        calibration = "MuJoCo moving-body masses and joint stiffnesses from XML, not hardware measurements."

    return {
        "model": root.get("model", "conti"),
        "xml_sha256": hashlib.sha256(xml).hexdigest(),
        "timestep_s": model.opt.timestep,
        "calibration": calibration,
        "segments": segments,
        # Generator inputs can predate the run's transmission overrides.
        "transmission": {
            "max_motor_torque_nm": config.get("max_motor_torque_nm", float(model.actuator_forcerange[0, 1])),
            "max_control_torque_nm": config.get("max_control_torque_nm", float(model.actuator_ctrlrange[0, 1])),
            "pulley_radius_m": config.get("pulley_radius_m", -1.0 / float(model.actuator_gear[0, 0])),
        },
    }


def publish_robot(run, checkpoint_dir: Path, config: dict, config_file: Path | None = None):
    """Persist the local snapshot first. Online runs must confirm upload before learning."""
    params = _robot_parameters(checkpoint_dir / "robot.xml", config)
    (checkpoint_dir / "parameters.json").write_text(json.dumps(params, indent=2, allow_nan=False) + "\n")
    if run is None or run.disabled:
        return

    if config_file is None:
        config_file = checkpoint_dir / "wandb-config.json"
        config_file.write_text(json.dumps(wandb_config(config), indent=2, default=repr) + "\n")
    columns = {f"robot_{key}": params[key] for key in ("model", "xml_sha256", "calibration")}
    for key in ("masses_kg", "bending_stiffness_nm_per_rad", "axial_stiffness_n_per_m"):
        columns[f"robot_{key}"] = params["segments"][key]
    for key in ("workspace_id", "workspace_split_id", "voxel_algorithm_version", "voxel_sweep_version",
                "training_voxel_count", "voxel_edge_m", "voxel_radius_m", "workspace_seed"):
        if key in config:
            columns[key] = config[key]
    if "training_voxels" in config:
        columns["training_voxel_count"] = len(config["training_voxels"])
    artifact = wandb.Artifact("conti-robot", type="robot", metadata=columns.copy())
    for filename in ("robot.xml", "parameters.json", "manifest.json"):
        artifact.add_file(str(checkpoint_dir / filename), name=filename)
    artifact.add_file(str(config_file), name="config.json")
    logged = run.log_artifact(artifact)
    if not run.offline:
        logged.wait()
        columns["robot_artifact_version"] = logged.version
    run.config.update(columns)


def log_test_summary(run, summary):
    """Only complete benchmark runs populate the comparison columns."""
    if run is None or run.disabled:
        return
    prefix = "test" if summary["benchmark_complete"] else "partial_test"
    keys = ("cases", "successes", "success_rate", "suite_version", "suite_sha256", "reset_failures")
    metrics = {f"{prefix}/{key}": summary[key] for key in keys}
    for group, values in summary.get("sampling_groups", {}).items():
        metrics.update({f"{prefix}/{group}/{key}": value for key, value in values.items()})
    run.summary.update(metrics)


class ValidationCallback(EvalCallback):
    """Reuse SB3's terminal success flags across all validation workers."""

    def __init__(self, *args, run=None, fixed_seed=None, monitor_run=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.run = run
        self.fixed_seed = fixed_seed
        self.monitor_run = monitor_run
        if run is not None and not run.disabled:
            run.define_metric("validation/success_rate", step_metric="validation/transitions")

    def _refresh_tables(self):
        if self.monitor_run is not None:
            try:
                write_tables(self.monitor_run)
            except Exception as error:
                # A damaged monitor or unreadable report must not stop training.
                warnings.warn(f"Could not format Conti monitors: {error}")

    def _on_training_end(self):
        super()._on_training_end()
        self._refresh_tables()  # Include episodes completed after the last validation.

    def _on_step(self):
        evaluating = self.eval_freq > 0 and self.n_calls % self.eval_freq == 0
        if evaluating and self.fixed_seed is not None:
            self.eval_env.seed(self.fixed_seed)
        keep_training = super()._on_step()
        if evaluating:
            successes = self._is_success_buffer
            if len(successes) != self.n_eval_episodes:
                raise RuntimeError(f"Expected {self.n_eval_episodes} validation is_success flags, got {len(successes)}.")
            if self.run is not None and not self.run.disabled:
                self.run.log({
                    "validation/success_rate": float(sum(successes) / len(successes)),
                    "validation/transitions": self.num_timesteps,
                })
            self._refresh_tables()
        return keep_training
