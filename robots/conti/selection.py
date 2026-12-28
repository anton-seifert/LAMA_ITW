"""Success-first selection for the voxel arm. No held-out test data is read here."""
from pathlib import Path
import json
import shutil
import warnings

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import sync_envs_normalization

from robots.conti.monitor import write_tables
from robots.conti.runtime import load_checkpoint_config, open_policy, record_checkpoint
from robots.conti.testing import bending_counts, evaluate_case
from robots.conti.workspace_validation import cases


def rank(rows):
    """Success count first, then fewer reset failures, lower final error and fewer steps."""
    good = [r for r in rows if not r["reset_failure"]]
    return (sum(int(r["success"]) for r in rows), len(good),
            -sum(r["final_distance_m"] for r in good), -sum(r["steps"] for r in good))


def evaluate(policy, env, config, panel, phase):
    rows = []
    print(f"[{phase}] 0/{len(panel)} Episoden", flush=True)
    for i, case in enumerate(panel, 1):
        row = evaluate_case(policy, env, case, config)
        rows.append(row)
        if i % 10 == 0 or i == len(panel):
            print(f"[{phase}] {i}/{len(panel)} · {sum(r['success'] for r in rows)} Erfolge", flush=True)
    return rows


def promote(source, dest):
    """Publish a verified policy and its own normalizer, with checksums written last."""
    load_checkpoint_config(source / "best_model.zip")
    for filename in ("best_model.zip", "vec_normalize.pkl"):
        pending = dest / (filename + ".tmp")
        shutil.copyfile(source / filename, pending)
        pending.replace(dest / filename)
    record_checkpoint(dest)


class VoxelValidation(BaseCallback):
    def __init__(self, env, config, work, split, checkpoint, run):
        super().__init__()
        self.env, self.config, self.work, self.split, self.run = env, config, work, split, run
        self.checkpoint = Path(checkpoint)
        self.directory = self.checkpoint.parent / "tracking/validation"
        self.directory.mkdir(parents=True, exist_ok=True)
        self.fixed = cases(work, split, "fixed", 20, split["seed"] + 100)[:config["n_eval_episodes"] // 2]
        self.top = []
        self.history = dict(timesteps=[], results=[], ep_lengths=[], successes=[])
        if not run.disabled:
            for name in ("success_rate", "fixed_success_rate", "random_success_rate"):
                run.define_metric(f"validation/{name}", step_metric="validation/transitions")

    def refresh(self):
        try:
            write_tables(self.checkpoint.parent)
        except Exception as error:
            warnings.warn(f"Monitor tables: {error}")

    def save_candidate(self, score):
        if len(self.top) == 3 and score <= self.top[-1][0]:
            return
        dest = self.directory / f"step-{self.num_timesteps}" / "checkpoint"
        dest.mkdir(parents=True, exist_ok=False)
        for name in ("config.pkl", "config.json", "robot.xml", "manifest.json", "parameters.json"):
            shutil.copyfile(self.checkpoint / name, dest / name)
        self.model.save(dest / "best_model.zip")
        self.training_env.save(str(dest / "vec_normalize.pkl"))
        record_checkpoint(dest)
        self.top.append((score, self.num_timesteps, dest))
        self.top.sort(key=lambda t: t[0], reverse=True)
        if len(self.top) > 3:
            _, _, old = self.top.pop()
            # Only discard the two heavy artifacts created by this callback.
            for filename in ("best_model.zip", "vec_normalize.pkl", "checksums.json"):
                (old / filename).unlink()
        if self.top[0][2] == dest:
            promote(dest, self.checkpoint)
        print(f"[Top 3] Transitions {[step for _, step, _ in self.top]}", flush=True)

    def validate(self):
        sync_envs_normalization(self.training_env, self.env)
        n = len(self.history["timesteps"]) + 1
        moving = cases(self.work, self.split, "random", len(self.fixed), self.split["seed"] + n * 1000,
                       round_index=n - 1)
        fixed = evaluate(self.model, self.env, self.config, self.fixed, f"Eval {n} · fest")
        random = evaluate(self.model, self.env, self.config, moving, f"Eval {n} · wechselnd")
        rows = fixed + random
        rates = {name: rank(group)[0] / len(group) for name, group in (
            ("fixed_success_rate", fixed), ("random_success_rate", random), ("success_rate", rows))}
        print(f"[Eval {n} · {self.num_timesteps}] fest {rates['fixed_success_rate']:.1%} · "
              f"wechselnd {rates['random_success_rate']:.1%} · gesamt {rates['success_rate']:.1%}", flush=True)
        record = dict(transitions=self.num_timesteps, rates=rates,
                      workspace_id=self.work["workspace_id"], workspace_split_id=self.split["split_id"],
                      cases=self.fixed + moving, rows=rows)
        if counts := bending_counts(rows):
            record["bending"] = counts
        (self.directory / f"eval-{n:03}.json").write_text(json.dumps(record, indent=2, allow_nan=False))
        self.history["timesteps"].append(self.num_timesteps)
        self.history["results"].append([round(r.get("return", 0), 6) for r in rows])
        self.history["ep_lengths"].append([r["steps"] for r in rows])
        self.history["successes"].append([r["success"] for r in rows])
        np.savez(self.directory / "evaluations.npz", **self.history)
        for key, value in rates.items():
            self.logger.record("eval/" + key, value)
        self.logger.record("eval/mean_reward", float(np.mean(self.history["results"][-1])))
        self.logger.dump(self.num_timesteps)
        if not self.run.disabled:
            self.run.log({"validation/transitions": self.num_timesteps,
                          **{f"validation/{key}": value for key, value in rates.items()}})
        self.save_candidate(rank(rows))
        self.refresh()

    def _on_step(self):
        if self.n_calls % self.config["eval_freq"] == 0:
            self.validate()
        return True

    def _on_training_end(self):
        if not self.top:
            self.validate()
        panel = cases(self.work, self.split, "extended", self.config.get("extended_cases", 100),
                      self.split["seed"] + 500)
        scores = []
        for i, (_, step, folder) in enumerate(self.top, 1):
            path = folder / "best_model.zip"
            cfg = load_checkpoint_config(path)
            with open_policy(path, cfg) as (policy, env):
                rows = evaluate(policy, env, cfg, panel, f"Erweitert {i}/{len(self.top)} · {step}")
            scores.append(dict(transitions=step, rank=rank(rows), rate=rank(rows)[0]/len(panel), rows=rows))
        best = max(range(len(scores)), key=lambda i: scores[i]["rank"])
        winner = scores[best]
        report = dict(selected_transitions=winner["transitions"],
                      workspace_id=self.work["workspace_id"], workspace_split_id=self.split["split_id"],
                      cases=panel, candidates=scores)
        (self.directory / "selection.json").write_text(json.dumps(report, indent=2, allow_nan=False))
        promote(self.top[best][2], self.checkpoint)
        if not self.run.disabled:
            self.run.summary.update({"selection/success_rate": winner["rate"],
                                     "selection/transitions": winner["transitions"]})
        self.refresh()
        print(f"[Auswahl] {winner['transitions']} Transitions · {winner['rate']:.1%} "
              f"auf {len(panel)} separaten Fällen → {self.checkpoint}", flush=True)
