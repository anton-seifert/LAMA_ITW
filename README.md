# LAMA_ITW

Robotics with reinforcement learning in MuJoCo: 2DOF, 3DOF, and an experimental continuum robot.

[Paralleles Arbeiten](#paralleles-arbeiten) · [Regeln für Agenten](AGENTS.md) · [Conti-Übergabe](docs/conti-aktuell.md)

## Schneller Einstieg

Im Repo-Root ausführen. Frischer Checkout:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -e .
```

In einer vorhandenen Umgebung: `source .venv/bin/activate` und bei Bedarf
`python -m pip install -e .`.

| Befehl | Wirkung |
| --- | --- |
| `sweep` | V3.5-Rohmessungen laden oder sieben Spuren auf dem 0,2-N·m-Arm aufnehmen; 10-mm-Workspace schreiben |
| `sweep --force` | Sieben V3.5-Spuren neu messen und den neuen Datensatz zum Cache machen |
| `sweep --edge-mm 5` | Bestehenden Raw-Cache ohne Simulation mit 5-mm-Raster auswerten; fehlt er, sieben Spuren aufnehmen |
| `sweep --map` | Letzte interaktive Workspace-Karte öffnen |
| `sweep --view` | Standardspur `slow_shared` im nativen MuJoCo-Viewer abspielen |
| `sweep --view --trace slow_shared --speed 05` | Gespeicherte Spur mit 0,5×-Tempo abspielen |
| `sweep full45 05 --folder logs/conti/arm-v2` | Alte V2-Spur `full45` im MuJoCo-Viewer abspielen |
| `train --arm --prepare-only` | Workspace auflösen oder messen, dann ohne PPO und W&B beenden |
| `train --arm` | Stable-Arm-Pfad mit separat gemessenen Trainings- und Validierungszielen ausführen |
| `train --arm robots/conti/arm_example.json` | Stable-Arm-Pfad mit den angegebenen Parametern ausführen |
| `train --smoke` | Nominalmodell kurz prüfen, ohne W&B oder Abschlusstest |
| `train` | Nominales Continuum-Training mit W&B, Validation und Abschlusstest |
| `model` | Modell im MuJoCo-Viewer auswählen |
| `model -l` | Verfügbare Viewer-Modelle auflisten |
| `model four-local-axial` | Viermodulmodell mit lokaler Axialprogression direkt öffnen |
| `model 1` | Parametrischen Arm ohne Policy im MuJoCo-Viewer öffnen |
| `model run` | Modell des mit `rr` ausgewählten Checkpoints ansehen |
| `rr` | Neuesten vollständigen Checkpoint auswählen |
| `rr TIMESTAMP` | Einen konkreten Checkpoint auswählen |
| `speed 05` | Viewer-Tempo in diesem Terminal auf 0,5× setzen |
| `diagnostics` | Alle Diagnosefälle im Viewer öffnen |
| `dia 12` | Timeline für Diagnosefall 12 öffnen |
| `score` | 500 Abschlusstestfälle ohne Viewer ausführen |
| `tests` | Dieselben 500 Fälle im Viewer ansehen und Bericht speichern |

Nach dem im [Schnelleinstieg](#schneller-einstieg) beschriebenen Editable-Install
öffnet `model four-local-axial` das policy-freie Viermodulmodell direkt.
Alternativ zeigt `model -l` den Listeneintrag `four-local-axial`. Bei `model`
die Nummer dieses Eintrags wählen. Das Modell startet mit Nullsteuerung. Die
Motorsteuerungen stehen rechts im MuJoCo-Viewer.

Auf diesem Workspace-Branch bleibt `train --arm` ohne Workspace-Schalter der
Stable-Pfad mit getrennt gemessenen Zielen. Die Validation-Seite nutzt für
`train --arm` standardmäßig den hier erzeugten Voxel-Workspace und erzeugt
separate Split-Artefakte. Details und alte Viewer-Flags stehen in der
[Conti-Übersicht](robots/conti/README.md#shortcuts).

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

## Tracking experiments

Use [GitHub Issues](https://github.com/anton-seifert/LAMA_ITW/issues) for
work with a concrete next step. Search for duplicates, explain the problem
in the title and add a priority from P0 (first) to P3 (later). The
[backlog](docs/research/backlog.md) holds open questions only. Replace an
idea with its issue link once it becomes actionable.

For each issue, where applicable, add a short [experiment and decision](docs/README.md).
Record the setup, command, observations and limits in `docs/experiments/`.
Explain the chosen approach and when to revisit it in `docs/decisions/`.
Link the issue and both notes to one another. Keep status on GitHub.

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

## Paralleles Arbeiten

Der Hauptordner bleibt auf `main`. Pro aktivem Issue gibt es einen Chat, einen
Branch und einen dauerhaften Worktree. Git speichert Commits, während offene
Änderungen, ignorierte Konfigurationen und Messdaten im jeweiligen Verzeichnis
liegen. Ein temporäres Verzeichnis kann beim Neustart verschwinden.

### Vor dem Start

Im Hauptordner die vorhandene Arbeit und die Basis prüfen. Für die Übersicht
reichen Git und Python 3.11+ unter Linux. Sie läuft offline ohne Installation.
Alle Checkouts desselben Git-Repos teilen die Daten.

```bash
git status -sb
git worktree list
git branch -a
root="$(git rev-parse --show-toplevel)"
board="$root/tools/worktrees.py"
python3 "$board"
```

Die Übersicht unterscheidet offene Änderungen einschließlich untracked Dateien,
geplante Dateien und Änderungen seit dem gemeinsamen Vorfahren mit dem lokalen
`main` (ersatzweise `origin/main`). Gemeinsame Pfade verdienen eine Prüfung.
Die Übersicht kennt weder laufende Prozesse noch die Identität anderer Chats.
Sie zeigt nur explizite Anmeldungen. Ohne Unterbefehl liest sie ausschließlich.
Für eine private HTML-Momentaufnahme im Browser optional ausführen.

```bash
(umask 077 && python3 "$board" --html > "$HOME/lama-worktrees.html")
```

### Issue übernehmen

Bestehende Checkouts wiederverwenden. Nur bei neuem Issue und freiem Branch
nach Freigabe einen Worktree anlegen. Das Beispiel verwendet ein fiktives
Issue #123 und eine bereits geprüfte lokale Basis.

```bash
git worktree add -b codex/issue-123-viewer ../LAMA_ITW-worktrees/issue-123-viewer main
cd ../LAMA_ITW-worktrees/issue-123-viewer
python3 "$board" claim 123 --owner chat-123-a --task "Viewer prüfen" --files robots/conti/view.py
```

Existiert der Branch bereits lokal, entfällt `-b`. Dann den vorhandenen Branch
statt `main` angeben. Bei einem reinen Remote-Branch zuerst die passende
Tracking-Zuordnung prüfen. Für Python pro Checkout eine eigene Umgebung gemäß
[Schnelleinstieg](#schneller-einstieg) nutzen. Ein gemeinsames Editable-Install
kann sonst Befehle aus einem anderen Verzeichnis laden.

Die Anmeldung reserviert Issue und Checkout innerhalb dieses Boards. Sie
verhindert keine direkten Git- oder Dateizugriffe. Der Owner ist eine eindeutige
Bezeichnung pro Chat. Unteraufgaben im gleichen Issue über diesen Chat
koordinieren. Geplante Dateien einzeln relativ zur Repo-Wurzel angeben.
Bei Überschneidungen zuerst Zuständigkeiten klären. Vorhandene parallele
Features getrennt lassen und gemeinsame Dateien beim späteren Merge prüfen.

### Phasenplan pro Issue

Für konkrete Arbeit an einem Issue führen der koordinierende Chat und alle
beteiligten Agenten gemeinsam eine lokale Markdown-Datei unter
`~/Coding/LAMA_ITW-worktrees/todo/issue-<Nummer>.md`. Sie liegt außerhalb der
Checkouts und ist dadurch für getrennte Klone verfügbar. Pro Issue gibt es
genau diese eine Liste. Vor einem Umsetzungspaket lesen oder erstellen; bei
Phasenwechsel, Blocker, Übergabe oder bewusstem Überspringen aktualisieren.
Den aktuellen Stand, nächste Aktion und einen kurzen Ergebnis- oder Prüfhinweis
mit Link eintragen.

```markdown
# Phasenplan · Issue #<Nummer>

Issue: [<Kurzthema>](https://github.com/anton-seifert/LAMA_ITW/issues/<Nummer>)
Koordination: <Chat oder Owner>

| Phase | Status | Nächster Schritt | Ergebnis / Prüfung |
| --- | --- | --- | --- |
| <konkrete Phase> | offen | <Aktion> | <Ergebnis oder Prüfung mit Link> |
```

Statuswerte: `offen`, `in Arbeit`, `erledigt`, `blockiert`, `übersprungen`,
`verschoben`. Bei `verschoben` Grund und Ziel-Issue oder Zielpfad angeben; bei
`übersprungen` Grund und gegebenenfalls Wiederaufnahmebedingung. Reine
Gespräche ohne konkrete Arbeit benötigen keinen Phasenplan.

### Weitere Klone

Verknüpfte Worktrees erscheinen automatisch. Für einen **separaten** lokalen
Klon auf einem Issue-Branch einmalig dessen Wurzel registrieren. Die folgenden
Beispiele verwenden dasselbe `board` wie oben.

```bash
python3 "$board" register 456 --path "$HOME/Coding/LAMA_ITW-simulation"
python3 "$board"
```

Alle Chats verwenden den absoluten Skriptpfad des koordinierenden Repos.
Aus einem separaten Klon für `claim` und `release` ebenfalls diesen Pfad nutzen.
Die Zuordnung liegt in `lama-worktrees.json` im gemeinsamen Git-Verzeichnis
des koordinierenden Repos. Sie bleibt lokal. Nach einem Umzug die alte
Anmeldung prüfen, ggf. mit `release --owner NAME --path ALTER_PFAD` freigeben,
mit `unregister --path ALTER_PFAD` aus der Übersicht nehmen und neu registrieren.
Dabei bleiben Dateien und Git-Branches erhalten.

### Worktree abschließen

1. Im Issue-Checkout `git status -sbuall`, `git diff`, `git diff --cached` und
   `git status --ignored --short` prüfen. Lokale Logs, Modelle, Checkpoints,
   Config und Messungen separat sichern. Auch ein sauberer Checkout kann
   unwiederbringliche ignorierte Daten enthalten.
2. Tests und Übergabe festhalten. Mit `git log --oneline main..HEAD` die
   noch separaten Commits prüfen. Bei einem Squash-Merge den tatsächlichen
   Inhalt vergleichen. Mit `python3 "$board" release --owner chat-123-a`
   die eigene Anmeldung nach der Arbeit freigeben.
3. Erst nach Freigabe aus dem Hauptordner einen gesicherten, inaktiven
   Worktree gezielt mit `git worktree remove PFAD` entfernen. Bei fehlenden
   Pfaden zuerst `git worktree prune --dry-run --verbose` prüfen. Verschobene
   oder ausgehängte Verzeichnisse vor einer Bereinigung wieder zuordnen.
   Über Branches und Remote-Veröffentlichungen getrennt entscheiden.
