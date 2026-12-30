# Arbeitsweise für dieses Repo

## Verbindliche Agenten- und Modellregel

**Sämtliche Umsetzung erfolgt immer mit GPT-6 Luna xhigh (Extra High).**
Das gilt auch für kleinste Änderungen sowie Code, Hilfsskripte, Tests,
Fehlersuche, experimentelle Auswertungen und Messungen, Dokumentation,
Visualisierung und Nachbesserungen. Astra setzt selbst keine Änderungen um.

**Astra übernimmt gemeinsame Diskussion, Denkarbeit, Planung, Orchestrierung,
Reviews, Ergebnisbewertung und das Spezifizieren von Nachbesserungen.**
Astra gibt jede Umsetzung an Luna zurück und prüft das Ergebnis. Bei jedem
Review-Befund gibt Astra eine konkrete Nachbesserung an Luna zurück und
kontrolliert die überarbeitete Fassung erneut. Dieser Zyklus wird wiederholt,
bis alle Befunde erledigt sind und Astra die Abnahme erteilt. Der verbindliche
Ablauf lautet **Luna-Umsetzung → Astra-Review → Luna-Korrektur → Astra-Abnahme**
und wiederholt sich bei offenen Befunden. Für Korrekturen wird möglichst
derselbe Luna-Agent weiterverwendet.

**Wenn Luna xhigh nicht verfügbar ist, wird der Nutzer informiert und die
Umsetzung pausiert.** Astra führt sie nicht ersatzweise selbst aus. Nur eine
ausdrückliche Ausnahme des Nutzers erlaubt Astra, selbst Änderungen
umzusetzen.
Keine eigenständigen Änderungen an Kontoeinstellungen.

Lange Logs werden lokal ausgewertet; im Chat erscheinen nur relevante
Kennzahlen und Fehler. Tests werden gezielt während der Arbeit ausgeführt,
bei breiten Änderungen folgt nach der Integration die vollständige Suite.

Lies bei einem neuen Conti-Chat zuerst [die Übergabe](docs/conti-aktuell.md)
und prüfe mit `git status -sb`, auf welchem Branch du arbeitest und welche
Änderungen schon vorliegen. Lies danach gezielt das betreffende Issue und
die relevanten Dateien. Bei einer Frage zuerst antworten. Eine Diskussion
allein ist kein Auftrag, Code zu ändern.

## Ein Issue, ein Chat, ein dauerhafter Worktree

1. **Zuordnen.** Genanntes Issue lesen und auf Passung prüfen, sonst zuerst
   die [Issues](https://github.com/anton-seifert/LAMA_ITW/issues) durchsuchen.
   Chat nach `#<Nummer> · <Kurzthema>` benennen und das Issue verknüpfen,
   soweit verfügbar. `git status -sb`, `git worktree list`, `git branch -a`
   und die [lokale Übersicht](README.md#paralleles-arbeiten) prüfen.
   Fehlt Issue oder Branch, Auswahl oder Neuanlage mit dem Nutzer klären,
   sofern noch nicht autorisiert. Bei unklarer Zuordnung vor Änderungen fragen.
2. **Isolieren.** Hauptordner auf sauberem `main` lassen. Vorhandenen
   Issue-Worktree wiederverwenden. Für neue Arbeit nach Freigabe den Branch
   `codex/issue-<Nummer>-<thema>` ab geprüfter Basis und einen dauerhaften
   Worktree außerhalb des Repos im Home-Verzeichnis verwenden. Keine Arbeit
   in temporären Ordnern ablegen. Ein Branch bewahrt nur Commits. Bestehende
   Namen und aktive Klone respektieren. Nie automatisch den Branch wechseln,
   lokale Änderungen verwerfen oder Ergebnisse verschieben.
3. **Koordinieren.** Vor dem ersten Schreibzugriff den eigenen Checkout mit
   `claim` anmelden. Bei separaten Klonen dasselbe Board wie im Hauptrepo
   verwenden. Alle beteiligten Agenten arbeiten unter einer Zuständigkeit
   pro Issue. Der koordinierende Agent teilt Dateien eindeutig zu. Gemeinsame
   Pfade prüfen, im selben Checkout nur mit geklärter Zuständigkeit schreiben.
   Zwischen Branches mögliche Konflikte in der Übergabe vermerken. Keine
   fremden Änderungen mitnehmen. Ein fehlender Eintrag belegt keine Inaktivität.
4. **Abschließen.** Vor Übergabe Status, Diff und Tests prüfen. Lokale
   Ergebnisse, offene Entscheidungen und nächsten Schritt festhalten. Mit
   `release` die eigene Zuständigkeit freigeben. Bei unterbrochenen Arbeiten
   die bisherige Zuordnung vor einer Übernahme klären. Worktrees erst nach
   Freigabe und dem [Abschlusscheck](README.md#worktree-abschließen) entfernen.
   Branchlöschung, Remote-Änderungen und Feature-Merges separat behandeln.

Nach einem genehmigten Push nach `main` im passenden Issue einen kurzen
Kommentar mit der Änderung und Links auf die tatsächlich veröffentlichten
Commits oder den PR hinterlassen. Commit-Texte, wo passend, mit
`Refs #<Nummer>` dem Issue zuordnen. Erst kommentieren, wenn der Remote-Stand
bestätigt ist.

## Phasenplan pro Issue

Für konkrete Arbeit an einem Issue pflegt der koordinierende Chat einen lokal
einsehbaren Phasenplan unter
`~/Coding/LAMA_ITW-worktrees/todo/issue-<Nummer>.md`. Alle Chats und Agenten
zu diesem Issue verwenden dieselbe Datei und ergänzen sie unter der
Zuständigkeit des koordinierenden Chats; separate oder doppelte Pläne sind
nicht vorgesehen. Der koordinierende Chat hält den Plan auch bei Delegation
aktuell.

Vor jedem Umsetzungspaket den Plan erstellen oder lesen. Bei einem
Phasenwechsel, Blocker, einer Übergabe oder bewusstem Überspringen aktualisieren.
Der Plan zeigt den aktuellen Stand und die nächste Aktion; jede Phase enthält
einen kurzen Ergebnis- oder Prüfhinweis mit Link. Zulässige Statuswerte sind
`offen`, `in Arbeit`, `erledigt`, `blockiert`, `übersprungen` und `verschoben`.
Für `verschoben` den Grund und das Ziel-Issue oder den Zielpfad angeben; für
`übersprungen` den Grund und, falls relevant, die Bedingung für eine
Wiederaufnahme. Reine Gespräche ohne konkrete Arbeit brauchen keine
Statusdatei.

## Wann einen neuen Chat vorschlagen?

Erinnere den Nutzer **einmal beim Wechsel zu einem größeren, eigenständigen
Thema**, etwa von der Checkpoint-Auswahl zur mechanischen Kalibrierung.
Bei Rückfragen, kleinen Fixes, weiteren Messungen zum selben Thema oder
in einem gerade begonnenen Chat entfällt der Hinweis. Keine zeitgesteuerten
Erinnerungen. Wenn der Nutzer im Chat bleiben will, arbeite direkt weiter.

Beispiel für den Hinweis im Chat

> Für die Kalibrierung lohnt sich ein neuer Chat. Die Übergabe ist aktuell.
> Als Einstieg reicht „Lies docs/conti-aktuell.md und geh mit mir Issue #5 durch.“

Vor dem Hinweis und zum Abschluss eines größeren Arbeitspakets die Übergabe
aktualisieren, sofern sich der Stand geändert hat und Änderungen erlaubt sind.
Veraltete Angaben ersetzen. Bei einem reinen Gespräch ohne Repo-Änderungen
den neuen Stand bei Bedarf als kurzen Starttext im Chat mitgeben.

## Wie wir den Stand festhalten

Die Übergabe bleibt kurz genug für einen Bildschirm. Sie enthält Branch,
letzten geprüften Stand, offene Entscheidung und nächsten sinnvollen Schritt.
Verlinke Issues und Messungen. Trenne umgesetzte Änderungen von Vorschlägen
und kennzeichne lokale Ergebnisse, die nach einem Pull fehlen können.

Schreibe für jemanden, der den Chat nie gesehen hat. Beginne mit der
konkreten Frage oder dem Problem. Erkläre kurz, was beobachtet wurde,
warum es relevant ist und was als Nächstes geprüft wird. Nutze für
Vergleiche Tabellen mit Einheiten und Fallzahlen. Auf Deutsch schreiben,
gängige englische Fachbegriffe beibehalten. In bestehenden englischen
Dokumenten die Sprache beibehalten.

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
The nominal runner evaluates test_cases_v2.json (500 fixed cases).
The arm generates its own checkpoint/test_cases.json after selection.
Keep both benchmarks out of training, validation and checkpoint ranking.
Use --smoke for a short baseline run or --skip-test for training.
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

- Track concrete tasks and priority on GitHub Issues. Search before creating
  duplicates. Use plain titles, the problem, a proposed check and P0 to P3.
  Keep only unscoped ideas in docs/research/backlog.md.
- For each issue, where applicable, add or update one linked experiment in
  docs/experiments/ and one decision in docs/decisions/. Include reproduction
  commands, model/config, seeds, observations, limitations and a reason to
  reconsider. Link the pair from docs/README.md and back to the issue.
  Link published notes from the issue when authorized. Never invent results.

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
  The opt-in `train --arm [parameters.json]` profile defaults to 3 elements
  per module, 100 µs physics, 10 ms control and a soft 45° reward threshold.
  Read torque limits, lengths and discretization from the resolved model.
  The 10 mN·m reference in arm_reference.json reproduces the former upright
  load test and the bundled workspace_v2.json. Keep workspace_v1.json for
  historical comparisons. Use robots.conti.arm_check for load tests and
  robots.conti.benchmark for PPO speed.
  Resolve the workspace before W&B. `--prepare-only` skips training.
  Re-scan changed physics by default, reuse raw measurements for new grids.
  An explicit `--reuse` across models of equal length requires new measured
  starts. Keep transfer results out of benchmark scores and measured caches.
  Count every visited upper-hemisphere cell once. Lower samples are diagnostic
  only. Keep train, fixed, random, extended and test voxels disjoint. Sample
  each training cell once per shuffled cycle. Validate on 20 fixed + 20 changing cases,
  compare the best three on the same 100 separate cases, then test the winner
  on 500 held-out cases. Use checkpoint-specific diagnostics and normalization.
  Optional --imu-boundary instruments an internal module boundary, TCP first.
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
