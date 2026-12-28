# Conti · Übergabe vom 24.12.2026, aktualisiert am 25.12.

**Arbeitsstand** · [Branch](https://github.com/anton-seifert/LAMA_ITW/tree/codex/conti-stable-pipeline) auf Basis von `codex/parametric-continuum`. Letzter getesteter Code [443eecf](https://github.com/anton-seifert/LAMA_ITW/commit/443eecfc225470d4a55c60dfddb496d3ecae32e8). Kein Merge nach `main`. 13 von 15 Issues sind erledigt.

## Wiedereinstieg

Vor dem Wechsel eine vorhandene `robots/conti/config.py` außerhalb des Repos sichern. Ältere Branches tracken sie noch. Befehle ab Repo-Root mit installiertem Python-3.12-Setup.

```bash
git fetch origin
git switch codex/conti-stable-pipeline
git pull --ff-only
source .venv/bin/activate
python -m robots.conti.settings
python -m robots.conti.run --smoke
python -m robots.conti.check_starts --xml assets/continuums_robot.xml
```

Der Smoke-Test läuft mit zwei Workern, ohne W&B und ohne Abschlusstest. Für eigene Experimente `config.py` bearbeiten. Die Baseline hat 26 Worker. [Quickstart](../../robots/conti/README.md) · [Prüfbericht](conti-status-2026-12-24.md)

## Nächste Aufgaben

1. **Vor dem nächsten Vergleich die Diagnose-JSON neu erzeugen.** [#13](https://github.com/anton-seifert/LAMA_ITW/issues/13) ist erledigt. Die alten Fälle 17/18 variierten zusätzlich den Polarwinkel. Die neuen Paare haben dieselbe Richtung. In `episodes.csv` den radialen Fehler, die Sättigung und die Spitzenwinkel vergleichen. [Befehle](../../robots/conti/README.md#einzelne-fälle-prüfen)
2. [#19 · Hardware](https://github.com/anton-seifert/LAMA_ITW/issues/19) · Motor-Homing, Vorzeichen, CAN-Datenalter und IMU-Achsen messen. Zweiten Montageort festlegen. Danach 21 gegen 27 Inputs mit gleichen Seeds und Budgets vergleichen. Seilspannung bleibt ausgeschlossen.
3. **Modell kalibrieren.** Ein 100-mm-Modul bei Be- und Entlastung vermessen. Kraft gegen Verkürzung, Moment gegen Winkel und Abklingkurve. [Versuchsparameter](conti-upright.md) separat belassen. Nominalmodell für das erste Training verwenden.
4. **Vor dem langen Run** einen kurzen Online-Test mit W&B durchführen. Prüfen, ob das Artifact vor dem ersten Trainingsschritt sichtbar ist. Die Validierung prüft 20 Episoden je 15.000 Vector Steps. Für die Modellauswahl `python -m robots.conti.train` nutzen. Erst für den Abschluss `python -m robots.conti.run` verwenden. Dieser Befehl startet ein neues Training und wertet danach alle 500 Fälle im selben W&B-Run aus.
5. [#21 · Sequential Tracking](https://github.com/anton-seifert/LAMA_ITW/issues/21) bleibt zurückgestellt. Curriculum Learning erst nach stabiler Einzelzielaufgabe. [Versuchsideen](../research/backlog.md)

## Relevante Dateien

| Aufgabe | Einstieg |
| --- | --- |
| Reset, Action und Reward | `robots/conti/env.py`, `bending.py`, `observations.py` |
| Training und W&B | `run.py`, `train.py`, `tracking.py` |
| Checkpoint, Evaluation und Replay | `runtime.py`, `testing.py`, `replay.py`, `timeline.py` |
| Modell und Messung | `model_generator.py`, `segment_parameters.json`, `check_starts.py`, `stress_test.py` |
| Run-Ergebnisse | `logs/conti/<timestamp>/results/` mit `summary.json`, `episodes.csv`, `failures.json` und Replay |

Für neue Physik eine separate Suite erzeugen. Die ursprüngliche und die neue 500er-Suite erhalten. Die bestehenden 500 Testpaare blieben beim Slider-Fix identisch. [Abdeckung und Reproduktion](conti-static-reset.md)
