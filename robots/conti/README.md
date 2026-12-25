# Conti starten

Alle Befehle ab Repo-Root. Für eine neue Installation zuerst das
[Setup mit Python 3.12](../../README.md#setup) ausführen.

[Startposen und Tests](#startposen-und-tests) · [Viewer und Timeline](#einen-run-ansehen) ·
[Tests im Viewer](#tests-im-viewer) · [Einzelfall](#einzelne-fälle-prüfen) · [Ergebnisse](#dateien-und-config) ·
[Übergabe](../../docs/experiments/conti-uebergabe-2026-12-24.md)

## Training mit W&B und Abschlusstest

```bash
source .venv/bin/activate
python -m robots.conti.settings
wandb login
python -m robots.conti.run
```

`settings` legt beim ersten Aufruf die lokale `robots/conti/config.py` an.
Vor dem Training Worker und Budget prüfen. Der Standard ist PPO mit **26 Workern
und 500.000 Transitions pro Worker**. Die Ausgabe `Run <timestamp> → <Pfad>`
nennt den Run-Ordner. Nach dem Training lädt der Runner den besten Checkpoint
und wertet die 500 festen Fälle aus.

Für einen **kurzen Funktionstest** mit 24 Transitions, zwei Workern, zwei
Validierungen und Checkpoint-Reload genügt folgender Befehl. Er nutzt die
versionierte Baseline, deaktiviert W&B und überspringt die 500 Fälle.

```bash
python -m robots.conti.run --smoke
```

Weitere Startvarianten, jeweils einzeln ausführen.

```bash
# Training und Abschlusstest ohne W&B
WANDB_MODE=disabled python -m robots.conti.run

# Training und Abschlusstest mit lokalem W&B-Log
WANDB_MODE=offline python -m robots.conti.run

# Nur trainieren und validieren, z. B. für die Modellauswahl
python -m robots.conti.train
```

`python -m robots.conti.run --skip-test` entspricht dem Trainingsbefehl.
Online legt der Runner vor `model.learn()` das Artifact `conti-robot` an
und wartet auf die Bestätigung. Es enthält effektive XML, Modellparameter,
Config und Manifest. Lokal liegen diese Dateien bereits vor dem Lernen im
Checkpoint-Ordner.

## Startposen und Tests

**Ohne Training oder W&B** neun konstante Lastfälle pro Modell prüfen.
Der erste Befehl zeigt die Ergebnisse direkt im Terminal. Für den Vergleich
schreibt der zweite Block beide CSVs in einen neuen temporären Ordner.

```bash
source .venv/bin/activate
python -m robots.conti.check_starts
```

```bash
OUT="$(mktemp -d)"
python -m robots.conti.check_starts --xml assets/continuums_robot.xml > "$OUT/nominal.csv"
python -m robots.conti.check_starts --xml assets/continuums_robot_spring.xml > "$OUT/spring.csv"
echo "$OUT"
```

In der CSV zuerst `status`, `settling_s` und `drift_mm` prüfen. Der Check
misst die maximale TCP-Abweichung in den 100 ms nach dem Reset. Über 1 mm
gilt als Fehler. Auch `z_mm` und `max_module_deg` ansehen. Eine gefaltete
Pose kann ruhig sein.

**Gezielt testen.** Die Befehle lassen sich einzeln ausführen.

```bash
# Reset, Timeout und Drift
python -m unittest discover -s tests -p 'test_conti_reset.py' -v

# Alle 20 Diagnosefälle für Nominal- und Spring-Modell
python -m unittest discover -s tests -p 'test_conti_diagnostics.py' -v

# Training, Evaluation und Replay auf identische Zustände prüfen
python -m unittest discover -s tests -p 'test_conti_runtime.py' -v

# 45° pro Modul und gegenläufige Biegungen
python -m unittest discover -s tests -p 'test_conti_bending.py' -v

# Alle Conti-Tests einschließlich Kompression und Lastwechseln, dauert mehrere Minuten
python -m unittest discover -s tests -p 'test_conti_*.py' -v
```

**Fünf Module mit Kompression.** Die unkalibrierte
[Versuchsvariante](../../docs/experiments/conti-upright.md) in einem temporären
Ordner erzeugen. Das Original bleibt erhalten. Der letzte Befehl prüft die
axialen Slides bei 160 wechselnden Motorbefehlen. Beide Tests brauchen bei
5 µs Physikschritt mehrere Minuten.

```bash
TRIAL="$(mktemp -d)/robot.xml"
python -m robots.conti.model_generator --parameters robots/conti/segment_parameters_upright_trial.json --output "$TRIAL"
python -m robots.conti.check_starts --xml "$TRIAL"
python -m robots.conti.stress_test --xml "$TRIAL" --torque 0.1 --seed 786321
```

## Einen Run ansehen

Den Zeitstempel einmal aus der Konsolenausgabe kopieren. Für den Smoke-Test
gehört das Suffix `-smoke` dazu. Die folgenden Beispiele verwenden Bash.

```bash
read -rp 'Run-Zeitstempel eingeben: ' RUN

# Zufälliger Start mit der gespeicherten Policy im MuJoCo-Viewer
python -m shared.render conti --timestamp "$RUN" --speed 0.25

# Eine Episode mit vollständigen Kurven und Zeitcursor exportieren
python -m shared.render conti --timestamp "$RUN" --mode timeline

# MP4 in Viertelgeschwindigkeit speichern
python -m shared.render conti --timestamp "$RUN" --mode video --speed 0.25

# Nur die nominale XML im Viewer öffnen, ohne Policy und ohne Training
if [ "${XDG_SESSION_TYPE:-}" = wayland ] && [ -n "${DISPLAY:-}" ]; then
    export PYGLFW_LIBRARY_VARIANT="${PYGLFW_LIBRARY_VARIANT:-x11}"
fi
python -m mujoco.viewer --mjcf=assets/continuums_robot.xml
```

`--speed` ändert nur die Wiedergabe. Die Simulation behält ihren Control Step.
Für den Export auf Linux ohne Display funktioniert bei verfügbarem EGL z. B.
`MUJOCO_GL=egl python -m shared.render conti --timestamp "$RUN" --mode timeline`.

Im nativen Replay zeigt der Viewer eine Kopie des aktuellen Zustands.
Slider und Mauskräfte ändern den Policy-Lauf dadurch nicht. Für manuelle
Eingriffe die XML direkt im Viewer öffnen. Die beiden Replay-Befehle wählen
auf Wayland mit verfügbarem X11 automatisch X11. Eine explizite Einstellung
von `PYGLFW_LIBRARY_VARIANT` hat Vorrang.

**Timeline** öffnest du über den ausgegebenen Link zu `timeline.html`.
Die Datei enthält die Bilder und vollständigen Kurven der vier Sollmomente,
ihrer Änderungen und des TCP-Zielabstands. In eine Kurve klicken oder den
Cursor ziehen. Leertaste startet und pausiert, ← und → wechseln den Schritt.
Der Peak-Button springt zur größten absoluten Drehmomentänderung. Schritt 0 ist
die eingeschwungene Startpose. Beim Spulen läuft keine neue Simulation.
`trajectory.npz` enthält die Messwerte und MuJoCo-Zustände ab Reset.

## Tests im Viewer

Für Entwicklung und Fehlersuche gibt es **20 separate Diagnosefälle** für
Nominal- und Spring-Modell. Die Diagnose-JSON wird aus der lokalen Modell-Config
erstellt. Sie muss zur Physik des Checkpoints passen.

`--replay-case` öffnet direkt den MuJoCo-Viewer. `--speed 0.25` spielt den
Fall mit Viertelgeschwindigkeit ab, `0.5` mit halber Geschwindigkeit und
`1` in Echtzeit, soweit die Hardware mitkommt. Kein Videoexport nötig.

```bash
source .venv/bin/activate
read -rp 'Run-Zeitstempel eingeben: ' RUN
DIAG="$(mktemp -d)/conti-diagnostics.json"
python -m robots.conti.diagnostics --output "$DIAG"

# Fall 7, Lastwechsel von +X nach −X
python -m robots.conti.testing --timestamp "$RUN" --cases "$DIAG" --replay-case 7 --speed 0.25
```

**Alle 20 nacheinander** im selben Terminal starten. Für eine Auswahl
`{1..20}` durch z. B. `7 8 15 16` ersetzen. Jeder Fall öffnet ein neues
Fenster. Fenster schließen überspringt den Rest des Falls, Strg+C im
Terminal beendet die Schleife.

```bash
for ID in {1..20}; do
    echo "Diagnosefall $ID"
    python -m robots.conti.testing --timestamp "$RUN" --cases "$DIAG" --replay-case "$ID" --speed 0.5 || break
done
```

Im Viewer ist das Tempo pro Aufruf fest. Für **Speed-Slider, Pause und
Zurückspulen** mit [`--mode timeline`](#einzelne-fälle-prüfen) die interaktive
HTML-Datei erzeugen. Eine Smoke-Episode hat höchstens acht Schritte (80 ms). Mit
`--speed 0.02` dauern diese acht Schritte etwa vier Sekunden.

Ohne `--cases "$DIAG"` beziehen sich die IDs auf die 500 Abschlusstests
(0–499). Für einen bereits abgeschlossenen Run zeigt dieser Befehl Fall 42.

```bash
python -m robots.conti.testing --timestamp "$RUN" --replay-case 42 --speed 0.25
```

## Einzelne Fälle prüfen

Im selben Terminal mit `RUN` und `DIAG` aus [Tests im Viewer](#tests-im-viewer).

```bash
# Bericht für genau Diagnosefall 7
python -m robots.conti.testing --timestamp "$RUN" --cases "$DIAG" --case-id 7

# Genau denselben Fall als interaktive Timeline ausgeben
python -m robots.conti.testing --timestamp "$RUN" --cases "$DIAG" --replay-case 7 --mode timeline --speed 0.25

# Alle Diagnosefälle auswerten
python -m robots.conti.testing --timestamp "$RUN" --cases "$DIAG"
```

| IDs | Was du prüfen kannst |
| --- | --- |
| 1–6 | Vorzeichen, Symmetrie und diagonale Ziele |
| 7–10 | Lastwechsel und Rückkehr zur Vertikalen |
| 11–14, 19 | Kleine Korrekturen und Halten knapp an der Zielgrenze |
| 15–16 | Einfluss der Vorspannung bei gleichem Ziel |
| 17–18 | Unterschiedliche Radien auf demselben Strahl |
| 20 | Unerreichbares Ziel als Negativtest |

Für den **Radiusvergleich** im selben Terminal beide Berichte erzeugen.
Jeder Aufruf gibt seinen Ergebnisordner aus.

```bash
for ID in 17 18; do
    python -m robots.conti.testing --timestamp "$RUN" --cases "$DIAG" --case-id "$ID"
done
```

`--case-id 42` wählt ID 42 in einer Suite, die diese ID enthält.
`--limit 1` wertet den ersten Listeneintrag aus. `--replay-case 42` zeigt
ausschließlich Fall 42 und erstellt einen Replay-Ordner. Ohne `--mode`
öffnet sich der Viewer. Diagnosefall 20 liegt außerhalb der Reichweite und
zählt separat als Negativtest.

**Fälle 17 und 18** starten identisch und variieren nur den Zielradius auf
demselben Strahl in der XZ-Ebene. Die Radien sind statisch gemessene
Vergleichspunkte im untersuchten Drehmomentbereich.

| Modell | Winkel zur Vertikalen | Innen | Außen | Differenz |
| --- | ---: | ---: | ---: | ---: |
| Nominal | 75° | 506,56 mm | 513,56 mm | 7,00 mm |
| Spring | 15° | 503,82 mm | 562,47 mm | 58,65 mm |

Die 50-mm-Zielbereiche überlappen sich. Deshalb in `episodes.csv` zusätzlich
`final_radial_error_m` vergleichen. Positive Werte bedeuten zu weit außen.
`upper_saturation_fraction` zählt den Anteil der Schritte, bei denen mindestens
ein Motor das obere Sollmoment erreicht. `peak_module_<i>_deg` enthält den
Spitzenwinkel pro Modul ab der ersten Action. `first_step_drift_m` ist der
Abstand zur gespeicherten Startposition nach der ersten Action.

## Abschlusstest und W&B

```bash
# Abschlusstest für einen gespeicherten Run wiederholen
python -m robots.conti.testing --timestamp "$RUN"

# Alternativ mit direktem Pfad, auch ohne lokale Experiment-Config
python -m robots.conti.testing --model "logs/conti/$RUN/checkpoint/best_model.zip"
```

Nur `robots.conti.run` schreibt den Abschlusstest direkt in die W&B-Summary
des laufenden Trainings. Ein separater Aufruf von `testing` schreibt lokale
Berichte. Nur vertrauenswürdige Checkpoints laden.

| Metrik | Bedeutung |
| --- | --- |
| `validation/success_rate` | 20 Episoden insgesamt alle 15.000 Vector Steps, bei 26 Workern alle 390.000 Transitions |
| `test/success_rate` | Anteil erfolgreicher Fälle am vollständigen 500er-Test, inklusive fehlgeschlagener Resets im Nenner |
| `test/cases`, `test/successes`, `test/suite_version`, `test/suite_sha256` | Stichprobe, Erfolge und Identität des Testsatzes |
| `partial_test/*` | Teiltests und Diagnosen, getrennt vom vollständigen Ergebnis |

SB3 wählt den Checkpoint nach dem mittleren Return der Validierung aus.
Nur Training aktualisiert `VecNormalize`. Evaluation und Replay verwenden
eingefrorene Statistiken, dieselbe XML und die gespeicherte Config. Neue
Checkpoints prüfen alle vier Dateien gemeinsam. Fehlt vor Trainingsende
eine Validierung, wird der letzte Stand gespeichert.

**Die 500 Fälle bleiben dem Abschlusstest vorbehalten.** Im neuen
`test_cases_v2.json` entsprechen 130 Paare der Trainingsgeometrie, 54 haben
einen kürzeren Weg und 316 Ziele liegen außerhalb des Trainingssektors.
Die Aufteilung steht in `sampling_groups` und in W&B unter `test/<Gruppe>/`.
`target_generation_torque` dient der Rekonstruktion des Ziels und ist kein
Policy-Input. Details stehen im [Reset- und Benchmark-Bericht](../../docs/experiments/conti-static-reset.md).

Für andere Physik erst die Start- und Zielverteilung prüfen. Dann eine eigene
Suite unter neuem Namen erzeugen. Die Generierung bricht ab, wenn Winkelbereiche
mit dem gewählten Modell und Betriebsbereich nicht erreichbar sind.

```bash
CASES="$(mktemp -d)/conti-cases.json"
python -m robots.conti.test_set --output "$CASES" --workers 4 --count 500 --seed 20261225
python -m robots.conti.run --cases "$CASES"
```

## Dateien und Config

```text
logs/conti/<timestamp>/
├── results/
│   ├── test-<UTC>/     summary.json, episodes.csv, cases.json, failures.json
│   └── replay-<UTC>/   render_plot.png, optional replay.mp4 oder timeline.html + trajectory.npz
├── checkpoint/         best_model.zip, vec_normalize.pkl, robot.xml, config.pkl, config.json,
│                       parameters.json, manifest.json, checksums.json
└── tracking/           tensorboard/, monitor_logs/, validation/, ggf. wandb/
```

Zum Vergleichen zuerst `summary.json` öffnen. `episodes.csv` enthält Fehler,
Haltezeiten, Kollisionen, Einschwingzeit und den größten Drehmomentsprung
mit Schrittindex. `failures.json` lässt sich mit `--cases` erneut laden,
wenn es fehlgeschlagene Fälle gibt. Alte vollständige Runs unter
`robots/conti/models/<ALGO>/<timestamp>/` bleiben erreichbar. Für alte
SAC-Runs bei `testing` ggf. `--algo SAC` oder direkt `--model` verwenden.

- `config_template.py` ist die versionierte Vorlage. `config.py` bleibt lokal.
  Vor dem Wechsel zu oder von älteren Branches mit getrackter `config.py`
  eine Kopie außerhalb des Repos sichern. Fehlende Keys manuell übernehmen.
- `config_baseline.py` enthält die gemeinsame Referenz. Tests und `--smoke`
  verwenden sie unabhängig von lokalen Änderungen.
- `n_train_envs` überschreibt bei Bedarf das `PC`-Preset. Für vier Worker
  z. B. `"n_train_envs": 4,` in die lokalen `Settings` eintragen. Das
  Gesamtbudget ist `timesteps_per_env × n_train_envs`. PPO beendet den Rollout.

## Modell und Policy

Das Training verwendet standardmäßig `assets/continuums_robot.xml` mit sechs
Kugelgelenken (`nq=24`, `nv=18`, `nu=4`). Die Spring-Variante ergänzt axiale
Slides. Beide verwenden 1 ms Physikschritt, zehn Substeps pro Action, maximal
500 Actions bzw. 5 s pro Episode. Das [parametrische Modell](parametric_model.md)
mit fünf kompressiblen Modulen ist separat wählbar und rechnet mit 5 µs.
Seine ursprüngliche Biegesteifigkeit führt unter Eigengewicht zum Kippen.
Für die Kalibrierung gibt es eine [separate Versuchsvariante](../../docs/experiments/conti-upright.md).

Die [Startchecks](#startposen-und-tests) verwenden die versionierte Baseline
und die angegebene XML unabhängig von der lokalen Experiment-Config.

**Reset.** Konstante Startmomente bis 0,075 N·m je Motor. Während 100 ms
müssen TCP-Geschwindigkeit, Winkelgeschwindigkeiten und ggf. axiale
Geschwindigkeiten unter 4 mm/s, 0,05 rad/s und 1 mm/s bleiben. Timeout nach
7 s, maximal acht Versuche bei zufälligen Starts. Feste Fälle werden einmal
versucht. Die Episode beginnt danach. Training sampelt Ziele im Kugelsektor
mit Radius 0,20–0,55 m, Polarwinkel 0,07–π/2 und Startabstand über 0,50 m.
Erreichbarkeit ist damit nicht garantiert.

**Action.** Vier Motoren in Reihenfolge +X, +Y, −X, −Y. Die Actions −1, 0,
+1 ergeben linear 0, 0,05 und 0,1 N·m. Das vorläufige Betriebslimit ist
von der 4,6-N·m-Aktuatorgrenze getrennt. Bei 10 mm Rollenradius und
`gear=-100` entsprechen 0,1 N·m einem idealen Seilzug von 10 N.
Die Slider der nominalen und der Spring-XML verwenden ebenfalls 0–0,1 N·m.
Das separat generierte parametrische Modell behält den vollen Bereich
für die axialen Stresstests.

**Observation.** Die 21 Eingänge der Baseline werden nach dem letzten
Physikschritt ausgelesen. Beim Reset enthält die History bereits die
angelegten Startmomente.

| Key | Datentyp | Reihenfolge und Einheit |
| --- | --- | --- |
| `agent` | 12 × float32 | 4 vorzeichenbehaftete Rollenwinkel relativ zu Home (rad), 4 Winkelgeschwindigkeiten (rad/s), 4 zuletzt angelegte Sollmomente (N·m) |
| `sensors` | 6 × float32 | TCP-IMU im lokalen Frame, Accelerometer XYZ (m/s²), Gyro XYZ (rad/s) |
| `target` | 3 × float64 | Ziel-XYZ im Weltkoordinatensystem (m) |

Home ist die gerade XML-Referenz oder `home_angles_rad`. `dual_imu`
benötigt einen zweiten Messpunkt in der XML mit Accelerometer und Gyro und liefert 27
Inputs. TCP-Istposition, Seilspannung, Istmoment und Magnetometer bleiben
außerhalb der Baseline. Für das neue Action Mapping und die neuen Inputs
müssen Policies neu trainiert werden. Alte Checkpoints behalten die frühere
Belegung.

**Erfolg.** Der TCP bleibt ohne Bodenkollision für 50 volle Intervalle
(0,5 s, 51 Messpunkte) unter 5 cm Zielfehler. Bodenkollision beendet die
Episode als Fehlschlag. Nach 200 Schritten ohne Fortschritt außerhalb des
Zielradius oder am Zeitlimit wird abgebrochen. Der Biegeterm bestraft
pro Modul nur den Überschuss über 45° quadratisch in rad². Das
parametrische Modell hat dort keinen Anschlag. Nominal- und Spring-Modell
behalten ihre bisherigen Kugelgelenkgrenzen. Der historische Key `energy`
misst die Summe quadrierter Action-Änderungen.

```bash
python -m unittest discover -s tests -v
```

[Versuchsideen](../../docs/research/backlog.md) ·
[Biegung und axiale Lasttests](../../docs/decisions/conti-bending.md)
