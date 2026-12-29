# Conti starten

## Top 10 Shortcuts

In der aktiven Projektumgebung direkt eingeben. Im neuen Terminal genügt
`source .venv/bin/activate` im Repo-Root.

| # | Befehl | Funktion |
| --- | --- | --- |
| 1 | `model` · `model 1` · `model run` | Modell ohne Policy im MuJoCo-Viewer öffnen |
| 2 | `sweep` · `sweep --map` · `sweep --view` | Workspace laden, Karte öffnen oder gespeicherte Spur abspielen |
| 3 | `rr` · `rr <timestamp>` | Vollständigen Checkpoint auswählen und Pfad anzeigen |
| 4 | `score` · `tests` | Dieselben 500 Abschlusstests lokal oder im Viewer ausführen |
| 5 | `train --smoke` | Stable-Baseline kurz offline prüfen |
| 6 | `train --arm --smoke` | Parametrischen Arm kurz offline prüfen |
| 7 | `conti-modular-train --smoke --device cpu` | Modularen PPO-Datenweg lokal prüfen; kein Qualitätslauf |
| 8 | `conti-vast start-modular --host vast-profile --repo /srv/lama --device cpu --smoke` | Modularen CPU-Smoke auf einem vorbereiteten SSH-Host starten |
| 9 | `conti-vast status …` · `reconnect …` · `fetch …` | Remote-Sitzung ansehen, verbinden und Run zurückholen |
| 10 | `diagnostics` · `dia 12` | Alle Diagnosefälle oder eine Timeline für Fall 12 ansehen |

**Modell-Shortcuts** · `model` öffnet eine Auswahl. Die ersten beiden Nummern
bleiben fest; danach folgen Checkpoint-Runs (neueste zuerst) und generierte XMLs
aus `assets/`. Nummern ab 3 können sich ändern. Enter ohne Eingabe bricht ab.
Die Auswahl verändert weder `rr` noch die Trainings-Config. Die bisherigen
Befehle `conti-view`, `conti-view --arm` und `conti-view --run` bleiben gültig.

| Befehl | Wirkung |
| --- | --- |
| `model -l` | Modellauswahl anzeigen, ohne den Viewer zu öffnen |
| `model 1` | Parametrischen Versuchsarm wie bei `train --arm` öffnen |
| `model 2` | Modell und Motorgrenzen aus der lokalen Config öffnen |
| `model run` | Gespeichertes Modell des mit `rr` gewählten Runs öffnen |
| `model robots/conti/arm_example.json` | Modell aus einer Arm-Parameterdatei öffnen |
| `model datei.xml` | Eigene XML mit den darin gespeicherten Motorgrenzen öffnen |
| `python -m robots.conti.settings --rewards` | Lokale Reward-Gewichte und Replay-Namen anzeigen |

**Weitere Session-Shortcuts** · `rr`-Auswahl und Abspieltempo gelten für das
aktuelle Terminal. `speed 05` setzt 0,5×, `speed 1` setzt 1×; `speed` zeigt
den aktuellen Wert.

| Befehl | Wirkung |
| --- | --- |
| `rr <timestamp>` | Bestimmten vollständigen Run auswählen und Pfad ausgeben |
| `speed` | Aktuelles Abspieltempo anzeigen |
| `speed 05` · `speed 1` | Abspieltempo für dieses Terminal auf 0,5× oder 1× setzen |
| `diagnostics 05` | 20 Diagnosefälle mit 0,5×-Tempo im Viewer ansehen |
| `dia 12 05` | Timeline für Fall 12 mit 0,5×-Tempo öffnen |
| `score` · `tests 05` | 500 feste Abschlusstests ohne bzw. mit Viewer ausführen |

**Zum Abgleichen mit dem echten Roboter** im MuJoCo-Viewer rechts unter
**Control** die vier Sollmomente in N·m einstellen. Die Reihenfolge ist
`+X`, `+Y`, `−X`, `−Y`. Änderungen gelten nur im Fenster. Nach Änderungen an XML
oder Config den Viewer neu starten. Ohne installierten Shortcut öffnet
`python -m robots.conti.view --arm` den parametrischen Versuchsarm.

**Logs lesen** · Unter `tracking/monitor_logs/` enthalten [`check.txt` und
`train.txt`](#monitor-logs-lesen) ausgerichtete Spalten und eine Leerzeile je Validierung.

Für neue **Arm-Runs** verwenden `score` und `tests` die 500 Fälle neben dem
Checkpoint. Ältere Arm-Runs ohne Voxelkarte unterstützen nur Diagnosen.
[Modellparameter und Segmentmodell](parametric_model.md)

`05` = 0,5×, `025` = 0,25×, `2` = 2×. Auch `0.5` und `0,5` funktionieren.
Ein angehängtes Tempo gilt nur für diesen Aufruf. Run und Standardtempo
gelten pro Terminal-Sitzung. Ohne Auswahl gilt der neueste vollständige
Checkpoint unter `logs/conti` (auch Smoke-Runs). Nach einem neuen Training
mit `rr` zur neuesten Version wechseln. Nur eigene oder vertrauenswürdige
Checkpoints in diesen Ordner legen.

**Einrichtung** · Bei frischem [Setup](../../README.md#setup) werden die
Shortcuts automatisch installiert. In einer älteren aktiven Umgebung einmal
`python -m pip install -e .` ab Repo-Root ausführen. Für Online-Training
einmal `wandb login`. Alle langen Befehle unten funktionieren weiterhin.

[Startposen und Tests](#startposen-und-tests) · [Viewer und Timeline](#einen-run-ansehen) ·
[Modularer PPO auf einem bestehenden SSH-Host](#modularer-ppo-auf-einem-bestehenden-ssh-host) ·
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

## Modularer PPO auf einem bestehenden SSH-Host

`conti-vast start-modular` startet `robots.conti.modular_train` in einer
abgetrennten `tmux`-Sitzung über einen bereits eingerichteten SSH-Host. Es
erzeugt keine Instanz und kopiert keinen Checkout. Auf dem Host müssen der
passende Branch, `tmux`, der Projekt-Checkout und dessen `.venv` mit den
Projekt-Abhängigkeiten bereits vorhanden sein. Für CUDA braucht die `.venv`
CUDA-fähiges PyTorch sowie das optionale `.[warp-check]`-Extra.
`--host` ist ein SSH-Config-Alias; Zugangsdaten bleiben in SSH-Konfiguration
und Agent.

Der kurze CPU-Smoke verwendet die reduzierte Smoke-Config. Er prüft die
Pipeline, nicht die Policyqualität. Der MuJoCo-Warp-Backend mit CUDA Graph ist
integriert und wurde mit 2, 640, 1600 und 3200 Welten auf endliche Zustände
geprüft. Ein gemessener Startzustand stimmt nach Force-Refresh über 100
Physikschritte mit der CPU-Referenz überein; maximale Sensorabweichung war
0,0013 m/s². Der erste 40k CUDA-Trainer-Smoke fand einen Fehler in der
Biege-Strafskalierung (Grad statt Radiant). Nach der Korrektur liefen ein
weiterer 40k-Smoke und ein vollständiger Lauf mit 10.000.000 Transitions,
1600 Welten, 25 Rollout-Schritten und Seed 42. Der gespeicherte Checkpoint
wurde lokal auf CPU gegen dieselbe 8-Fall-Testbank replayt: 7/8 Erfolge,
ein Timeout, kein Floor-Fehler. Der 10M-Checkpoint wurde danach auf beiden
CPU-Backends über alle acht gehaltenen Fälle geprüft: CPU-MuJoCo und Warp-CPU
waren in den festgelegten numerischen Grenzen replay-parallel. Der Warp-CPU-
Lauf dauerte rund 36 Minuten. Details, Fallzahlen und Grenzen stehen im
[G-Bericht](../../docs/experiments/conti-vast-g.md). Es bleibt ein einzelner
Simulationslauf, keine CUDA-Messung und keine Freigabe der Policyqualität.

`conti-modular-compare` führt einen festen Mehrseedvergleich aus. Er benutzt
für alle Seeds dieselbe checksum-gebundene Bank, vergleicht Qualitätsmetriken,
Laufzeit und optionale belegte Tarife und replayt jeden Checkpoint auf den
ausgewählten Physikbackends. Es prüft, dass angeforderte, gemeldete und
gespeicherte Episodenzahlen pro Replay übereinstimmen. Das Replay-Paritätsgate
ist separat von der Policyqualität. `--test-episodes N` begrenzt nur die
Replay-Testfälle für einen lokalen Smoke; ohne Flag werden alle gespeicherten
Testfälle verwendet.

```bash
conti-modular-compare \
  --bank logs/conti/<run>/results/goal_bank.npz \
  --seeds 41 43 47 --train-backends mujoco-cpu warp-cuda \
  --replay-backends mujoco-cpu warp-cuda \
  --output-dir logs/conti/modular-comparison-20261229
```

```bash
conti-vast start-modular \
  --host vast-profile --repo /srv/lama \
  --session conti-cpu-smoke --device cpu --smoke

conti-vast status --host vast-profile --session conti-cpu-smoke
conti-vast reconnect --host vast-profile --session conti-cpu-smoke
```

Für ein vollständiges Training beträgt das Standardbudget 10.000.000
Transitions. `--device` wählt das Gerät für Policy und PPO-Optimizer;
`--physics-backend` wählt `mujoco-cpu` oder `warp`, `--physics-device` wählt
`cpu` oder `cuda`. Die drei Einstellungen sind unabhängig. `auto` erhält das
bisherige Verhalten: CUDA-Policy wählt Warp auf CUDA, CPU-Policy wählt
MuJoCo-CPU. `physics_backend=warp` mit `physics_device=cpu` nutzt Warp-CPU;
MuJoCo-CPU erfordert `physics_device=cpu`. Ältere JSON-Konfigurationen ohne
`physics_device` lesen sich weiter mit `auto`.

CPU-MuJoCo, Warp-CPU und Warp-CUDA verwenden denselben Policy-Rolloutvertrag.
CPU-Physik wird für den Torch-Rollout über eine CPU-zu-Policy-Device-Grenze
adaptiert; Warp hält Physik intern auf dem Backendgerät und gibt Rolloutdaten
auf dem Policygerät aus. Action-Skalierung, Erfolgs-/Timeoutsignale und
Reward-Terme verwenden gemeinsame Funktionen. Bereits gespeicherte
`policy.npz`-Checkpoints bleiben mit ihrer Normalisierung ladbar.

Bei CUDA-Policy gelten außerhalb von `--smoke` weiterhin 640 Welten, 25
PPO-Schritte und Minibatches zu 2000; diese Werte lassen sich mit
`--num-envs`, `--n-steps` und `--batch-size` überschreiben. Der dokumentierte
10M-Lauf setzte 1600 Welten ausdrücklich. W&B wird nicht verwendet; Metriken
und Laufereignisse bleiben lokal unter `tracking/`.

```bash
conti-vast start-modular \
  --host vast-profile --repo /srv/lama \
  --session conti-cpu-full --device cpu --total-timesteps 10000000
```

Eine gemessene Bank kann ihren teuren Remote-Scan überspringen. Der Launcher
prüft lokal Bank- und Checkpoint-Hashes und lädt nur die Bank mit der
erforderlichen Provenienz hoch. Die modulare Aktion ist auf 5 mN·m begrenzt;
das Profil behält sein physisches Motorlimit von 0,2 N·m.

```bash
conti-vast start-modular \
  --host vast-profile --repo /srv/lama \
  --session conti-gpu-smoke --device cuda \
  --total-timesteps 40000 --num-envs 1600 --n-steps 25 --batch-size 2000 \
  --reuse-bank /path/to/checked-run/results/goal_bank.npz
```

Die Auswahl kann getrennt erfolgen, etwa CPU-Policy und Warp-Physik auf CPU:

```bash
conti-vast start-modular \
  --host vast-profile --repo /srv/lama \
  --session conti-warp-cpu-smoke --device cpu \
  --physics-backend warp --physics-device cpu --smoke
```

Optional ersetzt `--config PATH` die versionierte
`robots/conti/modular_torch_config.json`. Die Ausgabe nennt eine Run-ID wie
`20261229-120000-modular-torch` und den Remote-Pfad. `status` zeigt den
`tmux`-Zustand und die letzten 40 Zeilen. `reconnect` hängt das aktuelle
Terminal an dieselbe Sitzung.

**Vollständigen Run zurückholen.** `fetch` erkennt die modulare Run-ID und
überträgt `checkpoint/`, `results/`, `tracking/` und `run_manifest.json`. Vor
der lokalen Veröffentlichung prüft es die SHA-256-Werte aller im Manifest
gelisteten Dateien. Es akzeptiert sowohl ein vollständiges Run-Bundle als auch
einen konsistenten, noch laufenden Snapshot mit `latest_policy.npz`, Goal-Bank,
resolved config und Tracking. Bei einem Snapshot mitten im Datei-Update schlägt
die Hashprüfung fehl; `fetch` kann nach dem nächsten PPO-Update erneut laufen.
Das vollständige Run-Bundle ist für die feste Zielmenge nötig.

```bash
conti-vast fetch --host vast-profile \
  --remote-run /srv/lama/logs/conti/20261229-120000-modular-torch
```

Den zurückgeholten Policy-Checkpoint lokal mit der gespeicherten Test-Bank
prüfen:

```bash
read -rp 'Lokalen Fetch-Ordner eingeben: ' FETCHED
python -m robots.conti.modular_train --eval-only "$FETCHED/checkpoint/policy.npz" --device cpu
```

**Handoff zu #23/#24.** Ein ausgewählter modularer Checkpoint wird als
`checkpoint/policy.npz` samt eingebetteter Normalisierung und Metadaten
übergeben. Dazu gehören die passende `resolved_config.json`, `robot.xml`,
`manifest.json` und der aufgezeichnete Code-Stand. Der Besitzer der
Validation- und 500-Fall-Auswahl stellt seine Zielbank bereit und bleibt für
Auswahl und Abnahme zuständig. `--eval-only` vergleicht den Checkpoint mit
der im selben Run gespeicherten Test-Bank; es ersetzt diese externe Auswahl
nicht.

**Zerstörungstimer.** Direkt nach dem Erstellen der Instanz die von Vast
zurückgegebene numerische ID einsetzen. Der lokale Timer wird mit
`systemd --user` und `Persistent=true` eingerichtet. Er prüft, dass der Timer
aktiv ist, und zerstört genau diese ID spätestens nach 5 h 40 min. Die
Rechnung hält $1 für Transfer und eine zusätzliche Abrechnungsstunde zurück,
bei maximal $0,60 pro Stunde einschließlich Speicher und $5 Gesamtbudget.
Bei einem vorübergehenden API-Fehler versucht der Dienst die Zerstörung alle
60 s erneut.

```bash
conti-vast arm-destroy --instance-id 12345678
systemctl --user status conti-vast-destroy-12345678.timer
```

Der Befehl verlangt bereits aktivierten User-Linger; er ändert diese
Einstellung nicht. Der Timer läuft unabhängig vom Terminal und bleibt über
Neustarts vorgemerkt. Ein ausgeschalteter oder offline bleibender lokaler
Rechner kann die Zerstörung dennoch verzögern; der Timer garantiert während
eines Ausfalls keine harte Kostenobergrenze.
Vast-API-Key und SSH-Zugangsdaten werden nicht in den Checkout kopiert.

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

# Gespeichertes Modell von Hand bewegen, ohne Policy
rr "$RUN"
conti-view --run
```

`--speed` ändert nur die Wiedergabe. Die Simulation behält ihren Control Step.
Für den Export auf Linux ohne Display funktioniert bei verfügbarem EGL z. B.
`MUJOCO_GL=egl python -m shared.render conti --timestamp "$RUN" --mode timeline`.

Im nativen Replay zeigt der Viewer eine Kopie des aktuellen Zustands.
Slider und Mauskräfte ändern den Policy-Lauf dadurch nicht. Für manuelle
Eingriffe `conti-view --run` verwenden. Replay und `conti-view` wählen
auf Wayland mit verfügbarem X11 automatisch X11. Eine explizite Einstellung
von `PYGLFW_LIBRARY_VARIANT` hat Vorrang.

**Timeline** öffnest du über den ausgegebenen Link zu `timeline.html`.
Die Datei enthält die Bilder und vollständigen Kurven der vier Sollmomente,
ihrer Änderungen und des TCP-Zielabstands. In eine Kurve klicken oder den
Cursor ziehen. Leertaste startet und pausiert, ← und → wechseln den Schritt.
Der Peak-Button springt zur größten absoluten Drehmomentänderung. Schritt 0 ist
die eingeschwungene Startpose. Beim Spulen läuft keine neue Simulation.

**Rewards** unter den Kurven aufklappen. Die Tabelle zeigt das gespeicherte
Gewicht und den bereits gewichteten Beitrag jedes Terms am Cursor. Unter
**Reward trace** einen Term, den gesamten Schritt-Reward oder die Summe bis
zum Cursor wählen. **Episode total** bleibt die ungekürzte Summe der ganzen
Episode. Alle Werte sind unnormalisiert und undiskontiert. Schritt 0 ist
der Reset ohne Reward.

`trajectory.npz` enthält die Messwerte und MuJoCo-Zustände ab Reset. Neue
Exporte enthalten zusätzlich `reward`, `episode_return`, `reward_components`
und `reward_names`. Zeile 0 enthält Nullen zur Ausrichtung auf das Startbild.
Für ältere HTML-Dateien die Timeline mit `dia` neu erzeugen.

## Tests im Viewer

`diagnostics` zeigt die 20 Diagnosefälle (IDs 1–20) mit der XML und Config des
gewählten Checkpoints. Die Fälle sind für das Nominalmodell, die Spring-Variante
und `train --arm` separat vermessen. `tests` zeigt die 500 festen Abschlusstests (IDs 0–499).
Fallnummer, ID und Tempo stehen im Viewer. Beim Schließen endet die Serie.
Bereits abgeschlossene Fälle stehen im Teilbericht. Der gerade laufende
Fall zählt nicht. Beide Befehle nutzen denselben Evaluator wie `score`.

Das Tempo bleibt pro Aufruf fest. Für Speed-Slider, Pause und Zurückspulen
öffnet `dia 12 05` die [Timeline](#einen-run-ansehen) für Diagnosefall 12
mit halbem Tempo. Ohne Desktop steht der HTML-Pfad im Terminal. Eine
Smoke-Episode dauert höchstens 80 ms. Mit `diagnostics 002` sind das bis
zu vier Sekunden pro Fall.

## Einzelne Fälle prüfen

Für frei gewählte JSON-Dateien oder genau einen Fall im nativen Viewer
stehen die langen Befehle zur Verfügung. Die Diagnosefälle unten verwenden
die gespeicherte Physik des Checkpoints.

```bash
read -rp 'Run-Zeitstempel eingeben: ' RUN
DIAG="$(mktemp -d)/conti-diagnostics.json"
python -m robots.conti.diagnostics --model "logs/conti/$RUN/checkpoint/best_model.zip" --output "$DIAG"

# Diagnosefall 7 im Viewer, Lastwechsel von +X nach −X
python -m robots.conti.testing --timestamp "$RUN" --cases "$DIAG" --replay-case 7 --speed 0.25

# Fall 42 aus dem Abschlusstest im Viewer
python -m robots.conti.testing --timestamp "$RUN" --replay-case 42 --speed 0.25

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
| Arm | 0° | 452,27 mm | 484,89 mm | 32,62 mm |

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
| `validation/success_rate` | Arm mit 40 Episoden alle 30.000 Vector Steps, Nominalmodell mit 20 alle 15.000 |
| `validation/fixed_success_rate` · `validation/random_success_rate` | Arm mit je 20 festen und wechselnden Fällen |
| `selection/success_rate` | Gewinner der erweiterten Arm-Validierung auf 100 separaten Fällen |
| `test/success_rate` | Anteil erfolgreicher Fälle am vollständigen 500er-Test, inklusive fehlgeschlagener Resets im Nenner |
| `test/cases`, `test/successes`, `test/suite_version`, `test/suite_sha256` | Stichprobe, Erfolge und Identität des Testsatzes |
| `partial_test/*` | Teiltests und Diagnosen, getrennt vom vollständigen Ergebnis |

Der Arm wählt nach Erfolgsquote, das Nominalmodell nach mittlerem Return.
Nur Training aktualisiert `VecNormalize`. Evaluation und Replay verwenden
eingefrorene Statistiken, dieselbe XML und die gespeicherte Config. Neue
Checkpoints prüfen alle vier Dateien gemeinsam. Fehlt vor Trainingsende
eine Validierung, validiert der Arm den letzten Stand einmal.

**Die 500 Fälle bleiben dem Abschlusstest vorbehalten.** Im nominalen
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

- [`config_template.py`](config_template.py) gruppiert die Gewichte mit Formeln,
  die Episodengrenzen, Roboterparameter, Sensoren, den Reset und das Training.
  `config.py` bleibt lokal. `python -m robots.conti.settings --rewards` liest
  auch ältere vollständige Configs ohne Änderungen. Bei `train --arm`
  überschreibt `arm.py` unter anderem das Biegegewicht mit 100.
  Vor dem Wechsel zu oder von älteren Branches mit getrackter `config.py`
  eine Kopie außerhalb des Repos sichern. Fehlende Keys manuell übernehmen.
- `config_baseline.py` enthält die gemeinsame Referenz. Tests und `--smoke`
  verwenden sie unabhängig von lokalen Änderungen.
- `n_train_envs` überschreibt bei Bedarf das `PC`-Preset. Für vier Worker
  z. B. `"n_train_envs": 4,` in die lokalen `Settings` eintragen. Das
  Gesamtbudget ist `timesteps_per_env × n_train_envs`. PPO beendet den Rollout.

## Monitor-Logs lesen

Nach jeder Validierung und am Trainingsende entstehen unter
`tracking/monitor_logs/` zwei Texttabellen. In VS Code den Zeilenumbruch
bei Bedarf mit `Alt+Z` ausschalten. Die SB3-Dateien `*.monitor.csv` bleiben
unverändert.

- **`check.txt`** nummeriert die gewerteten Episoden je Eval in der Reihenfolge
  von `tracking/validation/evaluations.npz`. Schnellere Worker können weitere
  Episoden abschließen. Diese stehen nur in den CSVs. Bei nicht eindeutigem
  Return und gleicher Länge stehen fehlende Zusatzwerte als `—` in der
  Tabelle. Ohne `evaluations.npz` sind nur ungruppierte Rohzeilen verfügbar.
- **`train.txt`** zählt die abgeschlossenen Trainingsepisoden fortlaufend.
  Die Summe der Episodenlängen pro Worker ergibt den Vektorschritt am Ende
  der Episode. Die Eval-Grenzen stammen aus den gespeicherten Transitions.
- **`Lokal`** zählt ab 1 je Worker. **`Zeit_s`** misst die Zeit seit dessen
  Monitorstart. **`Delta_a²`** ist die Summe der quadrierten Action-Änderungen
  des letzten Schritts. **`Return`** umfasst die ganze Episode.

Bestehende Runs lassen sich nachträglich formatieren. Mit `--output` bleiben
auch die Texttabellen außerhalb des Runs.

```bash
read -rp 'Run-Zeitstempel eingeben: ' RUN
python -m robots.conti.monitor "logs/conti/$RUN" --output "$(mktemp -d)"
```

Für die Rohdateien in VS Code bietet [Rainbow CSV](https://marketplace.visualstudio.com/items?itemName=mechatroner.rainbow-csv)
über `Strg+Umschalt+P` den Befehl **Virtual Align CSV Columns**. Er richtet
nur die Anzeige aus. Für die erste Metadatenzeile `rainbow_csv.comment_prefix`
auf `#` setzen.

## Parametrischer Arm

```bash
model 1
model robots/conti/arm_example.json
python -m robots.conti.run --arm robots/conti/arm_example.json --prepare-only
```

Ohne JSON nutzt die Vorbereitung das aktuelle fünfmodulige Profil mit 0,2 N·m
maximalem Sollmoment je Motor. Eine Parameterdatei überschreibt die angegebenen
Werte. `max_control_torque_nm` ist das maximale Sollmoment je Motor.
`goal_distance` ist der Erfolgsradius. `--goal-mm` kann ihn direkt übersteuern.
`arm_example.json` beschreibt vier Module à 120 mm mit gemischter Elementzahl,
0,009 N·m je Motor und 40 mm Zielradius. Berichte und Viewer verwenden den
Limitwert des jeweils geladenen Modells. Die 45° je Modul wirken ausschließlich
als Reward-Penalty, nicht als Anschlag.

`--prepare-only` löst gemessene Belegung, Grid und Startposen auf, ohne PPO,
Tests oder W&B. `--workspace PATH` verlangt exakt passende Physik, Armlänge
und Zielradius. `--reuse PATH` übernimmt bei gleicher Gesamtlänge gemessene
Zellen ausdrücklich als Transfer. Bei geänderter Physik werden 20 Startposen
neu gemessen; die Zellen behalten ihre Ursprungsmodell-ID und zählen nicht als
Messung unter der Zielphysik. `--resweep` erzwingt neue Messspuren, auch wenn
ein Cache-Treffer existiert. `--edge-mm` und `--goal-mm` ändern Raster
beziehungsweise Zielradius. `--sweep-workers` setzt parallele Messprozesse,
standardmäßig vier.

`train --arm` ohne Workspace-Schalter behält den Stable-Pipelinepfad mit
separat gemessenen Trainings- und Validierungszielen bei. Die Workspace-Seite
erzeugt dabei keine Voxelziele oder Splits; voxelbasiertes Armtraining gehört
zur Validation-Seite.

Für das Viermodul-Beispiel reichen 20 gemessene Starts bei 50 mm Zielradius
plus 5 mm Abstand nicht als Garantie für alle zentralen Zellen. Das Beispiel
verwendet deshalb 40 mm. `--imu-boundary` liegt zwischen 1 und `n−1`. Beim
Fünfmodul-Profil sind das 1 bis 4. Die Option ergänzt eine zweite IMU hinter
dem gewählten Modul.

## Arbeitsraum und Sweeps

`sweep` löst einen modell- und rastergebundenen Workspace auf. Bei einem
frischen Cache misst es mit dem geladenen Armmodell sieben Rohspuren neu:
vier V3.1-Dreiecke (slow/fast × shared/independent) und drei reproduzierbare
V3.4 Random-Bursts mit Seeds 20261231–20261233. Standardprofil ist der
fünfmodulige Arm mit 0,2 N·m je Motor. Die Messung läuft standardmäßig mit
einem separaten MuJoCo-Worker bei nice +15, BLAS=1 und RAM-Wartegrenze 1,5 GB.
Zwanzig passende Startposen werden geladen oder separat gemessen.

**Nützliche Sweep-Optionen**

| Befehl | Wirkung |
| --- | --- |
| `sweep` | Passenden Workspace auflösen; mit gültigem Raw-Cache ohne Neumessung |
| `sweep --reuse` · `sweep --reuse PATH` | Letzten passenden Workspace oder genau den angegebenen übernehmen |
| `sweep --workspace PATH` | Genau dieses passende Workspace-Artefakt verlangen |
| `sweep --edge-mm 5` | Raw-Cache mit 5-mm-Raster neu auswerten, ohne MuJoCo neu zu starten |
| `sweep --force` | Sieben Rohspuren trotz passendem Cache neu aufnehmen |
| `sweep --workers 4` | Vier getrennte Worker für Rohmessungen und fehlende Startposen verwenden |
| `sweep --map --folder PATH` | Karte für einen bestimmten Workspace-/Spurordner öffnen |
| `sweep --view --trace slow_shared --speed 05 --folder PATH` | Gespeicherte Spur mit 0,5×-Tempo abspielen |

`--reuse` und `--workspace` sind alternative Auswahlwege. `--edge-mm` ohne
passenden Raw-Cache startet zuerst die nötige Messung. `--force` ersetzt den
Raw-Cache-Verweis erst nach Abschluss aller sieben Spuren. Legacy-Replays wie
`sweep full45 05 --folder logs/conti/arm-v2` bleiben verfügbar.

Der versionierte Raw-Cache unter `logs/conti/workspaces/raw-v3.5/` wird anhand
des effektiven XML-Hashes geprüft. `sweep --force` nimmt alle sieben Spuren
neu auf und setzt den Raw-Cache-Verweis erst nach Abschluss. `--edge-mm`
wertet denselben Raw-Cache mit einem anderen Raster erneut aus, ohne die
Physik zu simulieren. Für gleichbleibende Physik bleibt der Raw-Cache über
Aufrufe erhalten. Die Workspace-Datei enthält vier benannte Layer:
`measured_cells`, `rotated_cells`, `hull_cells` und
`workspace_cells`. Die direkte Messung bleibt getrennt; die finale
Trainingsbelegung ist die deduplizierte Vereinigung aus center-geprüfter
Messung und Hülle. Rotierte und Hüllenzellen sind als Schätzungen markiert.
Die Hülle nutzt `r=hypot(x,y)`, 1°-Polar-Bins, PCHIP innen und adaptiven
PCHIP außen mit vier zusätzlichen Stützstellen, 9 mm Pad und
`qpos_spring`-Länge bei g=0. Leere Polar-Bins bleiben leer. Zellzentren der
Schätzung und des finalen Workspace bleiben innerhalb L. Der Workspace
enthält keine Split-Zuordnung und ändert keine Trainingsziele.

Die interaktive Karte zeigt Höhe gegen Achsabstand, signiertes XZ und
Draufsicht XY auf festen Millimeterachsen. Ihre Layer-Schalter bewahren die
gemessene, rotierte, geschätzte und finale Belegung getrennt. V2-Aufnahmen wie
`full45` und `arc` bleiben als native MuJoCo-Replays verfügbar.

```bash
sweep
sweep --force
sweep --edge-mm 5
sweep --map
sweep --view --trace slow_shared --speed 05
sweep full45 05 --folder logs/conti/arm-v2
python -m robots.conti.run --arm --prepare-only
python -m robots.conti.run --arm --resweep --prepare-only
```

Der explizite Viewer-Pfad akzeptiert weiterhin `sweep full45 05`,
`sweep arc 05` und `--folder`. `--workers` bei `sweep` sowie
`--sweep-workers` bei `train --arm --prepare-only` steuern die Zahl der
separaten Messworker; Standard ist 1. `--workspace PATH` verlangt ein
passendes Artefakt. `--reuse PATH` bewahrt Übertragungs-Provenienz. Das
gebündelte `workspace_v2.json` bleibt ein historischer 10-mN·m-Vergleich,
kein Ersatz für die 0,2-N·m-Rohmessungen. Messwerte und Reproduktion stehen
im [V3.5-Experimentbericht](../../docs/experiments/conti-workspace-v35.md).

Sweep V3 vergleicht den dichten 0–45°-Referenzsektor, unabhängige Richtungen
außerhalb des Sektors und dynamische Mix4-Lastwechsel mit Rotations- und
Hüllennäherungen. Er schreibt in einen separaten Experimentordner und ändert
keine Trainingskarte. Die RAM-Schranke pausiert bei weniger als 1 GB
verfügbarem Speicher; `--resume` setzt einen unterbrochenen Ordner fort.

```bash
python -m robots.conti.sweep_v3 --source logs/conti/workspaces/4947a9680f606c169c20 \
  --out logs/conti/experiments/sweep-v3-MESSUNG
python -m robots.conti.sweep_v3 --source logs/conti/workspaces/4947a9680f606c169c20 \
  --out logs/conti/experiments/sweep-v3-MESSUNG --resume
python -m robots.conti.sweep_v3 --out logs/conti/experiments/sweep-v3-MESSUNG --analyze-only
```

`comparison.html` zeigt gemessene Voxel, Halteindizien und geschätzte
Zusatzvoxel getrennt. Nur direkt beobachtete V3-Zellen gelten als unabhängig
bestätigt; Rotationen, Interpolation und Hüllenfüllung sind Vergleichsprofile.

## Sweep V3.1 · 2D-XZ-Messung

V3.1 misst M1/M3 als gegenüberliegendes Paar und setzt M2=M4 auf variable
Vorspannungsstufen von 0 bis 100 %. Pro Stufe durchlaufen langsame und schnelle
Dreiecke die volle vorzeichenbehaftete Differenz; unabhängige Läufe variieren
zusätzlich den gemeinsamen Zug. Eine reproduzierbare Zufallsfolge mit Seed
20261227 ergänzt variable Rampen. Der Lauf nutzt ausschließlich die vorhandene
0,2-N·m-XML und 2D-XZ-Physiksimulation. Er schreibt in einen separaten
Experimentordner und ändert weder RL-Ziele noch V2/V3-Daten.

Jede Spur speichert die TCP-Punkte beider Seiten und Motorbefehle. Die
Vergleichskarte zeigt signierte XZ-Messungen, |x|-Faltung und eine Rotation
des gemessenen radialen Höhenprofils als getrennte Ebenen. Die innere und
äußere Kontur werden pro tatsächlich belegtem 1°-Polar-Bin bestimmt. Leere
Winkel bleiben leer. Eine einstellbare Erweiterung bis 30 mm und die daraus
entstehenden Zellen sind als Schätzung markiert. Seitenabweichung, obere
Lücke bei r=20–75 mm und z=420–500 mm, äußerer Bereich ab 350 mm und Laufzeit
werden separat ausgewiesen.

Die kontinuierlichen Spuren enthalten keine Halteplateaus. Sie liefern daher
keine Halte- oder Stabilitätsindizien.

```bash
python -m robots.conti.sweep_v3_1 \
  --source logs/conti/workspaces/4947a9680f606c169c20 \
  --v3-source logs/conti/experiments/sweep-v3-20261227-1620 \
  --out logs/conti/experiments/sweep-v3.1-MESSUNG
python -m robots.conti.sweep_v3_1 --out logs/conti/experiments/sweep-v3.1-MESSUNG --resume
python -m robots.conti.sweep_v3_1 --out logs/conti/experiments/sweep-v3.1-MESSUNG --analyze-only
```

Ein einzelner CPU-Worker erhält `nice +15`; BLAS-Threads sind auf eins
begrenzt. Der RAM-Wächter pausiert bei weniger als 1 GB verfügbarem Speicher.
Rohspuren und Manifest werden atomar geschrieben, sodass `--resume` nach einer
Unterbrechung fortsetzt.

## Gepaarter Random-2D-Vergleich

`sweep_v3_1_random` vergleicht den alten Random-Generator, M1- und M3-
Einmotorvarianten, ein feines Low-Preload-Raster und schnelle unabhängige
Rampenziele. Jedes Verfahren fährt 2.000 Control-Schritte mit drei gleichen,
gepaarten Seeds. Es zeigt direkt gemessene XZ-Zellen, neue Zellen gegenüber
den langsamen/schnellen V3.1-Spuren, nach Rotation geschätzte 3D-Voxel,
Lückenzellen, Außenrand und Seedstreuung. Die Vergleichskarte verwendet feste
Achsen; alle 3D-Rotationen bleiben Schätzungen.

```bash
python -m robots.conti.sweep_v3_1_random \
  --source logs/conti/experiments/sweep-v3.1-20261227-174400 \
  --out logs/conti/experiments/sweep-v3.1-random-MESSUNG \
  --budget 2000 --seeds 20261228 20261229 20261230 --min-free-gib 1.5
python -m robots.conti.sweep_v3_1_random \
  --out logs/conti/experiments/sweep-v3.1-random-MESSUNG --resume
python -m robots.conti.sweep_v3_1_random \
  --out logs/conti/experiments/sweep-v3.1-random-MESSUNG --analyze-only
```

Die V3.1-Randommessung ergänzt weder RL-Ziele noch V2/V3-Karten.
Methodik, Ergebnisse und Limitationen stehen in den
[Messnotizen](../../docs/experiments/conti-workspace.md#gepaarter-random-2d-vergleich-v31).

Jeder TCP-Punkt innerhalb der oberen Halbkugel zählt; die unterhalb der Base
gemessenen Zellen werden separat ausgegraut und nicht gesampelt. Das besuchte
Voxel ist eine Reachability-Schätzung, kein Nachweis für sicheres Halten.
Jeder Worker zieht jedes Trainingsvoxel einmal pro Zyklus. Rund 25 % werden
auf feste, wechselnde, erweiterte Validierung und Test verteilt. Mehr Details
und historische Ergebnisse stehen in den [Messnotizen](../../docs/experiments/conti-voxels.md).

Alle 30.000 Vector Steps laufen 20 feste und 20 wechselnde Validierungsfälle.
Diese Workspace-Stufe nutzt den regulären Evaluations-Callback. Das Ranking der
besten drei Checkpoints und der 500er-Test für den Gewinner gehören zum
aufbauenden Validation-Branch. `--skip-test` lässt den Abschlusstest aus.

Für künftige Validierungen mit aktualisiertem Code zeigen die Episode-Felder
`reset_max_bend_deg`, `over_limit_at_reset` und `crossed_limit_from_within`,
ob ein Peak über 45° schon im Reset vorlag oder erst nach der ersten Action
entstand. Aggregierte `bending`-Werte werden in `eval-*.json` und `summary.json`
gespeichert. Die sechs vorliegenden Evaluationen enthalten diese Felder noch
nicht. Bei 125 von 127 Episoden mit Peak über 45° lag der Reset bereits über
der Schwelle. Daraus folgt keine Kausalbehauptung über die Policy.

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
