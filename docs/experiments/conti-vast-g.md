# Issue #27 · G: CUDA Warp/Torch-PPO-Smoke

**Stand 29.12.2026 ·** Experimenteller Viermodulpfad `four_module_glass_trial`.
Der einzelne entfernte 10M-Lauf prüfte Ausführung, Export und Replay. Der
gespeicherte Gewinner wurde nachträglich vollständig über alle acht gehaltenen
Testfälle zwischen CPU-MuJoCo und Warp-CPU verglichen; diese Replay-Parität
bestand. Der Lauf misst weiterhin weder Mehrseed-Policyqualität noch den Preis
eines späteren Vergleichslaufs und ändert den Standard- oder Fünfmodulpfad
nicht. Für Issue-Etappe G gibt es außerdem `conti-modular-compare`: ein festes
Mehrseed-/Backend-Matrix-Protokoll für gemeinsame Testbank, Qualität,
Laufzeit, optionale Tarife und Replay-Parität. Der Kurzlauf dazu wird im
Abschnitt „G3“ protokolliert.

Der folgende G1-Bericht wurde aus dem Recovery-Snapshot übernommen. Die dort
genannten Runner-, Profil- und Ergebnisdateien fehlen im aktuellen Clone und
im Recovery-Verzeichnis; die G1-Zahlen wurden hier nicht erneut ausgeführt.
Der aktuelle Branch verwendet den konsolidierten `modular_train`-Runner.

## Setup und Lauf

- MJCF SHA-256: `53461ea7392af286c256b4b8cd339beddb7ea5ca7f74e29b8771e950969f0f7e`.
- Seed 613; Starts `zero`, `moderate_symmetric`, `asymmetric`; Targets
  `asymmetric`, `asymmetric`, `zero`.
- Beobachtung 12 Motor + 6 TCP-IMU + 3 Target; 4 Aktionen, linear auf die
  kompilierte N·m-Range abgebildet. Keine Normalisierung.
- PPO: Horizon 4, ein Update, ein Epoch, Minibatch 6: 3 Welten × 4 Schritte
  = 12 Übergänge; zwei endliche Minibatches.
- Verifizierter EU RTX 4080S, Torch `2.9.1+cu128`, MuJoCo 3.4.0,
  MuJoCo-Warp 3.5.0, Warp 1.11.0, NumPy 2.4.0, Python 3.12.3. Gewähltes
  Gerät `cuda:0`, `cuda_graph=true`; Torch CUDA und Warp `cuda:0` waren im
  Remote-Preflight verfügbar.

Der erste Remote-Smoke traf auf einen CUDA-Backendfehler: Bool-
`scatter_reduce_` wurde vom installierten Torch-Kernel nicht unterstützt.
Die Floor-Kontaktaggregation wurde auf Int32-`scatter_add_` mit booleschem
Ergebnis umgestellt. Der korrigierte Bundle-Hash wurde geprüft und derselbe
Host führte den Smoke erfolgreich aus. Danach wurde zusätzlich der leere
Kontaktpufferpfad auf booleschen Rückgabewert korrigiert und lokal getestet;
dieser kleine Nachfix lief nicht nochmals auf CUDA.

## Ergebnis

Der GPU-Lauf endete `finite_smoke_complete`. Ein vierstufiger deterministischer
Probe für dieselben drei Starts war finite. Das exportierte `policy.npz`
wurde lokal mit `allow_pickle=False` geprüft und zweimal acht Schritte auf
CPU-MuJoCo abgespielt; beide JSON-Replays waren identisch und alle Werte
finite.

| Paarvergleich, erste 4 Schritte | Maximaler Absolutfehler |
| --- | ---: |
| deterministische Aktion, CUDA Warp vs. CPU MuJoCo | `2.23e-5` |
| TCP-Zielabstand vor Schritt | `2.38e-7 m` |
| TCP-Zielabstand nach Schritt | `2.68e-7 m` |

Dies sind kurze Gerätevergleichswerte ohne Abnahmetoleranz oder Qualitätsclaim.
Der strenge C2-Gate-Status bleibt `tolerance_failed`; G ist kein C2-Pass.

Policy-Gewichte SHA-256:
`9f722109e1e14f57821289bd554cb809ae7c0284dedbb5a258cf794d1cf9797d`.
Settled-Start-Fixture SHA-256:
`9ffab5fd2de579f59f7447884300bb79204188d27ba9c4faa6a90ba495ea2549`.
Der G-Profilquelltext hat SHA-256
`fbe9b0ef5beb0a34a646980e85277d0ede7083b4d6dc44a472afd1f1a3fde7c7`.
`robots/conti/four_module_profile_g_v1.py` ist ein exakter, lokal
vertrauenswürdiger Snapshot dieses Quelltexts. Replay nutzt ihn ausdrücklich
und prüft weiter Profilhash, Profilparameter und XML-Hash; der Remote-Pfad aus
Metadata wird nicht importiert.

Die Reports und Policy liegen ignoriert unter `logs/conti/vast-issue27/` und
gehen bei einem Pull verloren. Der erste Host wurde nach einem lokal
behobenen Bundle-Uploadfehler zerstört. Der Ersatzhost führte den Lauf aus,
danach verifizierte die Vast-CLI null eigene Instanzen; der Guard-Timer ist
aus. G-Gutschrift vor/nach den zwei kurzen Mietversuchen: `$3.947602` / 
`$3.862969` (Differenz `$0.084632`). Mit der vorherigen ungefähren
`$1.05` kumulierten Ausgabe sind es rund `$1.13`.

## G2 · 10M-PPO-Lauf und CPU-Replay

Am 29.12.2026 lief `20261229-125644-modular-torch` auf einer bestehenden
RTX-4090-Instanz. Der Trainings-Pane endete mit Status 0. Das Run-Manifest
meldet `complete=true`; alle zehn gelisteten Dateien passen zu SHA-256. Die
Profil- und XML-Prüfsummen stimmen mit dem lokalen Profil überein:

| Einstellung | Wert |
| --- | ---: |
| Profil / Seed | `four_module_glass_trial` / 42 |
| Übergänge / Updates | 10 000 000 / 250 |
| Welten / Rollout / Batch | 1600 / 25 / 2000 |
| Device / Graph | `cuda:0` / aktiviert |
| Action-Limit / Policyperiode | 0,005 N·m / 10 ms |
| Physikschritt / Substeps | 100 µs / 100 |
| gemeldete Laufzeit / Rate | 2637,37 s / 3791,8 Transitionen/s |
| XML-SHA-256 | `53461ea7392af286c256b4b8cd339beddb7ea5ca7f74e29b8771e950969f0f7e` |
| Profil-SHA-256 | `a5a80d4550f7f5726415779c4cdb8968f9ce1ced2c6884398c81bc002b8553cd` |

Die Config protokolliert Python 3.11.14, Gymnasium 1.2.3, MuJoCo 3.4.0,
NumPy 2.4.0 und PyTorch 2.9.1+cu128. MuJoCo-Warp- und Warp-Versionen stehen
nicht in dieser Run-Config.

Die PPO-Zeit stammt aus `tracking/run.jsonl`; sie ist keine vollständige
Instanzlaufzeit oder Abrechnung. Die Testbank enthielt acht getrennte,
gemessene Zielzellen. Der gespeicherte `final_eval` lief im damaligen Runner
über die CPU-MuJoCo-Umgebung; die Policy war mit dem Warp-CUDA-Backend
trainiert. Das anschließende lokale Replay verwendete dieselbe Testbank und
ebenfalls CPU MuJoCo. Der gesicherte Quelloverlay enthält `modular_train.py`
aus `22ab093`; dort erstellt `_evaluate` standardmäßig `ModularTorchEnv`:

| Testmetrik | Remote `final_eval` (CPU MuJoCo) | lokales Replay (CPU MuJoCo) |
| --- | ---: | ---: |
| Erfolg | 7/8 (87,5 %) | 7/8 (87,5 %) |
| Floor-Fehler / Timeout | 0/8 / 1/8 | 0/8 / 1/8 |
| mittlerer Endfehler | 8,0246 mm | 8,0246 mm |
| p90 Endfehler | 10,9224 mm | 10,9224 mm |
| mittlerer Return | 18,836790 | 18,836790 |
| mittlere `effort_nm2_step_sum` | 0,00495946 | 0,00495946 |
| mittlere Peak-Biegung | 5,05653° | 5,05653° |

Für den CPU-Replay wurde `checkpoint/policy.npz` mit `--device cpu --eval-only`
geladen und auf derselben Checkpoint- und Testbank ausgewertet. Das Replay
umfasste 1152 Zeilen aus acht Episoden. Der maximale Absolutunterschied
zwischen remote gespeichertem `final_eval`-Trace und lokalem CPU-Replay war:

| Trace | Max. Absolutunterschied |
| --- | ---: |
| Beobachtung | 8,5831e-6 |
| Aktion | 1,0729e-6 |
| Reward | 1,4901e-8 |
| Reward-Komponenten | 1,7462e-8 |
| TCP-Position | 2,9802e-8 m |
| Zielposition | 0 m |
| Zielabstand | 8,8476e-9 m |

Goal-Zellen, Startindizes, Episode-Offsets und Done-Flags waren arraygleich.
Die Trace-Differenz ist damit ein CPU-MuJoCo-zu-CPU-MuJoCo-Vergleich. Sie
belegt keine Warp-zu-CPU-Replay-Parität. Es war zudem keine Abnahmetoleranz
für diesen Tracevergleich vorab definiert; die Werte sind Beobachtungen und
kein formales Gate.

Der Run-Konfigurationsdatensatz enthält `code_revision=null`. Das separat
gesicherte Upload-Overlay hat SHA-256
`4594bb0d5c148d38935692999d1565a5c424f3cc47a7583a10cd076588e074b5` und
stimmt für seine vier enthaltenen Dateien bytegenau mit Commit `22ab093`
überein. Das belegt nicht den Hash aller übrigen Remote-Quellen. Der komplette
Run-Ordner, die Operator-Logdatei und das Overlay liegen lokal und ignoriert
unter `logs/conti/vast-issue27/recovered-68745486/`; sie fehlen nach einem Pull.

Nach der Sicherung wurde die bestehende Instanz gestoppt. Vast meldete für
die gesamte Instanz `2,172 USD`: 4,829 GPU-Stunden zu 0,427 USD/Stunde,
4,964 Disk-Stunden zu 0,022 USD/Stunde und 0,2 GB Download für 0,001 USD.
Das umfasst Start, frühere Smokes, Bankaufbau und den 10M-Lauf; es ist kein
isolierter Preis dieses Trainings.

Der Lauf ist ein einzelner Seed mit acht gemessenen Testzellen. Er schließt
weder Mehrseed-Vergleiche noch Benchmarkkosten, Robustheit oder Policyqualität
ab. Die C2-Toleranzabweichung bleibt offen.

## G3 · Automatisierter lokaler Backendvergleich

`python -m robots.conti.modular_compare` trainiert für jeden angegebenen Seed
und Trainingsbackend einen eigenen Checkpoint, wertet ihn auf derselben
gemessenen Testbank mit jedem Replaybackend aus und schreibt `comparison.json`.
Der Bericht trennt Erfolgs-/Fehlermetriken, Laufzeit und Transitionen/s von
einem festen numerischen Replay-Paritätsgate. Kosten bleiben `null`, solange
kein belegter all-in-Stundensatz angegeben wird; angegebene Tarife ergeben
eine Schätzung aus Laufzeit, keine Rechnung. Die Runs protokollieren Git-
Revision, Dirty-Status und SHA-256 des Quellbaums.

Reproduktion des lokalen kleinen Vergleichs (32 PPO-Transitionen je Seed und
Trainingsbackend, ein Replay-Fall aus derselben gespeicherten Testbank; keine
Remote-Instanz):

```bash
env PYTHONPATH=/home/ant/Coding/LAMA_ITW-vast27:/home/ant/Coding/LAMA_ITW/.venv/lib/python3.12/site-packages \
  CUDA_VISIBLE_DEVICES= /tmp/conti-issue27-warp-venv/bin/python -m robots.conti.modular_compare \
  --bank logs/conti/vast-issue27/recovered-68745486/remote-logs/conti/20261229-125644-modular-torch/results/goal_bank.npz \
  --seeds 41 43 --train-backends mujoco-cpu warp-cpu \
  --replay-backends mujoco-cpu warp-cpu --total-timesteps 32 \
  --num-envs 2 --n-steps 8 --batch-size 8 --max-episode-steps 10 \
  --test-episodes 1 \
  --output-dir logs/conti/vast-issue27/g-multiseed-local-smoke-final-v2
```

Der Lauf ergab vier Trainingsruns, acht Replays und vier CPU-MuJoCo-zu-Warp-
CPU-Paritätsvergleiche; alle vier bestanden bei unveränderten Metadaten und
festen numerischen Limits. Der größte Beobachtungsunterschied war
6,96e-5 (Grenze 3e-4), der größte TCP-Unterschied 8,94e-8 m (Grenze 1e-5).
Pro Training wurden 32 Transitionen verwendet. Die gemessene Rate lag bei
9,09/11,71 Transitionen/s für MuJoCo CPU und 1,03/1,03 für Warp CPU. Die
Kostenfelder sind `null`, weil kein belegter Tarif vorlag. Jeder Replay
enthielt genau einen der acht gespeicherten Testfälle; alle Runs hatten 0/1
Erfolge und 1/1 Timeouts. Diese Smoke-Metriken sind keine Policyaussage.

Alle vier Run-Configs protokollieren Revision `eab5a2a`, `code_dirty=true`
und denselben Quellbaum-Hash
`9de830b7ec3c1d66915ac785813e6b9a085de03113220887074ce56b42383e5c`.
Report und Run-Bundles sind ignoriert und nur lokal vorhanden. Eine
vollständige Mehrseed-Auswertung mit festgelegtem Trainingsbudget, kompletter
Testbank und aktuellen, belegten Tarifen steht weiter aus.

## G4 · Vollständiger 8-Fall-Backendvergleich des 10M-Checkpoints

Der gespeicherte Gewinner `20261229-125644-modular-torch` wurde mit derselben
`checkpoint/policy.npz`, eingefrorenen Normalisierungsstatistiken und
`results/goal_bank.npz` je einmal auf CPU-MuJoCo und Warp-CPU ausgewertet.
Beide Läufe verwendeten getrennte Kopien des Run-Ordners und schrieben Reports
außerhalb dieser Kopien. Vor und nach der Auswertung stimmten alle zehn Dateien
des Run-Manifests mit SHA-256 überein; Policy- und Bank-Hashes waren in beiden
Kopien identisch zum Original (`ae69552de31c3577bcf7fe959e6828a529785fbc782fe345b6c69506465f9ceb` bzw.
`75eab3f2d0270b30bc88f222620e899e50e655d0c73d38df7cb50b41593c0104`).

Alle drei Zählstellen meldeten für beide Backends genau acht Episoden:
`evaluation_test_episodes`, `metrics.episodes` und die Episodezeilen.
Jeder Replay enthielt 1.152 Policyaktionen. Startindizes
`[21, 14, 4, 21, 20, 13, 0, 5]`, Zielzellen, Episode-Offsets,
Episodeindizes und Done-Flags waren arraygleich. Damit wurde der im G3-Smoke
absichtlich auf einen Fall begrenzte Replay hier vollständig ausgeführt.

| Testmetrik | CPU-MuJoCo | Warp-CPU |
| --- | ---: | ---: |
| Erfolg | 7/8 (87,5 %) | 7/8 (87,5 %) |
| Floor-Fehler / Timeout | 0/8 / 1/8 | 0/8 / 1/8 |
| mittlerer Endfehler | 8,024627 mm | 8,024654 mm |
| p90 Endfehler | 10,922360 mm | 10,922408 mm |
| mittlerer Return | 18,836790 | 18,836780 |
| mittlere `effort_nm2_step_sum` | 0,004959459 | 0,004959464 |
| mittlere Peak-Biegung | 5,056533° | 5,056489° |

Die vorab festgelegten numerischen Grenzen blieben unverändert. Alle Felder
lagen darin; die größte Differenz war bei Beobachtungen `1,6111e-4` (Grenze
`3e-4`). Aktion: `1,8284e-5` (Grenze `3e-4`), Reward: `1,9074e-6`, TCP:
`1,6764e-7 m` (Grenze `1e-5 m`), Ziel: exakt gleich und Abstand:
`2,0396e-7 m` (Grenze `1e-5 m`). Das Replay-Paritätsgate ist für diesen
Checkpoint und diese CPU-Backends bestanden. Der Warp-CPU-Lauf benötigte rund
36 Minuten; die CUDA-Treiberwarnung beim Start wurde gefolgt von erfolgreicher
Warp-CPU-Initialisierung. Es gab keine neue Miete. Dies ist kein CUDA-Replay,
keine Mehrseedmessung und keine Policy- oder Hardwarefreigabe.

Die vollständigen Zahlen und Hashes stehen im nur lokal vorhandenen,
ignorierten `logs/conti/vast-issue27/astra-review-8case-3e760e5/comparison.json`.
Beide Läufe sind mit denselben getrennten Eingabekopien reproduzierbar:

```bash
RUN=logs/conti/vast-issue27/astra-review-8case-3e760e5
PYTHON=/tmp/conti-issue27-warp-venv/bin/python
PYTHONPATH=/home/ant/Coding/LAMA_ITW-vast27:/home/ant/Coding/LAMA_ITW/.venv/lib/python3.12/site-packages
env PYTHONPATH="$PYTHONPATH" CUDA_VISIBLE_DEVICES= "$PYTHON" -m robots.conti.modular_train \
  --eval-only "$RUN/inputs/mujoco-cpu/20261229-125644-modular-torch/checkpoint/policy.npz" \
  --device cpu --physics-backend mujoco-cpu --eval-output-dir "$RUN/reports/mujoco-cpu"
env PYTHONPATH="$PYTHONPATH" CUDA_VISIBLE_DEVICES= "$PYTHON" -m robots.conti.modular_train \
  --eval-only "$RUN/inputs/warp-cpu/20261229-125644-modular-torch/checkpoint/policy.npz" \
  --device cpu --physics-backend warp --eval-output-dir "$RUN/reports/warp-cpu"
```

Der Vergleichsrunner prüft inzwischen nach jedem Backendlauf, dass
angeforderte, gemeldete und gespeicherte Episodenzahlen übereinstimmen. Ein
explizites `--test-episodes 1` bleibt ein Kurztest und wird als solcher
ausgewiesen.

## G5 · Plan für die bestehende 500-Fälle-Stufung

Dies ist ein Integrationsplan; Trainingsmethodik und Auswahlkriterien wurden
nicht geändert. Der normale Conti-Pfad hat bereits die physikgebundene
Suite-Prüfung in `test_set`, den Checkpoint-Evaluator und die Berichte aus
`testing`. Der dokumentierte Stufenablauf sieht je Validierung 20 feste und
20 wechselnde Fälle, danach drei Kandidaten auf denselben 100 separaten
Fällen und zuletzt den 500-Fall-Test nur für den Gewinner vor. Die aktuelle
modulare Implementierung führt diesen Ablauf noch nicht aus: Sie hat eine
feste `GoalBank` mit acht Validierungs- und acht Testzellen und speichert je
Checkpoint den besten Stand nach Erfolg und Endfehler.

Die vorhandene `test_cases_v2.json` darf nicht direkt für
`four_module_glass_trial` verwendet werden. `test_set.load_cases` prüft den
effektiven XML-Hash; das nominale Modell und das Viermodulprofil haben andere
Physik. Die nominale Suite enthält 130 Fälle aus Trainingsgeometrie, 54 mit
kürzerem Start-Ziel-Weg und 316 außerhalb des Trainingssektors. Diese Zahlen
beschreiben keine Abdeckung des Viermodulprofils. Dafür braucht es eine neu
gemessene, checksum-gebundene Suite mit dokumentierten, modellgerecht
erreichbaren Gruppen. Die 500 Ziele bleiben vom Training, beiden
Validierungsgruppen und der 100-Fall-Auswahl disjunkt.

Der kleinste kompatible Entwurf ist:

1. Die bestehende Suite-Metadaten- und Integritätsprüfung wiederverwenden:
   Suiteversion, Profil/XML-Hash, Fall-ID, Seed, Fallgruppe und getrennte
   Partitionen in einem festen Artefakt speichern. Für den modularen
   Evaluator wird ein Adapter ergänzt, der diese gemessenen Paare in
   `GoalBank`-Starts/Ziele überträgt und auf CPU-MuJoCo sowie Warp jeweils
   denselben Fallindex und Start setzt.
2. Den Validierungspfad mit dem vorhandenen Fall-Evaluator-Prinzip erweitern:
   pro geplantem Intervall dieselben 20 festen plus 20 deterministisch
   wechselnden Fälle ausführen, alle Episoden und fehlgeschlagenen Resets
   zählen und die Normalisierung nur lesen. Keine dieser Fälle darf in der
   100er- oder 500er-Partition vorkommen.
3. Die drei Checkpoint-Bundles einschließlich Policy, Normalisierung,
   Config, Profil/XML und Manifest sichern. Die Top drei auf derselben
   separaten 100-Fall-Suite mit identischer Metrikaggregation vergleichen.
4. Den Gewinner genau einmal auf 500 gehaltenen Fällen auswerten. Die
   bestehenden Kennzahlen zu Erfolg, Kollision, Trackingfehler, Hold,
   Aufwand und Resetfehlern verwenden; die 500er-Quote enthält fehlgeschlagene
   Resets im Nenner und beeinflusst weder Training noch Checkpoint-Ranking.

`testing.evaluate_case` ist nicht unverändert einsetzbar, weil es den
SB3-`VecNormalize`-Pfad und `RobotWorldEnv` erwartet; der modulare Trainer
besitzt eigene Reset-/Step-Adapter und eine eingebettete Normalisierung.
Wiederverwendbar sind deshalb vor allem Fall- und Manifestvertrag sowie
Berichtssemantik. Vor einer Umsetzung sollte ein Prototyp zuerst einen
einzelnen modularen Fall identisch über beide Backends laden, dann die
Disjunktheit aller fünf Partitionen maschinell prüfen. Erst danach wäre eine
Änderung am modularen Trainingsworkflow zu planen.

## Nachlauf-Regressionsprüfungen

Zwei zuvor beobachtete Suite-Fehler wurden behoben: `arm_check.stress()` gibt
jetzt das im Trial-Limittest erwartete maximale Control-Drehmoment aus; der
Checkpoint-Reload-Test lädt Stable-Baselines3 auf CPU, damit er nicht von der
lokalen GTX 980 Ti mit nicht unterstützter Compute Capability abhängt. Beide
gezielten Tests bestanden (`2/2`).

Der Count-Guard bestand die gezielte Vergleichsdatei mit 5/5 Tests. Die
vollständige Suite lief mit Python 3.12.14, NumPy 2.4.0, MuJoCo 3.4.0,
MuJoCo-Warp 3.5.0 und Warp 1.11.0 auf CPU: 232 Tests insgesamt, 227 bestanden
und fünf übersprungen (423,916 s). Es gab keine Fehler. Vier Skips betreffen
nicht vorhandene lokale Sweep-/XML-Artefakte; ein Skip benötigt
`CONTINUM_REFERENCE_ROOT` für externe historische Traces. Dies prüft keinen
CUDA-Pfad. Das vollständige Log liegt ignoriert unter
`logs/conti/vast-issue27/review-full-suite-g4.log`.

## Historische Reproduktion des CPU-MuJoCo-Replays

Das Remote-Bundle bleibt unverändert. Dieser ältere Einzellauf verwendet nur
CPU-MuJoCo; für den vollständigen CPU-MuJoCo/Warp-CPU-Vergleich gilt G4. Für
eine erneute lokale Auswertung zuerst eine separate Kopie anlegen und dann
`eval-only` ausführen:

```bash
cp -a logs/conti/vast-issue27/recovered-68745486/remote-logs/conti/20261229-125644-modular-torch \
  logs/conti/vast-issue27/cpu-replay/recheck-20261229-125644-modular-torch
/home/ant/Coding/LAMA_ITW/.venv/bin/python -m robots.conti.modular_train \
  --device cpu \
  --eval-only logs/conti/vast-issue27/cpu-replay/recheck-20261229-125644-modular-torch/checkpoint/policy.npz
```

Für die vollständigen C1–C3-Befunde siehe [C-Übergabe](conti-vast-c-uebergabe.md)
und [Issue #27](https://github.com/anton-seifert/LAMA_ITW/issues/27).
