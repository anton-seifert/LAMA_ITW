# Issue #27 · H: Modulares Conti-Backend und CUDA Graph

**Stand 29.12.2026 ·** Die H-Graphmessungen stammen aus einem geprüften
Bundle von `d659a9f`; die aktuelle Ergänzung prüft den Viermodulpfad auf
Branch `codex/conti-vast-ai`. H bleibt ein optionaler Viermodulpfad. Die
frühere Fünfmodul-C2-Prüfung wurde vom Nutzer abgeschlossen und liegt
außerhalb dieser Abnahme; sie wurde hier weder erneut untersucht noch
gemessen oder geändert.

## Modell und Vertrag

Ausgangspunkt ist `robots/conti/profiles/four_module_glass_trial.json` aus
`origin/main`. Das Modell hat vier Module mit je drei Elementen, `nq=36`,
`nv=36`, `nu=4`, `dt=100 µs` und ein 10-ms-Policyintervall mit 100
Physikschritten. Die vorhandenen vier Tendonmotoren bleiben die einzige
Actuation. Die generierte XML stimmt mit
`robots/conti/experimental_profile.py` überein (SHA-256
`53461ea7392af286c256b4b8cd339beddb7ea5ca7f74e29b8771e950969f0f7e`).
Motor-Control liegt bei `[0, 0.2] N·m`; die MJCF-Kraftgrenze ist 4.6 N·m.

`robots/conti/modular_profile.py` unterstützt globale Parameter und
modulweise JSON-Overrides für Länge, Masse, Diskretisierung, Axial- und
Biegesteifigkeit sowie Dämpfung. Segmentgruppen legen nur die Reihenfolge
serieller Module fest. `warp_backend_contract.py` stellt CPU-MuJoCo und
batched MuJoCo-Warp bereit. Beide nutzen dieselbe erzeugte XML und dieselben
nichtlinearen Profilkräfte; Warp aktualisiert Kräfte bei jedem Physikschritt.
Der Torch-Pfad liefert geräte-residente Zustands- und Sensorsichten. Ein
selektiver Reset setzt qpos, qvel, ctrl, Zeit, `qacc_warmstart` und
`qfrc_applied` zurück und aktualisiert Sensoren danach einmal.

`imu_boundary=2` fügt an einer inneren Modulgrenze ein Accelerometer und Gyro
hinzu. Das ändert die XML- und Sensorabmessung, nicht `nq`, `nv` oder `nu`:
Single IMU hat 6 Sensorwerte, Dual IMU 12. Der Profiltest entfernt das
optionale Sensorpaar und vergleicht die verbleibende XML bytegleich mit dem
Single-IMU-Modell.

## Lokale Prüfungen

Mit dem isolierten CPU-Warp-Paketpfad und Hauptvenv-Paketen bestanden:

| Prüfung | Ergebnis | Umfang |
| --- | ---: | --- |
| `test_conti_modular_backend.py` | 3/3 | XML-Identität, Dual-IMU-Override, invalidierte Grenzen, maskierter Reset, Sensor-/Biege-Sichten |
| `test_conti_warp_backend_contract.py` | 2/2 | CPU/Warp Kräfte, Sensoren, Zustände, selektiver Reset und Eingabevalidierung |

Der erste CPU-Warp-Lauf brauchte 76.2 s für die JIT-Erstkompilierung; mit
warmem Cache dauerte der Contracttest 5.2 s. Die Tests belegen keine CUDA-
Leistung. Auf dem lokalen GTX 980 Ti kann die installierte Torch-Version kein
CUDA verwenden; die CUDA-Messung unten stammt vom Remotehost.

## Viermodul-Training, Reset und Übergabe

`device` bezeichnet Policy und PPO-Optimizer. `physics_backend` wählt
`mujoco-cpu` oder `warp`; `physics_device` wählt `cpu` oder `cuda`.
`auto` bleibt für ältere Configs gültig. CPU-MuJoCo und Warp geben ihre
Rolloutdaten über denselben Torch-Vertrag aus; Action-Skalierung,
Hold-/Timeoutsignale und Reward-Komponenten werden gemeinsam berechnet.
Replay nimmt dieselben Geräte- und Backend-Overrides an. Der Checkpoint
bleibt als `policy.npz` mit Normalisierungszustand und Metadaten portabel.

Der bereits gespeicherte 10M-Checkpoint wurde mit denselben acht gehaltenen
Zielzellen, Starts und eingefrorenen Statistiken über 1.152 Policyaktionen
zwischen CPU-MuJoCo und Warp-CPU verglichen. Alle exakten Episodenfelder
stimmten. Größte Abweichungen: Observation `1.6111e-4` bei Grenze `3e-4`,
Action `1.8284e-5` bei `3e-4`, Reward `1.9074e-6` bei `3e-4` und TCP
`1.6764e-7 m` bei `1e-5 m`. Der Vergleich umfasst 7/8 Erfolge und 1/8
Timeout; beide Backends hatten 0 Floor-Fehler. Das ist Replay-Parität dieser
Policy und dieser beiden CPU-Backends, keine Aussage zur Policyqualität oder
CUDA.

Zusätzlich lief ein policyfreier 100-ms-Abgleich ab dem gespeicherten
Trainingsstart 21 (`[5, -5, 77]`) mit gehaltenen Motorwerten
`[2.5, 2.5, 0, 5] mN·m`. Der Probe las nur `train_*`-Arrays der gemessenen
Bank. Beide Engines liefen 1.000 mal mit `dt=100 µs`; jede 100. Probe war
eine 10-ms-Policygrenze.

| Messgröße | 1.000 Physikschritte | 10-ms-Grenzen |
| --- | ---: | ---: |
| Max. Zeitdelta | `1.12 µs` | `1.12 µs` |
| Max. `qpos`-Delta | `1.18e-8` | `1.18e-8` |
| Max. `qvel`-Delta | `6.79e-7` | `5.61e-7` |
| Max. `qacc`-Delta | `8.43e-3` | `5.37e-3` |
| Max. Kraftdelta | `1.09e-8 N` | `1.06e-8 N` |
| Max. Sensor-Delta | `1.10e-4` | `8.28e-5` |
| Max. TCP-Delta | `1.64e-7 m` | `8.58e-8 m` |

In diesem einen Lauf hatten CPU und Warp jeweils 0 Kontakte und 0 Constraint-
Zeilen; ihre Kontaktmengen stimmten in allen Schritten überein. Die IMU-Daten
änderten sich in beiden Engines in allen 1.000 Samples. Das misst keine
Kontakttransition, weil dieser Start kontaktfrei blieb. Der TCP driftete in
100 ms maximal `0.477 mm`; gemessene Spitzen waren `6.97 mm/s` (CPU) und
`7.00 mm/s` (Warp). Das liegt oberhalb der `4 mm/s`-Grenze der Bank-
Settlingbedingung. Die CPU/Warp-Abweichung blieb klein, aber dieser eine
post-reset Lauf zeigt, dass die zuvor akzeptierte Ruhephase keine weitere
100-ms-Ruhe für alle späteren Schritte garantiert. Es wurde keine Toleranz
gelockert und keine Physik geändert; den Befund nicht auf andere Starts
verallgemeinern.

Eine CPU-Nachmessung derselben Restore-Prozedur auf allen 24 gespeicherten
Trainingsstarts fand bei 14/24 mindestens einen `TCP > 4 mm/s`-Schritt in
den folgenden 100 ms; 0/24 überschritten die konfigurierten
per-DOF-Geschwindigkeitsgrenzen. Der höchste Wert lag bei `8.00 mm/s`, der
größte TCP-Drift bei `0.557 mm`. Das ist nur die Trainingsstartmenge und
keine Cross-Backend-Messung für alle Starts.

Für Start 15 wurde die Messung mit demselben gehaltenen Torque wiederholt.
Der kontinuierliche Verlauf, kalter Restore und Restore mit dem zuvor
gespeicherten `qacc_warmstart` lieferten dieselben `8.00 mm/s` Spitze und
797/1.000 Grenzverletzungen. Das schließt `qacc_warmstart` als Ursache für
diesen Start aus. Eine einmalige Prüfung mit `settle_window_s=0.2` brauchte
19.51 s Wandzeit und ließ danach 921/1.000 Schritte über der Grenze. Mit
`settle_window_s=0.5` brauchte sie 25.15 s und hatte danach in diesem einen
Start 0/1.000 Grenzverletzungen, Spitze `2.60 mm/s` und Drift `0.251 mm`.
Das reicht nicht, um die Bankkonfiguration global zu ändern; die Abdeckung
aller Starts mit längerer Ruhephase bleibt offen.
Dieser dokumentierte Resetbefund ist nach der aktuellen Scopeentscheidung
kein Abnahmeblocker; weitere Reset- oder Einschwingversuche gehören nicht zu
dieser Abnahme.

## Aktuelle Viermodul-Regression

Die gezielte Auswahl für Backend, Torch-Adapter, Trainer und VAST-Launcher
lief mit optionalem MuJoCo-Warp auf CPU: 55/55 bestanden. Die breite
Regression führte 175 Tests aus: 170 bestanden, 5 übersprungen, 0 Fehler.
Die fünf Skips benötigen vier fehlende lokale Sweep-/XML-Artefakte und einmal
`CONTINUM_REFERENCE_ROOT`. 65 Tests wurden aus dem Scope herausgenommen,
darunter Fünfsegment-Modelltests, C2-/`arm_reference`-Prüfungen,
Arm- und arm_reference-bezogene Workspace-Tests sowie die Conti-Pipeline mit
der 500-Fall-Suite. Es gab
keinen Validation-/500-Fall-Lauf. Der vollständige Log liegt lokal unter
`logs/conti/vast-issue27/review-full-suite-modular-four-module.log` und ist
ignoriert.

## Gespeicherte 10M-Policy nach `924e4c4`

Checkpoint und gemessene Bank blieben unverändert (SHA-256
`ae69552de31c3577bcf7fe959e6828a529785fbc782fe345b6c69506465f9ceb` und
`75eab3f2d0270b30bc88f222620e899e50e655d0c73d38df7cb50b41593c0104`). Die
alte 10M-Policy lud auf dem aktuellen MuJoCo-CPU-Pfad und replayte alle acht
gespeicherten internen Testfälle über 1.152 Aktionen: 7/8 Erfolge, 1/8
Timeouts und 0 Floor-Fehler.

Ein gezielter Vergleich derselben zwei gespeicherten Testfälle auf MuJoCo-CPU
und Warp-CPU wertete 98 Aktionen aus. Beide hatten 2/2 Erfolge und 0
Floor-Fehler. Episodenfelder waren exakt gleich; die Maximalabweichungen
betrugen `1.6111e-4` in Observation, `1.6883e-5` in Action, `7.30e-7` im
Reward, `6.30e-7` in Reward-Komponenten und `1.19e-7 m` am TCP. Alle Werte
lagen innerhalb der bestehenden Replaytoleranzen. Das ist
Checkpoint-Kompatibilität und Backend-Parität dieser zwei Fälle, keine
Policyfreigabe. Die Ergebnisdatei liegt ignoriert unter
`logs/conti/vast-issue27/review-924e4c4-old-policy-2case-comparison.json`.

Für die Integration von #23/#24 werden ein ausgewählter
`checkpoint/policy.npz`, das zugehörige `resolved_config.json`, `robot.xml`,
Checkpoint-Manifest und Code-Stand übergeben. Die zuständige Validation
liefert ihre Zielbank und verantwortet Auswahl und 500-Fall-Abnahme. Das
interne `--eval-only` nutzt die im Run gespeicherte Bank und ersetzt diesen
externen Handoff nicht.

## Remote-Smoke und Timing

Remotehost: RTX 4090, 24 564 MiB; Python 3.11.14, MuJoCo 3.4.0,
MuJoCo-Warp 3.5.0, Warp 1.11.0, PyTorch 2.9.1+cu128, NVIDIA-Treiber
595.112.13. Die Dual-IMU- und Skalierungsläufe verwendeten ein geprüftes
Quellbundle aus `d659a9f` (SHA-256
`6480e614d71f4fc8a04f94f1357bb0c8543cb42e92bca8c539919c0be9ea4afd`).

| Welten | IMU | Ergebnis | Zeit / Durchsatz | NVML-Spitzenbelegung |
| ---: | --- | --- | --- | ---: |
| 2 | Single | CUDA Graph erfasst; `qpos (2,36)`, `sensordata (2,6)`, Werte finite | Erstkompilierung etwa 2 min; kein belastbares Durchsatzmittel | nicht protokolliert |
| 3200 | Dual, Grenze 2 | CUDA Graph erfasst; `qpos (3200,36)`, `sensordata (3200,12)`, Biegewinkel `(3200,4,2)`, Werte finite | Init 82.10 s; Capture 4.80 s; 10 Launches 3.695 s = 369.5 ms/Control; 8 659 Welt-Control-Übergänge/s; 865 923 Physikschritte/s | 10 504 / 24 564 MiB |

Die PyTorch-Allocatoranzeige lag bei 1.01 MiB allocated / 2.0 MiB reserved,
weil MuJoCo-Warp den Großteil des Gerätespeichers besitzt. Für die Belegung
wird deshalb NVML berichtet. Die gemessene Rate ist nur Physik- und Sensor-
Durchsatz; sie enthält keinen PPO-Update-Nachweis. Bei 3200 Welten und 25
Controlschritten pro Rollout wären es 80 000 Übergänge pro Update und 125
Updates für 10 Mio. Übergänge. Das ist eine Budgetrechnung, kein absolviertes
Training. Die PPO-Messung mit 1600 Welten steht separat im
[G-Bericht](conti-vast-g.md). Sie ist keine isolierte Graph- oder
Physikmessung und ersetzt deren Init-, Capture- und Speicherdaten nicht.

## Reproduktion

Das Remote-Smoke ruft das Backend direkt auf, ohne PPO-Update:

```python
import torch
from robots.conti.warp_backend_contract import create_modular_backends

_, backend = create_modular_backends(
    "robots/conti/profiles/four_module_glass_trial.json",
    worlds=3200,
    warp_device="cuda:0",
    cuda_graph=True,
    imu_boundary=2,
)
controls = torch.zeros((3200, 4), dtype=torch.float32, device="cuda:0")
state = backend.step_policy_torch(controls)
torch.cuda.synchronize()
```

Für die Messung wurden Init und Graph-Capture getrennt vom zehnfachen
Control-Launch-Timing erfasst. Vor einem 10-Mio.-PPO-Lauf muss zusätzlich der
Torch-Vectoradapter mit gemessenen Start-/Zielzellen, episodischen Resets und
Reward-/Done-Tensoren geprüft werden. Keine Aussage über Policyqualität,
Robustheit oder Sim-to-real.

Die Remote-Ressourcen und das Timerprotokoll bleiben im ignorierten
`logs/conti/vast-issue27/`; sie sind nicht Teil dieses Pulls. Siehe auch die
[Entscheidung H](../decisions/conti-modular.md), den
[Issue-#27-Status](conti-vast-c-uebergabe.md) und
[Issue #27](https://github.com/anton-seifert/LAMA_ITW/issues/27).
