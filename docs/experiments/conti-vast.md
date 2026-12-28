# Vast-Etappe A · Headless-CLI und lokaler Rücktransfer

[#27](https://github.com/anton-seifert/LAMA_ITW/issues/27) · [Entscheidung](../decisions/conti-vast.md)

## Ziel und Stand

Etappe A stellt den Ablauf für ein vorhandenes Remote-Worktree bereit. Der
`conti-vast`-Entry-Point steuert SSH/tmux für Start, Status und Reconnect.
`fetch` kann lokal oder per rsync nur `checkpoint/` zurückholen, prüft das
Checkpoint-Paar und veröffentlicht es als neuen Ordner
`logs/conti/<run>-vast-<snapshot>`. Der existierende Run-Pfad wird nicht ersetzt.

Die lokale Transportvariante (`--source`) prüft Staging und Veröffentlichung
offline. Für den autorisierten Remote-Test wurden ausschließlich benötigte
Quellen auf zwei Hosts übertragen; keine Konfiguration, Logs, `.git`, `.venv`
oder Zugangsdaten. Die CLI erstellt selbst keine Instanz und installiert keine
Pakete. Das vorbereitete Remote-Worktree war vor `conti-vast start` separat
eingerichtet.

## Reproduktion

Die hier verwendete Python-Umgebung ist `/home/ant/Coding/LAMA_ITW/.venv/bin/python`
(Python 3.12.14); der Prozess läuft mit dem aktuellen Worktree als cwd. Es
wurde kein editable install in diese Hauptumgebung ausgeführt.

```bash
/home/ant/Coding/LAMA_ITW/.venv/bin/python -m unittest discover -s tests -p 'test_conti_vast.py' -v
/home/ant/Coding/LAMA_ITW/.venv/bin/python -m robots.conti.vast --help
/home/ant/Coding/LAMA_ITW/.venv/bin/python -m robots.conti.run \
  --arm robots/conti/arm_reference.json --smoke --workspace robots/conti/workspace_v2.json
```

Der lokale Rücktransfer-Smoketest nutzte den erzeugten Run:

```bash
/home/ant/Coding/LAMA_ITW/.venv/bin/python -m robots.conti.vast fetch \
  --source logs/conti/20261227-191607-arm-smoke
```

Der neue Ordner enthält nur `checkpoint/` plus `transfer.json`. `rr` und
`dia` laden das Checkpoint-Paar über den bestehenden Runtime-Loader. Bei
inkonsistentem oder noch geschriebenem Paar bleibt das Staging unsichtbar und
wird verworfen.

## Grenzen und Wiederaufnahme

Der lokale Import prüft `checksums.json`, die Config- und Manifest-Metadaten,
den XML-Hash und das Policy-ZIP. Er deserialisiert `config.pkl` nicht. `rr`
und `dia` laden die Datei erst bei expliziter Run-Auswahl. Nur Checkpoints aus
dem eigenen LAMA_ITW-Worktree sind als vertrauenswürdige Quelle gedacht, weil
der spätere Runtime-Loader `config.pkl` über cloudpickle öffnet.

`conti-vast start` startet einen neuen Runner-Prozess. Die Etappe speichert
keinen PPO/SAC-Optimizer, VecEnv-Zustand, Callback-Fortschritt oder RNG-Zustand
für ein exaktes Resume. `--skip-test` trainiert und validiert ohne die
500er-Abschlusstestsuite. `fetch` überträgt keine möglicherweise live
veränderlichen Monitor- oder Tracking-Dateien.

Der Start-Default ist `--arm robots/conti/arm_reference.json --smoke
--workspace robots/conti/workspace_v2.json`; `--train-args` kann einen anderen
Runner-Aufruf setzen. W&B bleibt offline, bis `--online` ausdrücklich gesetzt
wird; Smoke und Pilot deaktivieren W&B trotzdem. Nach Prozessende bleibt die
tmux-Pane erhalten, sodass Status und letzte Logzeilen abrufbar bleiben.

## Beobachtete Ergebnisse

- 10 `test_conti_vast.py`-Tests bestanden. Sie prüfen lokale Kopie, Hashfehler,
  unvollständiges Manifest, Nicht-Deserialisieren von `config.pkl`, Pfad-/SSH-
  Argumente und tmux-Statusformat.
- `run --arm robots/conti/arm_reference.json --smoke --workspace
  robots/conti/workspace_v2.json` lief durch: 24 PPO-Transitions, Checkpoint-
  Reload und 8 Kontrollschritte. Auf dem kleinen Smoke-Panel gab es 0/2
  Erfolge; das ist kein Policy-Qualitätsnachweis.
- `fetch --source` veröffentlichte einen neuen Snapshot aus diesem Run.
  `select_run(timestamp)` wählte ihn über die rr-Auswahlfunktion aus. Danach
  lief `dia`-Fall 12 darauf mit `MUJOCO_GL=egl`: 8 Schritte, 67,0 mm Endfehler,
  HTML-Timeline geschrieben. Das automatische Öffnen im Browser wurde durch
  snap-confine blockiert, nicht die Replay-Erzeugung.
- Der erste unbeschränkte `--arm --smoke`-Aufruf begann einen frischen
  Workspace-Sweep und wurde nach 4/72 Spuren abgebrochen. Für den erfolgreichen
  Smoke wurde die zur `arm_reference.json` passende, versionierte V2-Karte
  explizit angegeben.

## Etappe A · Remote-Smoke und Rücktransfer

Auf einem verifizierten RTX-4080-Host in Deutschland lief der Standardstart
`--arm robots/conti/arm_reference.json --smoke --workspace
robots/conti/workspace_v2.json` mit einer separaten CPU-Venv. Der erste Lauf
mit `MUJOCO_GL=egl` scheiterte beim EGL-Init (`eglQueryString` war `None`).
MuJoCo 3.4.0 akzeptiert `MUJOCO_GL=disable`; ein Physikschritt mit diesem
Wert bestand lokal und remote. `conti-vast` setzt ihn jetzt für headless
Training, das keine Rendererzeugung braucht. EGL bleibt für separate
Render-Exporte verfügbar.

Der wiederholte Smoke endete in tmux mit Exit 0 und `Smoke check passed`.
Nach dem Checkpoint-Reload liefen 8 Kontrollschritte. `status` zeigte den
beendeten Pane samt Log; `reconnect` wurde per PTY getestet und detached. Der
RSYNC-Rücktransfer veröffentlichte einen neuen, gehashten Checkpoint-Snapshot
unter `logs/conti/20261227-194321-arm-smoke-vast-...`. `fetch` validierte
JSON-Metadaten, Checksumme, XML-Identität und ZIP-Struktur, ohne `config.pkl`
zu deserialisieren.

Die beiden GPU-Hosts wurden nach Berichtssicherung zerstört; danach meldete
Vast.ai null eigene Instanzen. Der A-Smoke-Host lief 1801 s bei $0.2189/h
(geschätzte Compute-Kosten $0.1096). Der spätere CUDA-Trajektorienhost lief
581 s bei $0.1389/h ($0.0224 geschätzte Compute-Kosten). Die lokalen
Checkpoints und JSON-Berichte unter `logs/conti/` sind ignorierte,
worktree-lokale Nachweise.

## Unabhängige Kontrolle des Rücktransfers

Für Fall 12 aus `generate_diagnostics` wurden Original und Snapshot mit
`open_policy` auf der CPU geladen und mit demselben Fall über `episode`
ausgewertet. In allen 8 Schritten waren Reward, Zielabstand in m und die
vier Motordrehmomente in N·m exakt gleich (`numpy.array_equal`, 8 × 6 Werte).
Auch der rekursive Dateivergleich beider Checkpoint-Ordner ergab keine
Abweichung. Das prüft den lokalen Kopierweg für einen Fall.

## Etappe B · MuJoCo-Warp-Kompatibilität

Der optionale `conti-warp-check` prüft das generierte Armmodell aus der
Upright-Trial-Basis plus `arm_reference.json`, konvertiert es und führt einen
Schritt aus. Standardmodell: drei Elemente je Modul, 100 µs Physikschritt,
vier Seilaktoren mit 0–10 mN·m Steuerbereich, 19 Tendons, zwei IMU-Sensoren
mit sechs Messwerten. Zusätzlich ist der zweite IMU-Standort an Modul 3
durchgelaufen: vier Sensoren und zwölf Messwerte.

Getestet wurde isoliert unter `/tmp/conti-mjwarp-venv`, nicht in der
Haupt-`.venv`: Python 3.12, `numpy==2.4.0`, `mujoco==3.4.0`,
`mujoco-warp==3.5.0`, `warp-lang==1.11.0`. Der optionale Extra pinnt dieselben
Direktabhängigkeiten. Die Version passt zur bestehenden MuJoCo-3.4-Basis;
vor einem Upgrade muss die Integrator- und Modellunterstützung für die neue
Warp-Version erneut geprüft werden. Siehe die [3.5.0-Paketmetadaten und
Kompatibilitätsangaben](https://pypi.org/project/mujoco-warp/3.5.0/) und das
[offizielle MuJoCo-Warp-Projekt](https://github.com/google-deepmind/mujoco_warp).

Der umgewandelte Integratorwert entspricht numerisch `mjINT_IMPLICITFAST`;
der installierte 3.5.0-Code verzweigt für `IMPLICITFAST` in `implicit(m, d)`.
Es gibt in diesem Pfad keinen stillen Euler-Fallback. Die CPU-Probe meldete
finiten Zustand, Sensorwerte, Seillängen und Aktuatorkräfte. `cuda:0` wurde
auf dem RTX-4080-Host ausgeführt; Modellkonvertierung, Sensor-/Tendon-Daten
und ein Schritt bestanden. Der spätere C-Lauf vergleicht auch die Zustände
gegen MuJoCo CPU. Die isolierte CPU-Prüfung ohne sichtbare GPU meldete weiterhin
klar, dass `cuda:0` nicht verfügbar ist.

Reproduktion im Projekt-Root, ohne die Hauptumgebung zu verändern:

```bash
python3.12 -m venv /tmp/conti-mjwarp-venv
/tmp/conti-mjwarp-venv/bin/python -m pip install \
  --extra-index-url https://pypi.nvidia.com \
  numpy==2.4.0 mujoco==3.4.0 mujoco-warp==3.5.0 warp-lang==1.11.0
/tmp/conti-mjwarp-venv/bin/python -m robots.conti.warp_check \
  --parameters robots/conti/arm_reference.json --device cpu \
  --cache-dir /tmp/conti-warp-cache
/tmp/conti-mjwarp-venv/bin/python -m unittest discover \
  -s tests -p 'test_conti_warp_check.py' -v
```

Die CPU-Kernel-Erstkompilierung der isolierten Tests dauerte rund 75 s.
Der isolierte Warp-Test deckt Arm-Referenzparameter auf der Trial-Basis,
Standard-IMU, Boundary-IMU, den 100-Substep-Benchmark und die Sicherung
abgeschlossener Batches bei einer simulierten Speicherallokationsgrenze ab.
Ein `cuda:0`-Aufruf ohne sichtbares GPU-Gerät endete vor der Konvertierung
mit der erwarteten Fehlermeldung. Der finale Testlauf bestand mit fünf Tests
in 8,4 s bei warmem Kernelcache.

## Etappe C · konstante Last und Trajektorienprüfung

`conti-warp-benchmark` vergleicht eine feste Motorlast auf der MuJoCo-CPU-
Referenz mit Warp-Welten `1, 8, 16, 32, 64, 256, 1024`. Alle Starts sind
identisch; jede Welt erhält `[2.5, 5, 7.5, 10] mN·m` für 128 gemessene
Physikschritte. Der Lauf hat 16 Warmup-Schritte, drei Wiederholungen und
`wp.synchronize_device` nach Warmup und jedem Batch. TCP `site_xpos` und
Sensor-/Tendon-/Kraftwerte werden nach gleichem Forward-Refresh geprüft.

Die vorab gesetzten maximalen Absolutabweichungen gegen MuJoCo CPU sind:

| Größe | Toleranz | Einheit |
| --- | ---: | --- |
| `qpos` | 1e-5 | generalisierte Koordinaten |
| `qvel` | 1e-3 | generalisierte Geschwindigkeit |
| TCP `site_xpos` | 1e-5 | m |
| `sensordata` | 1e-3 | sensorabhängig |
| `ten_length` | 1e-5 | m |
| `actuator_force` | 1e-4 | Aktuator-Skalar; kein Motordrehmoment |

Der konstante C-Lauf bestand auf einem RTX-4080-Host in Deutschland für alle
Batches und Toleranzen. Seine `xml_sha256` ist
`2250616d54232eddab918e39230cb68b3e823c2780d96c451dcee67816ab8984`.
Durchsatzwerte sind aggregierte simulierte Welt-Schritte pro Sekunde; sie
vergleichen unterschiedliche Batchgrößen mit einer CPU-Referenz und sind
keine Trainingsrate:

| Warp-Welten | Warp CUDA (Welt-Schritte/s) | MuJoCo CPU (Welt-Schritte/s) |
| ---: | ---: | ---: |
| 1 | 101 | 28 388 |
| 8 | 812 | — |
| 16 | 1 534 | — |
| 32 | 3 218 | — |
| 64 | 6 502 | — |
| 256 | 24 981 | — |
| 1 024 | 103 174 | — |

Über alle sieben CUDA-Batches betrugen die maximalen Zustandsabweichungen
`qpos` 2.99e-10, `qvel` 4.95e-8, TCP 1.68e-8 m, Sensoren 5.11e-5,
Seillänge 4.68e-8 m und Aktuatorkraft 2.24e-10. Alle lagen innerhalb der
vorab gesetzten Grenzwerte.

Der größere Warp-Batch überholt den einzelnen CPU-Referenzlauf erst bei 1024
Welten. Daraus folgt noch keine Empfehlung für RL-Training.

### Sechs gleich gestartete Eingabeprofile

`conti-warp-trajectory` prüft Ruhe, Einzelzug, Kompression, Step, Entlastung
und Mix4 gleichzeitig in sechs Warp-Welten. Jede Welt startet aus `qpos0` und
Nullgeschwindigkeit; gegen dieselben sechs MuJoCo-CPU-Läufe werden nach jedem
zehnten 100-µs-Schritt TCP, `qpos/qvel`, Segment-Biegewinkel, Sensoren,
Seillängen und Aktuatorkräfte verglichen. Die Laufzeit beträgt 0,3 s (3000
Schritte, 301 Zustandsproben einschließlich Reset). Zusätzlich prüft der
Runner den Reset und ein 100-Schritte-Replay ab demselben Start.

| Größe | Toleranz | Einheit |
| --- | ---: | --- |
| `qpos` | 1e-5 | gemischte Modellkoordinaten |
| `qvel` | 1e-3 | gemischte Koordinaten/s |
| TCP `site_xpos` | 1e-5 | m |
| Segment-Biegewinkel | 1e-4 | rad |
| Sensorwerte | 1e-3 | Sensor-Einheit |
| `ten_length` | 1e-5 | m |
| `actuator_force` | 1e-4 | Aktuator-Kraft-Skalar |
| Reset-Sensorwerte | 1e-6 | Sensor-Einheit |

Das Referenz-XML hat denselben SHA-256 wie der konstante C-Lauf. Der lokale
CPU-Bericht wurde mit dem Trial-Parameterspfad erzeugt, aber sein effektiver
XML-Hash stimmt exakt mit `arm_reference.json` überein. Beide Trajektorien-
Läufe endeten dennoch mit `tolerance_failed`; die Grenzen blieben unverändert.

| Gerät / Fall | Messwert | Grenze | Zeitpunkt |
| --- | ---: | ---: | ---: |
| CPU, `rest`, `qvel[seg5_elem2_compression]` | 0.00191235 m/s | 0.001 m/s | 0.010 s |
| CPU, `rest`, `accel.z` | 18.4223 m/s² | 0.001 m/s² | 0.010 s |
| CUDA, `rest`, `qvel[seg5_elem3_compression]` | 0.00519298 m/s | 0.001 m/s | 0.179 s |
| CUDA, `step` vor dem Einschalten, `qvel[seg5_elem3_compression]` | 0.00509604 m/s | 0.001 m/s | 0.007 s |
| CUDA, `rest`, `accel.z` | 54.8483 m/s² | 0.001 m/s² | 0.156 s |
| CUDA, `step` vor dem Einschalten, `accel.z` | 54.5889 m/s² | 0.001 m/s² | 0.007 s |
| CUDA, `unload`, `accel.z` | 0.0153858 m/s² | 0.001 m/s² | 0.244 s |
| CPU/CUDA, Reset `accel.z` cross-backend | 7.19343e-6 m/s² | 1e-6 m/s² | Reset, 0 s |

Der `step` beginnt erst bei 0,1 s; seine Abweichung bei 0,007 s liegt noch in
der gemeinsamen unbelasteten Startphase. `qpos`, TCP, Segment-Biegewinkel,
Seillängen und Aktuatorkräfte blieben in der Trajektorie innerhalb der Grenzen.
Eine lokale 200-Schritte-Diagnose hat den ersten Nullmoment-Sprung auf die
Aktivierung der axialen Constraints eingegrenzt; Details folgen im nächsten
Abschnitt. Das erklärt den unmittelbaren Active-Set-Unterschied, ersetzt aber
keine erneute C-Abnahme der ganzen Trajektorie. **D bleibt blockiert.**
Toleranzen wurden nicht gelockert.

### Lokale Diagnose am Start: Aktivierung axialer Limits

Ein gezielter lokaler Lauf vergleicht 200 Schritte bei 0 Nm und 5 mN·m am
Motor 1: zwei identische MuJoCo-CPU-Wiederholungen gegen je einen Warp-CPU-Lauf,
gleicher `arm_reference`-XML-Hash und Startzustand, `dt=100 µs`,
`mjINT_IMPLICITFAST`, Newton-Solver mit 100 Iterationen und Toleranz 1e-10.
Die CPU-Wiederholungen sind für `qpos`, `qvel`, `qacc`, Sensoren, Seillängen
und Aktuatorkräfte exakt gleich.

Beim Nullmoment ist der erste deutliche Unterschied in Step 2 (0,2 ms):
`accel.z` ist −53,120024 m/s² bei MuJoCo und −50,561398 m/s² bei Warp
(Absolutfehler 2,558627 m/s²). Der größte `qacc`-Fehler im selben Schritt ist
10,896995 auf `seg3_elem3_compression`; die maximale `qvel`-Abweichung beträgt
0,000840223 m/s. Gleichzeitig meldet MuJoCo `nefc=8`, Warp `nefc=6`.

Die EFC-Zuordnung zeigt die konkreten zwei fehlenden Warp-Zeilen: beide sind
`mjCNSTR_LIMIT_JOINT` (Typ 3), IDs 23 und 26 (`seg3_elem2_compression` und
`seg3_elem3_compression`). Die anderen sechs aktiven Joint-Limits stimmen
überein. Vor Step 2 beträgt `distance_to_upper − jnt_margin`:

| Joint (EFC-ID) | MuJoCo CPU | Warp CPU | EFC bei Step 2 |
| --- | ---: | ---: | --- |
| `seg3_elem2_compression` (23) | −1,51e-13 m | −5,05e-12 m | MuJoCo ja, Warp nein |
| `seg3_elem3_compression` (26) | −1,52e-12 m | −5,05e-12 m | MuJoCo ja, Warp nein |

Beide Achsen liegen an der Aktivierungsgrenze des 0,2-mm-Guards; negative
Werte bedeuten, dass der Abstand innerhalb der Margin liegt.

Der installierte `mujoco-warp==3.5.0`-Quellpfad
`mujoco_warp/_src/constraint.py::_efc_limit_slide_hinge` berechnet
`pos = min(dist_min, dist_max) - jntmargin` und aktiviert bei `pos < 0`.
In Warp-CPU sind qpos-Abstand und `jnt_margin` an diesen beiden Achsen beide
auf 0,00019999999494757503 m gerundet, also `pos == 0`; die strikte Prüfung
lässt beide Zeilen aus. MuJoCo-CPU hält die Werte in höherer Genauigkeit und
liegt minimal innerhalb der Grenze, sodass es beide Zeilen anlegt. Das
korreliert direkt mit dem ersten `qacc`-/`accel.z`-Sprung und ist ein konkreter
numerischer Auslöser des Startunterschieds. Es beweist noch nicht, dass alle
späteren CUDA-Abweichungen ausschließlich dadurch entstehen.

Bei 5 mN·m blieb `nefc=0` auf beiden Backends über alle 200 Schritte. Es gab
keinen Sensorunterschied über 1e-3; die maximale Sensorabweichung betrug
0,000528712 (Sensor-Einheit), die maximale `qvel`-Abweichung 9,0516e-8 m/s.
Der erste `qacc`-Unterschied über 1e-3 war 0,017133 bei
`seg5_elem3_bend_y` nach 0,1 ms, während `accel.z` dort nur um 3,7057e-6 m/s²
abweicht. Der Lauf ändert weder Modell noch Toleranzen.

Reproduktion im lokalen Worktree mit der isolierten Warp-Venv:

```bash
PYTHONPATH=/tmp/conti-merge/vast /tmp/conti-mjwarp-venv/bin/python \
  logs/conti/vast-issue27/diagnose_first_divergence.py
PYTHONPATH=/tmp/conti-merge/vast /tmp/conti-mjwarp-venv/bin/python \
  logs/conti/vast-issue27/inspect_step2_prestate.py
```

JSON und Diagnose-Skripte unter `logs/conti/vast-issue27/` sind lokal und
ignoriert; sie fehlen nach Pull. Die Aktivierungsgrenze ist damit als
unmittelbarer Auslöser belegt, aber D bleibt bis zu einer überprüften
numerischen Behandlung und erneuter C-Trajektorienabnahme blockiert. Es wurden
weder Guard noch Toleranzen geändert.

Die Berichte unter `logs/conti/vast-issue27/` sind worktree-lokal und ignoriert:
[CUDA-Trajektorie](../../logs/conti/vast-issue27/warp-trajectory-cuda.json),
[lokale CPU-Trajektorie](../../logs/conti/vast-issue27/warp-trajectory-local-cpu.json),
[200-Step-Diagnose](../../logs/conti/vast-issue27/first-divergence.json),
[Step-2-Constraint-Zuordnung](../../logs/conti/vast-issue27/step2-prestate.json),
[konstanter CUDA-Lauf](../../logs/conti/vast-issue27/warp-benchmark.json) und
[Arm-Smoke](../../logs/conti/vast-issue27/arm-smoke-summary.json).

### C1 · Axialen Startoffset lokal geprüft

Vier Starts wurden über alle 15 Axial-Slides geprüft: unverändertes `qpos0`
sowie 10 nm, 100 nm und 1 µm zusätzliche Kompression. Jeder versetzte Start
bildet `float32(qpos0 − offset)` einmal und kopiert genau diesen Wert in beide
Backends. Alle liegen innerhalb der Joint-Range; XML-Hash und Toleranzen
blieben unverändert. Die drei Offsets bestanden einen 20-Schritt-Vergleich.
Der unmittelbare `mj_resetData`-Restore scheiterte für jeden Fall an
`sensordata` mit 7.193e-6, 6.632e-6, 1.062e-6 und 4.018e-6 gegenüber 1e-6.

Der 1-µm-Start bestand den 100-Schritte-Replay, doch die vollständige lokale
0,3-s-Trajektorie scheiterte weiter. `rest` `accel.z` erreichte bei 115 ms
67.1159 m/s², gegenüber 0.001 m/s². Der erste sampled Sensor-breach war
17 ms. `qvel` erreichte bei 176 ms 0.004759 m/s, gegenüber 0.001 m/s, mit
erstem sampled breach bei 118 ms.

Die Axial-Active-Sets wurden jeweils aus dem Backend-Zustand zum gleichen
Simulationszeitpunkt vor dem nächsten Schritt verglichen. Sie stimmen für alle
Profile von Schritt 0 bis 200 (20 ms) überein. Danach weicht das
Ruheprofil erstmals bei 111 ms ab, vier Millisekunden vor dem größten
`accel.z`-Fehler. Dort hat Warp zusätzlich `seg5_elem1_compression` aktiv.
Beim Entlastungsprofil entsteht die erste Abweichung bei 174.1 ms. Der
separate normale `RobotWorldEnv.reset(seed=613)` landet nach 0.86 s Settling
mit allen Axial-Slides 1.486 bis 2.358 mm unter dem oberen Anschlag und ohne
axiale Limitzeilen. Zwei gleiche Seeds ergaben bitgleiche CPU-Resetzustände.

Das Offsetexperiment behebt den späteren Cross-Backend-Fehler nicht.
**D bleibt blockiert.** Details und Reproduktionsbefehle stehen in der
[C1-Übergabe](conti-vast-c-uebergabe.md). Die neuen JSON-Berichte liegen lokal
und ignoriert unter `logs/conti/vast-issue27/`.
