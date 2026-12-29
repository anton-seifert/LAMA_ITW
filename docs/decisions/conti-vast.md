# Vast-Etappe A: vorhandenes SSH-Worktree und geprüfte Snapshots

[#27](https://github.com/anton-seifert/LAMA_ITW/issues/27) · [Versuch](../experiments/conti-vast.md)

## Entscheidung

Die erste nutzbare Etappe bleibt eine lokale Steuerungs- und Rücktransfer-
Vorbereitung. `conti-vast` erwartet eine schon eingerichtete Maschine mit
SSH-Config-Alias, vorhandenem Worktree, Python-Umgebung, tmux und rsync.
Start setzt standardmäßig `WANDB_MODE=offline` und `MUJOCO_GL=disable`; W&B
online ist nur mit explizitem `--online` aktiviert. `disable` vermeidet
Renderer-Initialisierung für Headless-Training. Die CLI legt weder Maschinen
an noch überträgt sie Quellcode oder verwaltet Schlüssel.

Rücktransfer nimmt nur den Checkpoint-Ordner an. Vor der atomaren
Veröffentlichung prüft er das SHA-256-Manifest, JSON-Metadaten, XML-Hash und
Policy-ZIP. Er deserialisiert `config.pkl` nicht. `rr` öffnet den importierten
Run erst nach ausdrücklicher Auswahl; nur Checkpoints aus dem eigenen
vertrauenswürdigen Worktree importieren. Jede Übertragung bekommt einen neuen
Snapshot-Namen, damit lokale Ergebnisse unangetastet bleiben. Monitor- und
Tracking-Dateien sind nicht Teil eines Zwischen-Snapshots.

## Warum und wann erneut prüfen

Der vorhandene Runner schreibt `checksums.json` nach dem Modell und den
zugehörigen Normalisierungsstatistiken. Das Manifest ermöglicht, laufende
oder unterbrochene Kopien zurückzuweisen, ohne einen halben Checkpoint für
`rr` sichtbar zu machen. `--source` deckt dieselbe Validierung offline ab.

Die Entscheidung erneut prüfen, wenn regelmäßige vollständige Ergebnisarchive
oder echte Trainingsfortsetzung gebraucht werden. Dafür braucht es einen
getrennten Vertrag für Live-Logs und atomare Snapshot-Versionen; Resume braucht
zusätzlich persistierten Algorithmus-, Environment-, Callback- und RNG-Zustand.
Ein ausgewählter Policy-Checkpoint allein liefert diesen Zustand nicht.

## Etappen B/C: Warp bleibt ein optionaler Messpfad, D ist blockiert

Der Warp-Check wird als opt-in CLI mit isolierten, exakt gepinnten
Direktabhängigkeiten geführt (`numpy==2.4.0`, `mujoco==3.4.0`,
`mujoco-warp==3.5.0`, `warp-lang==1.11.0`). Der lokale CPU-Probeweg erhält
`IMPLICITFAST` bei der Konvertierung und führt diesen Integratorzweig aus.
Der Check belegt die Modellkonvertierung, Sensor-/Tendon-Daten und einen
einzelnen endlichen Schritt. Er macht Warp nicht zum Trainingsbackend.

Der konstante C-Messlauf mit `cuda:0` bestand auf dem RTX 4080 für die Batches
1/8/16/32/64/256/1024 und alle festen Toleranzen. Das höchste Aggregat lag
bei 103 174 simulierten Welt-Schritten/s für 1024 Welten; ein einzelner
MuJoCo-CPU-Referenzlauf lag bei 28 388/s. Das ist ein Batch-Durchsatzvergleich,
keine Trainingsrate und kein Freigabekriterium für D.

Die nachfolgende 0,3-s-Trajektorienprüfung auf RTX A4000 mit sechs Welten und
dem identischen `arm_reference`-XML überschritt weiterhin unveränderte Grenzen.
`accel.z`-Abweichungen sind 54.8483 m/s² (`rest`, 0,156 s), 54.5889 m/s²
(`step` vor dem 0,1-s-Einschalten, 0,007 s) und 0.0153858 m/s² (`unload`,
0,244 s), gegenüber 0,001 m/s². qvel-Abweichungen sind 0.005193 m/s (`rest`,
0,179 s) und 0.005096 m/s (`step` vor dem Einschalten, 0,007 s), gegenüber
0,001 m/s. Reset-`accel.z` liegt 7,1934e-6 m/s² gegenüber 1e-6 m/s².
Der lokale CPU-Lauf zeigt denselben No-load-Fall. Vollständige Werte,
Zeitpunkte und Einheiten stehen im [Versuch #27](../experiments/conti-vast.md)
und in den worktree-lokalen JSON-Berichten unter `logs/conti/vast-issue27/`.

Eine lokale 200-Step-Diagnose fand den unmittelbaren Nullmoment-Auslöser:
bei Step 2 sind zwei obere Axial-Limit-Constraints auf MuJoCo-Seite aktiv
(`seg3_elem2_compression`, `seg3_elem3_compression`), fehlen aber in Warp.
Warp rundet qpos-Abstand und 0,2-mm-`jnt_margin` auf denselben float32-Wert;
der installierte Constraint-Code aktiviert nur bei `pos < 0`, sodass `pos == 0`
die beiden Zeilen ausschließt. Die MuJoCo-CPU-Wiederholung war bitgleich.
Das erklärt den ersten `qacc`-/`accel.z`-Sprung, aber nicht abschließend alle
späteren CUDA-Abweichungen. Der in C1 geprüfte qpos-Offset von 1 µm macht die
Start-qpos exakt gleich und hält die sechs Axial-Active-Sets bis 20 ms
identisch. Nach 111 ms weicht das Ruheprofil wieder ab, vier Millisekunden
vor dem `accel.z`-Maximum von 67.1159 m/s². qvel überschreitet 1e-3 m/s zuerst
bei 118 ms und erreicht 0,004759 m/s bei 176 ms. Der Offset beseitigt die
spätere numerische Abweichung daher nicht. Beim normalen RL-Reset liegt der
Arm nach Settling mehrere Millimeter innerhalb des axialen Bereichs.

Das aktuelle lokale C2-Diagnoseformat hält die Toleranzen fest und behandelt
nur den Cross-Backend-Wert `accel.z` bei Reset t=0 diagnostisch. Andere
Resetwerte, post-reset Sensorwerte, Trajektorienmetriken und der 100-Step-
Replay bleiben im Gate. Der CPU-Lauf mit 1-µm-Offset bleibt `tolerance_failed`;
qvel und `sensordata` reißen die Grenzwerte während der Trajektorie. Die
vollständigen Rohwerte stehen in der [C1–C3-Übergabe](../experiments/conti-vast-c-uebergabe.md)
und dem Hauptversuch. Der aktuelle JSON-Rohbericht ist worktree-lokal und
ignoriert.

C3 ist nur als historische Durchsatzdiagnose im Recovery-Snapshot erhalten:
Bei Batch 8192 wurden dort 630.002 Welt-Schritte/s für Eager und 1.048.757
für CUDA Graph notiert. Der Status war `diagnostic_complete`,
`acceptance_gate_passed=false`; Rohreport und Runner fehlen im aktiven Clone
und Recovery-Verzeichnis. Diese Zahlen sind nicht neu verifiziert und keine
Freigabe.

Der G2-Tracevergleich wurde ebenfalls eingeordnet: Der Remote-`final_eval`-
und der lokale Replay liefen beide mit CPU MuJoCo; nur das Training verwendete
Warp CUDA. Die früher angegebenen kleinen Trace-Differenzen sind deshalb
CPU-zu-CPU und kein Cross-Backend-Nachweis. Ein reproduzierbarer
Mehrseed-/Backendvergleich ist als `conti-modular-compare` ergänzt; der kleine
lokale Smoke bleibt ein Integrationstest, kein Qualitätsvergleich. Kosten
werden nur mit belegtem Tarif geschätzt.

**Entscheidung:** D bleibt blockiert. Vor einer erneuten Freigabe ist eine
robuste numerische Behandlung der späteren Active-Set-Abweichungen festzulegen
und die vollständige C-Trajektorie mit denselben Grenzwerten erneut zu prüfen.
Die Reset-Sensorgrenze bleibt unverändert; die einzige diagnostische
Ausnahme gilt für `accel.z` bei t=0. Die Messungen belegen weder ein Training-
Speedup noch eine Policy-Verbesserung oder Hardwarebereitschaft.

Neuere MuJoCo-Warp-Versionen dürfen nicht ohne erneute Integrator- und
Modellprüfung eingesetzt werden. Die [3.5.0-Kompatibilitätsangaben](https://pypi.org/project/mujoco-warp/3.5.0/)
und die [offizielle Projektseite](https://github.com/google-deepmind/mujoco_warp)
sind dafür Ausgangspunkte; der lokale Quellpfad der installierten 3.5.0-Version
ist zusätzlich geprüft worden.
