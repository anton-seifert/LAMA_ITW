# Issue #27 · C1-Übergabe: Start am Axial-Guard

**Arbeitsstand:** Branch `codex/conti-vast-ai`, Worktree
`/tmp/conti-merge/vast`; vorhandene lokale Pipeline-Änderungen sind uncommitted
und bleiben unangetastet. Dieser Bericht ist eigenständig lesbar.

## Kurzfassung

Die längs beweglichen Segmente dürfen sich bis `qpos=0` strecken. Der XML-
Start liegt bei drei Elementen knapp davor: `qpos=−0,2 mm` je Axial-Slide.
Der Guard ist eine 0,2-mm-Zone, in der MuJoCo Constraint-Zeilen aktivieren
kann. Mehr negative qpos heißt stärkere Kompression:

```text
stärker zusammengedrückt  ←  qpos < −0,2 mm  |  Start −0,2 mm  →  qpos 0 mm
                                                        Guard-Kante      maximal gestreckt
```

Vor der ersten PPO-Aktion setzt der normale RL-Reset den Roboter zurück,
legt ein konstantes, gezogenes Startdrehmoment an und lässt die Physik bis
zu 0,1 s Ruhe (höchstens 7 s) laufen. Die bisherige Warp-C-Trajektorie startet
direkt bei `qpos0` und überspringt dieses Settling. Sie untersucht daher
Startkompatibilität, nicht die tatsächliche Policy-Startverteilung.

**C1-Status:** Der vorgeschlagene qpos-Offset wurde noch nicht experimentell
ausgeführt. Wegen des knappen Nutzerlimits sind keine neuen Läufe gestartet;
der Offset bleibt ein offener Versuch. Es gibt keine Änderung an XML,
Physik, Anschlägen, Toleranzen oder Trainingscode.

## Frage

Der MuJoCo-Warp-Vergleich startet im XML-Zustand genau auf der Aktivierungs-
schwelle der axialen Slides. In MuJoCo CPU entstehen bei Nullmoment zwei
Constraint-Zeilen, in Warp CPU fehlen sie. C1 prüft, ob ein kleiner, für beide
Backends gleicher qpos-Offset in den freien Innenbereich die Abweichung
vermeidet. Das Experiment darf XML, Physik, echte Anschläge, Toleranzen oder
die Trainingspipeline nicht ändern.

## Guard und Axialanschlag

Jedes `*_compression`-Slide hat pro Element eine zulässige Koordinate
`[-max_compression / elements, 0]`. `qpos=0` ist der obere axiale Anschlag;
der Guard ist die separate Constraint-Aktivierungsmargin, nicht ein zusätzlicher
Weg und nicht die Grenze, die physisch überschritten werden darf. Das Modell
setzt `jnt_ref=-guard`, den Startkörper auf `h-guard` und `jnt_margin=guard`.
Dadurch liegt `qpos0` nominell bei `-guard`, also an der Aktivierungsschwelle.
Bei drei Elementen und den Referenzparametern beträgt der Guard 0,2 mm je
Element. Der Offsetversuch bewegt nur die kopierten Start-qpos-Werte weiter
in Richtung Kompression; Modell und Anschlag bleiben gleich.

## XML-Start gegenüber RL-Reset

Die bisherige `conti-warp-trajectory`-Prüfung erstellt frische `MjData`- und
Warp-Daten bei `qpos0`, Nullgeschwindigkeit und steuert danach direkt sechs
definierte Profile. Das ist ein sauberer Cross-Backend-Starttest, aber nicht
der normale RL-Reset.

`RobotWorldEnv.reset()` führt `mj_resetData` aus, zieht bei normalem Reset
ein konstantes Startdrehmoment je Motor, und integriert, bis TCP- und
Gelenkgeschwindigkeiten während des konfigurierten Ruhefensters unter ihren
Grenzen liegen. Im Workspace V2 ist das Startdrehmoment höchstens 75 % von
10 mN·m, das Ruhefenster 0,1 s und das Timeout 7 s. Ein expliziter Replay-
Reset kann stattdessen ein festes `start_torque` setzen. Der Modellstart-
Offsetversuch belegt daher allein noch keine Gleichheit zum Trainingsreset.

## Bisheriger Ablauf und Messwerte

Das Referenz-XML hat SHA-256
`2250616d54232eddab918e39230cb68b3e823c2780d96c451dcee67816ab8984`,
`dt=100 µs`, `mjINT_IMPLICITFAST`, Newton-Solver mit 100 Iterationen und
Toleranz `1e-10`. MuJoCo ist 3.4.0, MuJoCo-Warp 3.5.0 und Warp 1.11.0; die
optionale Umgebung liegt isoliert unter `/tmp/conti-mjwarp-venv`.

| Versuch | Umfang | Beobachtung |
| --- | --- | --- |
| Konstante CUDA-Last | 128 Schritte × 3 Wiederholungen; Batches 1, 8, 16, 32, 64, 256, 1024 | Alle festen Grenzwerte bestanden; bei Batch 1024 103 174 Welt-Schritte/s gegenüber 28 388/s für einen MuJoCo-CPU-Lauf. Kein Trainings-Speedup-Nachweis. |
| Sechs CUDA-Profile | 6 Profile parallel, je 3000 Schritte / 0,3 s; Vergleich alle 10 Schritte plus Übergänge; 301 Proben inkl. Reset | Nicht bestanden. `rest` `accel.z` 54,8483 m/s² bei 0,156 s; `step` vor Drehmomentanstieg 54,5889 m/s² bei 0,007 s; `unload` 0,0153858 m/s² bei 0,244 s. Grenze jeweils 0,001 m/s². `rest` qvel 0,005193 m/s bei 0,179 s, `step` qvel 0,005096 m/s bei 0,007 s; Grenze 0,001 m/s. Reset-`accel.z` cross-backend 7,1934e-6 m/s², Grenze 1e-6. |
| Lokaler Start, 0 Nm | 200 Schritte MuJoCo CPU × 2 und Warp CPU | CPU-Wiederholungen für qpos, qvel, qacc, Sensor, Tendonlänge und Kraft exakt gleich. Erster deutlicher Cross-Backend-Unterschied Step 2 / 0,2 ms: `accel.z` −53,120024 vs. −50,561398 m/s²; `nefc` 8 vs. 6. |
| Lokaler Start, 5 mN·m an Motor 1 | gleiche 200 Schritte | `nefc=0` auf beiden Backends. Kein Sensorfehler über 1e-3; maximale qvel-Abweichung 9,0516e-8 m/s. |

Im Nullmoment-Step 2 sind die zwei zusätzlichen MuJoCo-Zeilen obere
`mjCNSTR_LIMIT_JOINT`-Constraints: ID 23 `seg3_elem2_compression` und ID 26
`seg3_elem3_compression`. Für beide beträgt `distance_to_upper − jnt_margin`
in MuJoCo −1,51e-13 bzw. −1,52e-12 m und in Warp −5,05e-12 m. Warp qpos-
Abstand und Margin sind nach float32-Konvertierung identisch.
`mujoco_warp==3.5.0` berechnet in `_efc_limit_slide_hinge` `pos=min(dist)-margin`
und aktiviert nur bei `pos < 0`; Gleichheit lässt diese zwei Zeilen aus.
Das erklärt den ersten Startsprung über den Active Set, aber nicht abschließend
die späteren CUDA-Abweichungen.

## Unveränderte Vergleichsgrenzen

Die 0,3-s-Trajektorie nutzt dieselben Grenzen in allen C1-Vergleichen:

| Größe | Maximum | Einheit |
| --- | ---: | --- |
| qpos | 1e-5 | gemischte Koordinaten |
| qvel | 1e-3 | gemischte Koordinaten/s |
| TCP `site_xpos` | 1e-5 | m |
| Segment-Biegewinkel | 1e-4 | rad |
| Sensorwerte | 1e-3 | Sensor-Einheit |
| Tendonlänge | 1e-5 | m |
| Aktuatorkraft | 1e-4 | Aktuatorkraft-Skalar |
| Reset-Sensorwerte | 1e-6 | Sensor-Einheit |

Kein Grenzwert wird nach Messergebnissen verändert.

## Reproduktion

Im Worktree `/tmp/conti-merge/vast` mit der isolierten Warp-Venv:

```bash
PYTHONPATH=/tmp/conti-merge/vast /tmp/conti-mjwarp-venv/bin/python \
  -m robots.conti.warp_trajectory --device cpu --duration-s 0.3 \
  --sample-every-steps 10 --parameters robots/conti/arm_reference.json \
  --output logs/conti/vast-issue27/warp-trajectory-cpu.json
```

Für CUDA ist nur das Gerät zu tauschen (`--device cuda:0`) und vor jedem
Timing oder abschließenden Bericht `wp.synchronize_device` auszuführen. C1
vergleicht Offsetwerte zuerst kurz auf CPU; den Bericht nennt er mit dem
ausgewählten Offset, den sechs Profilen und dem vollständigen Resetvergleich.

## C1-Ablauf und Grenzen (noch offen)

1. Verifiziere, dass der Offset auf allen 15 Slides innerhalb der zulässigen
   qpos-Range bleibt und auf MuJoCo wie Warp exakt denselben effektiven Start
   setzt. XML-SHA und Modellsummary müssen unverändert bleiben.
2. Wähle lokal aus wenigen kleinen Offsetwerten nur einen Kandidaten, der
   Constraint-Aktivierung am Start konsistent macht und den Kurzvergleich
   innerhalb der bestehenden Toleranzen hält.
3. Führe für den Kandidaten die komplette 0,3-s-Prüfung mit allen sechs
   Profilen aus und vergleiche zusätzlich Reset-Wiederholung und 100-Step-
   Replay mit unveränderten Grenzwerten.
4. Falls C1 scheitert, berichte die erste Beobachtung der realen
   `RobotWorldEnv.reset()`-Rückgabe nach regulärem Settling getrennt von den
   ersten Physikschritten. Eine Policy-Messung am ersten Reset-Observation
   ist kein Beleg für identische XML-Startschritte.

Die Offsetmessung ist Diagnostik für den Startzustand, keine Änderung der
RL-Reset-Logik. Ein bestandener lokaler CPU-Vergleich gibt C oder D nicht frei:
die sechs CUDA-Trajektorien müssen später mit denselben Grenzwerten geprüft
werden. C1 ist bis zu einem expliziten Folgeauftrag offen; kein Offsetresultat
liegt vor und es wurde keine Instanz gemietet.

Zusätzlich zum C1-Probeauftrag liegt aus dem Hauptrepo-Run
`20261227-042004-arm` die Reviewnotiz vor: 26 Worker, Eval 12 bei 9.360.000
Transitions nach ungefähr 57.795 s. Der dortige Aktuatorwert von 0,2 N·m ist
20-mal der 0,010-N·m-Referenzgrenze des Vast-Warp-Modells; diese Resultate sind
deshalb nicht direkt mit den hier verwendeten C-Profilen vergleichbar.
