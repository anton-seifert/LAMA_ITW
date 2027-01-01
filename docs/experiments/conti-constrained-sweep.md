# Kalibrierter CPU-Sweep für vier und fünf Module

[Issue #31](https://github.com/anton-seifert/LAMA_ITW/issues/31) · [Entscheidung](../decisions/conti-constrained-sweep.md)

Der optionale Sweep misst zwei Ziele pro Grundspur. Das Höhenziel minimiert
den Abstand zur Zielhöhe 2,25 mm. Das Flächenziel bewertet den Zuwachs direkt
belegter r-z-Zellen. Der kombinierte V3.5-Fit verwendet die Punkte aller
ausgewählten Fortsetzungen und einmal die gemeinsamen Grundspuren.

## Reproduktion

MuJoCo 3.4.0, ein C-Compiler und die Python-Abhängigkeiten des Repos sind
erforderlich. Die sieben Grundspuren entstehen deterministisch aus dem
vorhandenen V3.5-Plan mit vier Dreiecksprofilen und drei Bursts mit festen
Seeds. Jeder Aufruf erstellt ein neues lokales Ausgabeverzeichnis. Die sechs
Worker bearbeiten voneinander unabhängige Spuren bzw. Kalibrierlasten.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m robots.conti.constrained_sweep four-local-axial logs/conti/constrained-four
python -m robots.conti.constrained_sweep five-v35 logs/conti/constrained-five
```

Der Vierer verwendet das lokale Axialprofil, der Fünfer das generierte
#23-Modell mit 3 Elementen pro Modul. Beide verwenden 100 µs Physik und
10 ms Kontrollperiode. Für die Konstantlastkalibrierung gelten Ruhekriterien,
Floor-Kontaktfreiheit und eine Winkelsumme unter 180°. Einzelne
Kalibrierproben erreichen Höhen unter 2 mm. Grund- und Fortsetzungspfade
werden ab der ersten Probe an der 2-mm-Untergrenze und gegen die strikt
kleinere Winkelsumme als 180° geprüft. Die Zellenraster beginnen bei 2 mm
und verwenden 10 mm Kantenlänge.

`summary.json` enthält Modellidentität, Zeiten je Phase, Replay-Nachweise und
die Rohspur-Manifeste. `calibration.json` enthält die einzeln gemessenen Caps
und Mindesthöhen. `workspace.npz` enthält die direkt belegten r-z-Zellen
und V3.5-Voxelmengen. Die inneren und äußeren Konturen liegen in
`contours.json`. Software, Modellparameter, Checkpoints und Pulspräfixe
werden je Lauf neu aufgelöst. Die In-Memory-Zwischenspeicherung der Präfixe
ist an Modell, Pfad, Checkpoint, Kommando und Dauer gebunden.

## Archivierte Referenz

Die vollständige Rohpunktvereinigung ergibt beim Vierer 670 direkt gemessene
r-z-Zellen, 84.346 Workspace-Voxel und 2,190 mm Mindesthöhe. Beim Fünfer sind es
722 Zellen, 125.935 Voxel und 2,216 mm. Die vollständigen Referenzmengen und
die Grafiken liegen im Issue-Worktree unter
`logs/conti/issue31-combined/full-union/`. Ein optionaler Vergleich liest sie
über `--reference` und `--reference-contours` nach dem Lauf.

## Diagnose vor Übernahme der historischen Suchstrategien

| Modell | Dauer (s) | r-z-Zellen | 3D-Voxel | Volumenabweichung | 3D-IoU | Größte Konturdifferenz (mm) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Vierer | 389,382 | 606 | 86.006 | +1,97 % | 93,83 % | 41,10 |
| Fünfer | 658,510 | 749 | 133.819 | +6,26 % | 93,40 % | 25,93 |

Die sieben Grundspuren reproduzieren pro Modell alle 2.217.407 TCP-Punkte
bitgenau. Die Vierer-Kalibrierung reproduziert 20 Caps bis auf Rundung, die
Fünfer-Kalibrierung 19 Caps exakt. Die niedrigste bestandene Kalibrierprobe
erreicht −57,966 mm beim Vierer und −58,082 mm beim Fünfer. Alle ausgewählten
Sweep-Pfade halten die 2-mm-Untergrenze und bleiben unter 180°.

Beim Vierer verändert die vereinfachte Höhensuche gegenüber der
Höhenreferenz 41 neue und 57 fehlende Rasterzellen. Die vereinfachte
Flächensuche ergibt 22 neue und 82 fehlende Zellen. Beim Fünfer stimmt die
Flächensuche in allen 682 Rasterzellen überein. Das Höhenraster umfasst
31 neue und drei fehlende Zellen. Die Diagnoseläufe liegen lokal unter
`logs/conti/issue31-combined/full-union/cold-reference-calibration/`.

## Geometrieprüfung mit nachgebildeten Suchstrategien

| Modell | Gesamt (s) | Kalibrierung | Grundspuren | Höhensuche | Flächensuche | Replay | Fit |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Vierer | 432,157 | 130,918 | 24,059 | 115,813 | 111,049 | 27,906 | 9,698 |

Die Vierer-Zeit wurde bei zeitweise parallel laufendem pytest gemessen.

Der Vierer erreicht exakt 670 r-z-Zellen und 84.346 Workspace-Voxel. Der
Mengenvergleich ergibt für Raster und Workspace jeweils 100 % IoU. Innen-
und Außenkontur weichen höchstens 5,69 × 10⁻¹⁴ mm ab. Die sieben Grundspuren
und je sieben Höhen- und Flächenfortsetzungen bestehen das unabhängige Replay.

## Isolierte Kaltläufe

Sechs Worker pro Modell, Vierer vor Fünfer. Die Vollsuite war vor Beginn
der Zeitmessung beendet.

| Modell | Gesamt (s) | Kalibrierung | Grundspuren | Höhensuche | Flächensuche | Replay | Fit |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Vierer | 428,095 | 130,220 | 23,379 | 111,778 | 111,643 | 28,370 | 9,898 |
| Fünfer | 623,805 | 138,432 | 49,335 | 219,533 | 133,585 | 58,975 | 10,530 |

Beide Modelle reproduzieren das direkte Raster und das vollständige
3D-Voxelset exakt. Die größte Konturdifferenz beträgt beim Vierer
5,69 × 10⁻¹⁴ mm und beim Fünfer 0 mm. Je Modell bestehen alle 21 ausgewählten
Pfade die Grenzen und das unabhängige Replay. Die Vollsuite meldet
272 bestandene Tests, 17 Skips und 133 bestandene Subtests. Die lokalen
Berichte und Messdaten liegen unter
`logs/conti/issue31-combined/full-union/cold-isolated/`.
