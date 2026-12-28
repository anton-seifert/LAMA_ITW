# Conti · Übergabe für den nächsten Chat

**Stand 28.12.2026 · Branch `codex/conti-workspace` · V3.4-Workspace und Hüllenvergleich.**
Vor Änderungen `git status -sb` prüfen: der Arbeitsbaum hat weitere lokale
Änderungen. Messdaten unter `logs/conti/` sind lokal.

## Issue #22 · Sweep und Hüllen

V3.4: 18 verschiedene Muster × drei Seeds × 2.000 Controls auf dem 0,2‑N·m-
Modell; 54 Spuren, 108.000 Controls, 10,80 Mio. TCP-Samples. Sechs Worker
(`nice +15`, BLAS=1), RAM-Schwelle 1,5 GB, keine Pause, 181,9 s Wandzeit.
Gefaltete Werte nutzen `r=hypot(x,y)`, signiertes XZ bleibt separat.

| Vereinigung | r-z | Rotierte 3D-Schätzung | Lücke /48 | Außen r≥350 mm |
| --- | ---: | ---: | ---: | ---: |
| Langsam+schnell | 699 | 104.544 | 17 | 51 |
| Alle 41 alten Reihen | 807 | 119.876 | 41 | 94 |
| Alle 113 Reihen | 817 | 121.812 | 41 | 101 |

V3.1 langsam+schnell + V3.4 Random Bursts ergibt 722 r-z-Zellen, 107.400
Rotationsvoxel und 25/48 Lückenzellen; gegenüber allen alten Reihen bleiben
+8 r-z und +1.740 Voxel neu, die Gesamt-Lücke bleibt 41/48.

**Karten** · [Gesamtvergleich](../logs/conti/experiments/sweep-v3.4-patterns-20261228/gesamtvergleich.html) · [Hüllenkurven](../logs/conti/experiments/sweep-v3.4-patterns-20261228/huellenvergleich.html) (lokal). Die Startauswahl bleibt langsam+schnell+Bursts. Startwerte: innen PCHIP, außen adaptiver PCHIP, vier zusätzliche Stützpunkte, Glättung 0 %, Toleranz 0 mm, Pad 9 mm, beide Endpunkte fixiert. Der x-y-Blick trennt direkte TCP-Zellen von geglätteten Schätzvoxel. Spline/Bézier/adaptiver PCHIP formen die Kurve mit fixierten Endpunkten; Rohkurve und Kreise kennzeichnen posthoc gesetzte Punkte. L=500 mm aus unbelastetem `qpos_spring`, g=0; Reset-`qpos0`=497 mm wird nicht verwendet. Vergleichszahlen und Reproduktion: [V3.4-Bericht](experiments/conti-workspace.md#v34--interaktiver-vergleich-geglatteter-hüllen).

Der gemischte Live-Fit liefert 893 r-z-Zellen, 135.816 rotierte Schätzvoxel und 46/48 obere Lückenzellen; die Tabellenspalte mit 933 Zellen vergleicht adaptiv/adaptiv.

**Entscheidung:** Kurven, Rotation und Hüllen bleiben Schätzungen; keine Workspace-, RL-, Trainings- oder Testdaten geändert. V1 mit 0,01 N·m ist wegen anderem XML-Hash ausgeschlossen. Die sieben fehlenden oberen Zellen nur bei konkretem Bedarf mit unabhängigen 3D-Richtungen prüfen. Die historische 105.320-Rotationskontrolle besteht.

## Weitere offene Themen

| Thema | Stand / nächster Schritt |
| --- | --- |
| [#24 Checkpoint-Auswahl](https://github.com/anton-seifert/LAMA_ITW/issues/24) | Vorschlag: 40 feste Vorauswahlfälle, 20 wechselnde separat auswerten. |
| [Arm und Workspace](experiments/conti-voxels.md) | 26.315 besuchte obere 10-mm-Voxel; 19.739 fürs Training reserviert. |
| [45° pro Modul](experiments/conti-validation.md) | Reset und Bewegung getrennt bewerten; Grenzwert wirkt über Reward. |
| [#5 Mechanik](experiments/conti-mechanics-robustness.md) | Progressiv ohne frühen Anschlag bleibt Messkandidat; 70 mm/30 mm ist ein Wegschätzwert ohne harten Anschlag. Policy-freies [Viermodul-Profil](../robots/conti/experimental_profile.md): exakt 100 mm je Modul/400 mm gesamt. Video-Sweep bevorzugt d=.015 für Gesamtspur-RMS, d=.009 für Peakquoten; statische Biegekurven-Gegenprobe widerspricht der Video-Biegung. Kein RL-Standard gewählt. |

Generator, Baseline und Training blieben unverändert. Reproduktion des Mechanik-Probes:
`python -m robots.conti.mechanics_probe --output /tmp/conti-mechanics.json`.
Video-Dämpfungsspuren und Viewer liegen lokal gitignored unter
`logs/conti/experiments/mechanics-damping-20261227/`; beide Sweep-Kommandos
und die Viewer-Erzeugung stehen im [Experiment](experiments/conti-mechanics-robustness.md).
Die separate [Glaslasten-Messung](experiments/conti-axial-glass.md) hat
`L0=100,7 mm` und fünf zugeordnete Massen (316/402/540/690/760 g) bis
12,7 mm Verkürzung; ihr 1,057-mm-Fit wurde nicht in den Videosweep übernommen.
Offen ist nur der größere Verkürzungsbereich. Die [Warp-Entlastung](experiments/conti-axial-warp.md)
ist eine separate Constraint-Diagnose.
Der neue Profilwert 100,0 mm ist eine getrennte Modellvorgabe; die historische
Glaslasten-Rohmessung bleibt unverändert. Die vorläufige Kennlinie ergibt bei
30 mm formal 383,04 N, unbestätigt und ohne reale Lastprognose.
