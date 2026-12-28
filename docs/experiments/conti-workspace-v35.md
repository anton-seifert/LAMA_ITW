# Sweep V3.5 · persistenter 2D-Arbeitsraum

29.12.2026 · [Issue #22](https://github.com/anton-seifert/LAMA_ITW/issues/22)
· Workspace-Branch. Dieses Experiment erzeugt einen getrennten, versionierten
Raw-Cache und leitet daraus Mess-, Rotations-, Hüllen- und finale Zellen ab.
Es erzeugt keine Split-Zuordnung und ändert keine RL-Ziele.

## Modell und Aufnahme

Gemessen wurde mit dem effektiven 0,2-N·m-Modell (Modell-SHA-256
`456995778793b2ac254986664c655a14a5bb05b7474c2634c2882a9ecf295fbe`), fünf
Modulen à 100 mm, 100 µs Physik und 10 ms Control. Die Hüllengrenze
`L=500 mm` stammt aus `qpos_spring` bei g=0. Ein eigener MuJoCo-CPU-Worker
lief mit `nice +15` und BLAS=1; der RAM-Wächter pausiert unter 1,5 GB.

Der frische Cache und ein anschließender vollständiger Force-Lauf zeichneten
die sieben Spuren neu auf. Die gespeicherten TCP- und Control-Arrays stimmen
bitgenau mit den lokalen historischen V3.1/V3.4-Referenzspuren überein.
Die Referenzdateien wurden nur gelesen.

| Spur | Controls | TCP-Samples | Messzeit |
| --- | ---: | ---: | ---: |
| V3.1 slow shared | 6.826 | 682.601 | 48,3 s |
| V3.1 slow independent | 6.826 | 682.601 | 49,7 s |
| V3.1 fast shared | 1.261 | 126.101 | 8,8 s |
| V3.1 fast independent | 1.261 | 126.101 | 8,8 s |
| V3.4 burst, Seed 20261231 | 2.000 | 200.001 | 14,3 s |
| V3.4 burst, Seed 20261232 | 2.000 | 200.001 | 14,7 s |
| V3.4 burst, Seed 20261233 | 2.000 | 200.001 | 13,8 s |
| **Gesamt** | **22.174** | **2.217.407** | **162,7 s** |

Es gab keine RAM-Pausen. Die vier Dreiecke stammen aus V3.1; die drei
2000-Control-Bursts verwenden die fest gespeicherten Seeds. Bei `--force`
wird ein neuer Raw-Ordner vollständig geschrieben und erst nach erfolgreicher
Prüfsummenprüfung als letzter Datensatz markiert.

## Layer und Raster

Der versionierte Workspace enthält `measured_cells` aus den gemessenen TCPs,
`rotated_cells` als Rotationsschätzung, `hull_cells` als Hüllenschätzung und
`workspace_cells` als deduplizierte Messung-plus-Hülle. Alle finalen
Zellzentren liegen innerhalb des euklidischen 500-mm-Limits. Für die Hülle
werden `r=hypot(x,y)`, echte 1°-Polar-Bins und leere Bins ohne Ergänzung
verwendet. Der initiale Fit ist innen kubischer PCHIP, außen adaptiver PCHIP
mit vier inneren Stützpunkten, 0 mm Toleranz, 9 mm Pad und fixierten Enden.

| Raster | Direkte Zellen | Rotationsschätzung | Hülle | Final | eindeutige Vereinigung aller Layer | JSON-Größe |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10 mm | 1.374 | 107.400 | 135.816 | 135.816 | 135.896 | 4,32 MB |
| 5 mm | 4.885 | 773.884 | 1.085.764 | 1.085.764 | 1.085.764 | 34,47 MB |

Beim 10-mm-Raster kommen 80 eindeutige Zellen nur aus der Rotationsschätzung
hinzu. Das 5-mm-Raster wurde aus demselben Raw-Cache ohne weitere
MuJoCo-Simulation abgeleitet; der Cache-Aufruf lieferte anschließend wieder
denselben Workspace-ID. Die 5-mm-Karte ist 385 KB groß. Projektionszellen
werden in der UI getrennt dargestellt; ihre Zahlen rechts zählen die
deduplizierte 3D-Vereinigung der ausgewählten Layer.

## Artefakte und Reproduktion

Die aktuellen Workspace-Artefakte, Rohspuren und Karten liegen lokal unter
`logs/conti/workspaces/`; die Karten sind auch in den unten verlinkten
Integrationsergebnissen enthalten. Raw-Ordner und Workspace-JSON sind
gitignored.

**Interaktive Karten** · [10-mm-Workspace](../../logs/conti/experiments/sweep-v3.5-workspace-pipeline-20261229/workspace-10mm.html) · [5-mm-Workspace](../../logs/conti/experiments/sweep-v3.5-workspace-pipeline-20261229/workspace-5mm.html) · [Integrationsdaten](../../logs/conti/experiments/sweep-v3.5-workspace-pipeline-20261229/integration.json) (lokal, gitignored).

```bash
sweep --force --workers 1
sweep --edge-mm 10 --workers 1
sweep --edge-mm 5 --workers 1
sweep --map
sweep --view
train --arm --prepare-only
```

Die rohe Messung erzeugt nur Messdaten. Hülle und Rotation bleiben getrennte
Schätzungen; `workspace_cells` darf später von Validation konsumiert werden,
aber Workspace selbst vergibt keine Training-/Holdout-/Test-Splits. Die
Messungen belegen Reichweite, nicht Halten oder Hardware-Sicherheit.

Gezielte Prüfungen: 29 Workspace-/Hull-/Pipeline-/Viewer-/Arm-Workspace-Tests
bestanden (ein optionaler Referenztest war ohne Umgebungsvariable übersprungen;
mit `CONTINUM_REFERENCE_ROOT=/home/ant/Coding/LAMA_ITW` liefen alle drei
Pipeline-Tests einschließlich bitgenauem Tracevergleich). JavaScript der
10-mm- und 5-mm-Karten wurde in Node ausgeführt: Startauswahl, leere Auswahl
und überlappende Layer lieferten die deduplizierten Summen. `git diff --check`
ist sauber.
