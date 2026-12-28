# Welche Sweeps werden zu Trainings- und Holdout-Voxeln?

27.12.2026 · [#23](https://github.com/anton-seifert/LAMA_ITW/issues/23) · [Entscheidung](../decisions/conti-voxels.md)

## 0,2-N·m-Karte

Die 72 Sweep-Spuren belegen bei 10-mm-Raster und Seed 613 insgesamt 26.315
Zellen oberhalb der Base. 14.914.646 Samples liegen in diesem oberen Bereich.
Der geometrische Halbraum enthält 273.464 mögliche Zellen.

| Pool | Zellen |
| --- | ---: |
| Training | 19.739 |
| Feste Validation | 1.644 |
| Wechselnde Validation | 1.644 |
| Erweiterte Validation | 1.644 |
| Test | 1.644 |

Der Holdout-Anteil beträgt zusammen rund 25 %. Die vier Pools werden über
vier XY-Quadranten verteilt. Pro Pool und Quadrant entstehen 27 zusammenhängende
Felder mit je 15 oder 16 Zellen. Bei asymmetrischer Abdeckung wird die Feldgröße
nach oben durch den kleinsten Quadranten begrenzt. Mindestens fünf Zellen je
Pool und Quadrant bleiben erforderlich.

Weitere 9.577.826 Samples liegen unterhalb der Base und belegen 8.490 Zellen.
Diese Zellen werden separat in der Karte angezeigt und aus allen Ziel-Pools
ausgeschlossen. Der kumulative Verlauf je Spur steht in `workspace.json` unter
`growth`.

## Referenzen

Die 10-mN·m-Karte mit 72 Spuren enthält 1.056 Zellen: 800 für Training und je
64 für die vier Pools. Alle Samples dieser Aufnahme liegen oberhalb der Base.
Die ältere v1-Karte hatte 912 Zellen mit 672 Trainingszellen und vier Pools
zu je 60 Zellen. Diese Aufteilungen sind historische Messstände und nicht die
aktuelle 0,2-N·m-Karte.

Die Testsuite der viermoduligen [Beispielkonfiguration](../../robots/conti/arm_example.json)
nutzt einen Zielradius von 40 mm. Zwanzig gemessene Startposen garantieren
bei diesem Modell mit 50 mm Zielradius plus 5 mm Abstand keine zulässige
Startpose für alle zentralen Voxel.

`--edge-mm` baut bei passender Rohaufnahme ein neues Raster ohne neuen Sweep.
`--holdout` ändert den kombinierten Anteil der vier reservierten Pools.
Mit geändertem Zielradius wird die Startabdeckung erneut geprüft.
Sweep-Abdeckung schätzt Reichweite. Sie weist keine Haltefähigkeit nach.

[Ablauf und Viewer](../../robots/conti/README.md#arbeitsraum-und-sweeps) ·
[Workspace JSON und Karte](../../robots/conti/README.md#arbeitsraum-und-sweeps).
