# Welche TCP-Bereiche decken die gemessenen Sweeps ab?

Aktueller Stand der versionierten Workspace-Erzeugung und des 0,2-N·m-V3.5-
Caches: [Sweep V3.5](conti-workspace-v35.md). Der folgende Bericht hält die
älteren V2/V3/V3.1-Ergebnisse unverändert als historische Vergleichsbasis.

27.12.2026 · [#22](https://github.com/anton-seifert/LAMA_ITW/issues/22) · [Entscheidung](../decisions/conti-workspace.md)

## Aktuelle Aufnahme mit 0,2 N·m je Motor

Fünf Module à 100 mm mit je drei Elementen, 100 µs Physik und 10 ms Control.
Die Aufnahme unter `logs/conti/workspaces/4947a9680f606c169c20/` enthält
72 Sweep-Spuren und 24.492.472 TCP-Samples. Davon liegen 14.914.646 Samples
oberhalb der Base und belegen bei 10-mm-Raster 26.315 Zellen.

| Messwert | Ergebnis |
| --- | ---: |
| Zellen oberhalb der Base | 26.315 von 273.464 |
| Horizontale Reichweite | etwa 389 mm Achsabstand |
| Tiefster TCP-Wert | z = −153,6 mm |
| Zellen unterhalb der Base | 8.490, separat ausgeschlossen |
| Samples unterhalb der Base | 9.577.826 |

Die Spitze erreicht auch eine waagerechte Lage. `workspace.json` speichert
den kumulativen Zellzuwachs je Sweep unter `growth`. Die Karte zeigt obere
Zellen und darunterliegende Messzellen getrennt. Die unteren Zellen gelangen
in keinen Target-Pool.

Bei Rotationsvergleichen bezeichnet 90° den Azimut. Die Gegenpaare sind
M1−M3 und M2−M4. Zwei volle benachbarte Motoren bei 45° haben die normierte
Resultierende √2, nicht 1. Gegen die rotierte Referenzbahn liegt die größte
TCP-Abweichung bei 130,65 mm für 30° und 210°. Bei 90° ist sie praktisch 0.
Diese Sweep-Fälle schätzen räumliche Reichweite, sie belegen kein sicheres
Halten eines Ziels.

## 10-mN·m-Referenz und historische v1-Messung

Die spätere 10-mN·m-Aufnahme `logs/conti/arm-v2/` enthält ebenfalls 72 Spuren
und 24.492.472 Samples, alle oberhalb der Base. Von 1.056 Zellen entfallen
800 auf Training und je 64 auf die vier reservierten Pools. Die maximale Polarabweichung
von der Vertikalen beträgt 14,2°. Der größte horizontale Achsabstand liegt
bei etwa 115,46 mm.

Die v1-Auswertung umfasste 48 unabhängige
Simulationen, 19.392.448 Samples und 912 besuchte Zellen. Ihre Aufteilung war
672 Trainingszellen und vier Gruppen zu je 60 Zellen. Diese Zahlen beschreiben
den damaligen Sweep-Stand und nicht die aktuellen 72-Spur-Karten.

**Reproduktion und Viewer** · [Arbeitsraum und Sweeps](../../robots/conti/README.md#arbeitsraum-und-sweeps).
Bei neuen Messungen verweist `recording.txt` auf den Ordner mit `sweep.json`
und den NPZ-Spuren. Bei den älteren Messungen liegen sie neben `workspace.json`.

## Sweep V3 · dichter Sektor und schnelle Näherungen

Sweep V3 prüft die Lücken zwischen gedrehten Bahnen mit einer direkt
gemessenen Referenz. Die Aufnahme bleibt vom Trainings-Cache getrennt und
verändert keine V2-Dateien. Verwendet wird die lokale effektive XML aus
`logs/conti/workspaces/4947a9680f606c169c20/robot.xml`: fünf Module mit je
100 mm, 0,2 N·m Sollmoment pro Motor, 100 µs Physik und 10 ms Control.

Die Referenz misst 19 feste Ebenen von 0° bis 45° im Abstand von 2,5°.
Jede Ebene fährt neun Vorspannungen von 10 bis 90 %, fünf relative
Zugdifferenzen von −1 bis +1, Rampen mit 0,35, 0,90 und 1,80 s sowie
Halteplateaus an den Differenzextremen. Sechs unabhängige Kontrollbahnen bei
90°, 135°, 180°, 225°, 270° und 315° prüfen die Rotationsannahme außerhalb
des Referenzsektors. Der dynamische Teil übernimmt Mix4 aus der V2-Aufnahme,
erzeugt die deterministische Mix4-Folge mit Seed 417 (gegen die gespeicherte
V2-Steuerfolge geprüft), skaliert M4 ab Control-Step 1970 auf 95, 90, 80 und 60 % und rotiert den
unskalierten Verlauf um 90°, 180° und 270°. Das sind wechselnde Motorbefehle,
keine zusätzlich aufgeprägten externen Kräfte.

Vier abgeleitete Profile werden ausschließlich als Näherungen verglichen:

| Profil | Gemessene Ebenen | Abgeleiteter Teil |
| --- | ---: | --- |
| Eine Ebene, 0° | 1 | Rotation in 2,5°-Schritten über 360° |
| Vier Ebenen | 4 bei 0°, 15°, 30°, 45° | Interpolation dazwischen, Spiegelung und Rotation |
| Eine Hülle | 1 | Radialbereich zwischen innerer und äußerer TCP-Hülle pro realem TCP-Azimut und Höhenband füllen |
| Vier Hüllen | 4 bei 0°, 15°, 30°, 45° | Dasselbe Füllen nach Interpolation, Spiegelung und Rotation |

Die Karte verwendet 10-mm-Voxel. Direkte Zellen, Zuwachs gegenüber der
V2-Karte, echte TCP-Azimut-Bins, äußerer Rand und Base-Grenze werden getrennt
ausgewiesen. Ein Halteindiz bedeutet, dass auf mindestens einer gemessenen
Bahn mindestens 100 ms aufeinanderfolgende TCP-Samples im selben Voxel lagen.
Es ist keine Hardware-Haltegarantie. Für die Näherungen werden Zellen aus V2
und V3 getrennt als gemessen markiert; nur Zellen außerhalb beider Aufnahmen
sind ungeprüft. Zusätzlich bleibt sichtbar, wie viel der direkten V3-Referenz
ein Profil abdeckt. Laufzeitwerte zählen die tatsächliche Messzeit der
benötigten Ebenen, nicht eine behauptete Trainingszeit.

**Lauf und Auswertung** · `python -m robots.conti.sweep_v3 --source
logs/conti/workspaces/4947a9680f606c169c20 --out
logs/conti/experiments/sweep-v3-20261227-1620`. Der Sweep speichert jede
Spur atomar und kann mit demselben Befehl plus `--resume` fortgesetzt werden.
`analysis.json` enthält Zahlen und Zelllisten, `comparison.html` die
interaktive Karte. Der V3-Ordner liegt lokal unter `logs/conti/` und ist
nicht Teil des Git-Repositories.

## Ergebnisse V3

Der Lauf enthält 33 Spuren und 15.266.033 TCP-Samples. Die 19 dichten
Referenzebenen dauerten zusammen 717,1 s. Alle Spuren zusammen dauerten
1.195,9 s (19,9 min); die Auswertung benötigte zusätzlich 203,2 s.

| Direkte Messung | Ergebnis |
| --- | ---: |
| Besuchte V3-Zellen | 18.252 |
| Zuwachs gegenüber V2 | 3.309 Zellen · 166,0 Zellen/Messminute |
| V2-Zellen, in V3 nicht erneut beobachtet | 11.372 |
| Vereinigung der direkt gemessenen V2- und V3-Zellen | 29.624 |
| belegte TCP-Azimut-Bins à 2,5° | 144 von 144 |
| Zellen mit mindestens 100 ms zusammenhängender Verweildauer | 252 · 1,38 % der V3-Zellen |
| längste Verweildauer in einem Voxel | 481 ms |
| V3-Zellen an äußerer Hülle / Base / oberer Kante | 40 / 377 / 4 |

Der V3-Lauf allein deckt weniger Zellen ab als V2. Er ist deshalb kein
Ersatz für die alte Karte. Die 3.309 zusätzlichen, direkt gemessenen Zellen
erhöhen die gemeinsame Messbasis auf 29.624 Zellen; die V2-Rohdaten bleiben
unverändert.

### Vergleich der Näherungen

Die V3-Abdeckung vergleicht jedes Profil mit den 18.252 direkt beobachteten
V3-Zellen. Die gemeinsame Abdeckung berücksichtigt auch direkt gemessene
V2-Zellen. „Ungeprüft“ zählt Profilzellen, die in keiner der beiden
Aufnahmen direkt vorkommen.

| Profil | Simulationszeit | Profilzellen | V3 abgedeckt | V2+V3 abgedeckt | ungeprüft |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0°-Ebene rotiert | 38,3 s | 30.106 | 89,4 % | 81,5 % | 5.960 |
| 0°/15°/30°/45° interpoliert | 151,3 s | 31.084 | 91,6 % | 84,1 % | 6.170 |
| Hülle aus einer Ebene | 38,3 s | 27.036 | 76,4 % | 70,4 % | 6.178 |
| Hülle aus vier Ebenen | 151,3 s | 25.976 | 74,2 % | 68,6 % | 5.646 |

Vier Messschnitte brauchen knapp viermal so lange wie ein Schnitt und
verbessern die V3-Abdeckung um 2,2 Prozentpunkte. Beide Rotationsprofile
lassen rund 6.000 Zellen ungeprüft. Die Hüllenprofile verfehlen mehr direkt
gemessene Zellen und füllen ebenfalls ungeprüfte Bereiche. Keines der vier
Profile ist eine geeignete Grundlage für neue Trainingsziele.

### Unabhängige Richtungs- und Lastwechsel

Die Kontrollbahnen bei 90°, 180°, 225° und 270° stimmen bis auf numerische
Rundung mit der exakt rotierten Referenz überein; ihre 10-mm-Zellmengen sind
gleich. Bei 135° und 315° weicht die TCP-Bahn dagegen im Mittel um 21,75 mm,
im 95. Perzentil um 68,14 mm und maximal um 73,39 mm ab. Jeweils 795 Zellen
unterscheiden sich von der gedrehten 45°-Referenz. Die Zwischenrichtung 45°
ist damit nicht durch einfache Spiegelung erklärt.

Auch der dynamische Mix4-Verlauf ist nur bei 180° rotationsgleich.
Bei 90° und 270° beträgt der mittlere Bahnenfehler 23,06 mm, P95 68,99 mm
und das Maximum 82,04 mm. Die vier M4-Skalierungen fügen gegenüber der
Mix4-Basis je 1.133 bis 1.425 Zellen hinzu; 208 bis 246 davon kommen in der
V2-Aufnahme nicht vor. Je Skalierung liegen nur ein bis zwei Zellen mindestens
100 ms zusammenhängend im selben Voxel.

| M4 nach Control-Step 1970 | Zellen zusätzlich zu Mix4 | davon neu gegenüber V2 | Halteindizien ≥100 ms |
| ---: | ---: | ---: | ---: |
| 95 % | 1.133 | 208 | 2 |
| 90 % | 1.305 | 243 | 1 |
| 80 % | 1.425 | 246 | 1 |
| 60 % | 1.332 | 233 | 1 |

### Entscheidung für die Nutzung

Die unabhängigen Bahnen bestätigen vierfache Rotation für diese Physik,
aber keine Spiegelung über die 45°-Diagonale und keine Rotation des
dynamischen Mix4-Verlaufs um 90°. Für neue Arbeitsraumkarten zählen weiterhin
nur direkt gemessene TCP-Punkte. V2 und V3 bleiben getrennt; die vier
Näherungen und alle ungeprüften Zellen gelangen nicht in Trainings- oder
Validierungsziele. Die Halteindizien sind Simulationsmessungen und keine
Aussage zur Hardware.

Manifest und Rohspuren sind lokal in `logs/conti/experiments/sweep-v3-20261227-1620/`.
Der gespeicherte Stand nennt Branch-Commit `999b042`, einen veränderten
Arbeitsbaum sowie SHA-256 für effektive XML, Sweep-Code und Karten-Vorlage.
Die interaktive Vergleichskarte liegt dort als `comparison.html`.

### Kontrollbahnen und Hülle entlang der Strahlen ab der Base

`python -m robots.conti.sweep_v3_polar logs/conti/experiments/sweep-v3-20261227-1620`
prüft zusätzlich die ursprüngliche Skizze. Pro 1° Polarwinkel von der
Z-Achse werden kleinster und größter Abstand zur Base bestimmt, über alle
verwendeten Schnitte zusammen. Voxelzentren dazwischen zählen für alle
Azimute. Leere Winkel bleiben leer. Die Randzellen können beim Test des
Zentrums verloren gehen. Die sechs separaten Kontrollbahnen nutzen dieselben
Lastprofile wie die Ebenen und testen vor allem Achsen und Diagonalen.

| Verfahren | Treffer Kontrolle / 2.581 | Treffer V2+V3 / 29.624 | ungeprüft |
| --- | ---: | ---: | ---: |
| Rotation | 2.509 | 24.146 | 5.960 |
| Interpolation | 2.441 | 24.914 | 6.170 |
| Polarhülle 0° | 2.022 | 21.425 | 2.831 |
| Polarhülle vier Schnitte | 2.060 | 21.633 | 3.107 |

Die Polarhüllen sind eine separate Auswertung. Die Hüllen in der HTML-Karte
verwenden Höhenbänder. Fehlende Treffer beweisen keine Unerreichbarkeit.

## Sweep V3.1 · Motorwertabdeckung in XZ

V3.1 ist ein separates 2D-XZ-Experiment mit der gleichen lokalen XML wie V3
(`logs/conti/workspaces/4947a9680f606c169c20/robot.xml`, fünf Module mit je
100 mm, 0,2 N·m je Motor, 100 µs Physik und 10 ms Control). Es verändert keine
RL-Ziele und überschreibt weder V2 noch V3. M1 und M3 bilden das aktive
Gegenüber; M2=M4 werden als gemeinsame passive Vorspannung gefahren.

Die passiven Stufen sind 0, 0,25, 0,5, 0,75, 1, 1,5, 2, 3, 4, 5, 7,5,
10, 12,5, 15, 20, 30, 40, 50, 65, 80 und 100 %. Pro Stufe durchlaufen
langsame (1,5 s pro Richtung) und schnelle (0,25 s pro Richtung) Dreiecke
die signierte Differenz von −100 bis +100 Prozentpunkten und zurück.
Unabhängige Varianten stellen den gemeinsamen Zug von M1/M3 auf die jeweils
nächste Vorspannungsstufe; so bleibt er nicht an M2=M4 gebunden. Die
reproduzierbare Zufallsfolge fährt 96 zufällige Kombinationen mit Seed
20261227 und Rampen von 0,08 bis 1,8 s an. Alle Ziele bleiben kontinuierlich
über Rampen verbunden. Die Berechnung verwendet
`min(M1,M3)=q·(1−|d|)` mit gemeinsamem aktivem Zug `q`; `q=p` gilt in den
gekoppelten Spuren und wird in unabhängigen Spuren getrennt von passivem `p`
variiert. Da die Spuren ohne Halteplateaus kontinuierlich weiterfahren,
werden daraus keine Halte- oder Stabilitätsindizien abgeleitet.

Jede Spur speichert alle TCP-Messpunkte beider Seiten, alle Motorbefehle und
ihre Laufzeit. Die XZ-Karte zeigt signierte Zellen, negative-x-Faltung,
gedrehte gemessene Radius-Höhen-Profile und V3-Direktdaten getrennt. Das
gedrehte Profil ordnet jeden gemessenen (r,z)-Ring mit der Zellmittenregel
vollständig um die Z-Achse an; es ist eine abgeleitete Schätzung. Die
Polarkontur bestimmt pro 1°-Bin um die Z-Achse den gemessenen kleinsten und
größten Abstand zur Base. Nur belegte Bins erzeugen Zellen. Die Karte stellt
Innen- und Außenkontur sowie zusätzliche Zellen gegenüber Messung separat dar.
Eine Erweiterung bis 30 mm ist einstellbar und bleibt als Schätzung markiert.

Reproduktion des vollständigen lokalen Laufs:

```bash
python -m robots.conti.sweep_v3_1 --source logs/conti/workspaces/4947a9680f606c169c20 \
  --v3-source logs/conti/experiments/sweep-v3-20261227-1620 \
  --out logs/conti/experiments/sweep-v3.1-20261227-174400
python -m robots.conti.sweep_v3_1 --out logs/conti/experiments/sweep-v3.1-20261227-174400 --resume
python -m robots.conti.sweep_v3_1 --out logs/conti/experiments/sweep-v3.1-20261227-174400 --analyze-only
```

Der Prozess läuft mit `nice +15`, einem CPU-Worker und einem BLAS-Thread. Er
wartet bei weniger als 1 GB freiem RAM und schreibt Trace-Dateien atomar.
Ein kurzer Smoke-Lauf und die acht gezielten Unit-Checks liefen vor dem
Hauptlauf erfolgreich. Vollständige Messwerte und Vergleich folgen unten.

### Ergebnisse V3.1

Der Hauptlauf `logs/conti/experiments/sweep-v3.1-20261227-174400/` enthält
fünf abgeschlossene Spuren und 2.115.205 TCP-Samples. Das XML ist bytegleich
zur V3-Referenz (SHA-256
`456995778793b2ac254986664c655a14a5bb05b7474c2634c2882a9ecf295fbe`). Die
Messungen dauerten zusammen 169,9 s (2,8 min), die Auswertung 50,2 s. Es gab
keine RAM-Pause.

| Kategorie | Kontrollschritte | Messzeit | Signierte XZ-Zellen | Gefaltet | Zusatz durch negative-x-Seite | Zusatz / positive Seite | Fehlende Lückenzellen | Zellen ab r=350 mm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Langsame Dreiecke | 13.652 | 109,4 s | 1.509 | 776 | 19 | 2,5 % | 31 / 48 | 12 |
| Schnelle Dreiecke | 2.522 | 20,0 s | 514 | 476 | 352 | 283,9 % | 48 / 48 | 41 |
| Zufällige Rampen, Seed 20261227 | 4.978 | 40,6 s | 778 | 486 | 152 | 45,5 % | 23 / 48 | 6 |
| Alle Spuren vereinigt | 21.152 | 169,9 s | 1.638 | 895 | 111 | 14,2 % | 18 / 48 | 51 |

| Einzelspur | Messzeit |
| --- | ---: |
| Langsam, gemeinsamer Zug | 54,2 s |
| Langsam, unabhängiger Zug | 55,2 s |
| Schnell, gemeinsamer Zug | 9,7 s |
| Schnell, unabhängiger Zug | 10,3 s |
| Zufällige Rampen | 40,6 s |

Die XZ-Lücke zählt Zellenzentren in r=20–75 mm,
z=420–500 mm. Die Seitenabweichung ist der Betrag von y über alle
TCP-Samples. Sie bleibt im Modell exakt 0 mm.

Die Rotationsschätzung bildet die 720 beobachteten radialen Höhenpaare als
10-mm-Ringe um die Z-Achse ab und erzeugt 105.320 geschätzte 3D-Zellen. Davon
kommen 10.984 Ringzellen erst durch die negative-x-Seite hinzu. 18.034 von
18.252 V3-Direktzellen liegen auch in dieser Schätzung (98,8 %); 87.286
Ringzellen wurden in den V3-Spuren nicht direkt beobachtet. Das sind
Rotationsschätzungen und keine neuen TCP-Messungen.

| Polare Hülle | Belegte 1°-Bins | Leere Bins | 0-mm-Zellen | Zusätzliche Zellen über Direkt-/Ringdaten | Kandidaten bis 30 mm Abstand |
| --- | ---: | ---: | ---: | ---: | ---: |
| V3 direkt | 90 / 90 | 0 | 67.264 | 50.024 | 120.148 |
| V3.1 gefaltet | 90 / 90 | 0 | 95.092 | 408 | 146.244 |

In der XZ-Projektion enthält die V3-Hülle 832 Zellen, darunter 324 ohne
V3-Direktbeleg. Die gefaltete V3.1-Hülle enthält 649 Zellen, darunter 2 ohne
V3.1-Messbeleg. Hüllenvoxel werden nur aus belegten Polarwinkeln abgeleitet;
der Regler zeigt Zellen bis zum gewählten Abstand von der gemessenen
Innen-/Außenkontur. Sie bleiben in der Karte sichtbar getrennt von direkter
Messung und Ringrotation.

Der Smoke-Lauf ist unter `/tmp/conti-sweep-v3.1-smoke-20261227/` verblieben.
Der vollständige Hauptlauf und die 10-mm-Karte liegen lokal unter
`logs/conti/experiments/sweep-v3.1-20261227-174400/`; sie sind nicht Teil des
Git-Repositories. Die acht gezielten Checks laufen mit
`python -m unittest tests.test_conti_sweep_v3_1 -v`.

## Gepaarter Random-2D-Vergleich V3.1

Die Folgeexperimente verwenden dasselbe Modell, dieselben 10-mm-XZ-Zellen
und die V3.1-Paarformel. Jedes Verfahren erhält exakt 2.000 Control-Schritte
(20 s) für dieselben drei Seeds 20261228, 20261229 und 20261230. Alle 15
Spuren sind direkt gemessen. Der Vergleich ändert keine Trainingsziele und
keine V2/V3/V3.1-Bestandsdaten. Der BLAS-Thread war auf 1 gesetzt; der
einzige CPU-Worker lief mit `nice +15`. Der RAM-Wächter pausiert unter
1,5 GB verfügbarer RAM. Es gab keine Pause. Die 15 Läufe zusammen dauerten
201,4 s und enthalten 3.000.015 TCP-Samples.

| Verfahren | Steuerfolge |
| --- | --- |
| Baseline | Exakter erster 2.000-Schritte-Präfix von `sweep_v3_1.random_commands(seed)` |
| M1 variabel | M2=M4 konstant 5 mN·m, M3 konstant 20 mN·m, M1 aus 25 Werten von 0 bis 60 mN·m in 2,5-mN·m-Schritten |
| M3 variabel | Spiegelbildliche Variante mit M1 konstant 20 mN·m und M3 variabel |
| Feines Low-Preload-Raster | passive M2=M4 bei 0, 2,5, 5 oder 10 mN·m; aktives gemeinsames Zugniveau q von 0 bis 40 mN·m im 2-mN·m-Raster und signierte Differenz von −10 bis +10 Prozentpunkten im 1-Punkt-Raster |
| Schnelle unabhängige Rampen | passive Vorspannung p und aktiver gemeinsamer Zug q unabhängig aus den V3.1-Stufen; zufällige Differenz mit abwechselndem Vorzeichen |

Einmotor-Spuren lösen q und d aus dem konstanten Gegenmotor und fahren die
anderen drei Motorwerte nicht zufällig. Alle Ziele sind über 8–30 Controls
lange Rampen verbunden (schnelle unabhängige Variante: 5–20 Controls).
Sowohl die feine Low-Preload-Variante als auch die schnelle Variante nutzen
die V3.1-Formel `min(M1,M3)=q·(1−|d|)`.

Die obere Lücke umfasst Zellenzentren bei |x|=20–75 mm und z=420–500 mm,
also 48 gefaltete XZ-Zellen. „Neue Zellen“ zählt obere signierte XZ-Zellen,
die in keiner langsamen oder schnellen V3.1-Spur liegen. Die geschätzten
3D-Voxel entstehen durch Rotation gemessener (r,z)-Paare um die Z-Achse und
sind keine zusätzlichen 3D-Messungen. Zahlen sind Mittelwert ±
Stichproben-Standardabweichung über drei gepaarte Seeds.

| Verfahren | Direkte XZ-Zellen oben, signiert / gefaltet | Neu zu langsam+schnell | Rotierte geschätzte 3D-Voxel | Obere Lücke / 48 | r ≥350 mm | Messzeit je Spur |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline | 460,3 ± 13,0 / 273,7 ± 17,2 | 8,3 ± 2,9 | 39.841 ± 1.970 | 5,0 ± 4,6 | 2,3 ± 2,1 | 17,6 ± 1,1 s |
| M1 variabel | 190,0 ± 19,7 / 148,0 ± 5,3 | 28,3 ± 6,0 | 9.305 ± 521 | 26,7 ± 0,6 | 0 | 10,8 ± 0,4 s |
| M3 variabel | 189,0 ± 19,7 / 148,0 ± 5,3 | 31,7 ± 6,1 | 9.305 ± 521 | 26,7 ± 0,6 | 0 | 10,7 ± 0,7 s |
| Feines Low-Preload-Raster | 160,3 ± 15,3 / 97,7 ± 7,6 | 49,7 ± 7,2 | 3.428 ± 569 | 36,0 ± 2,6 | 0 | 11,1 ± 0,5 s |
| Schnelle unabhängige Rampen | 404,7 ± 2,5 / 261,3 ± 3,8 | 13,3 ± 5,9 | 32.053 ± 655 | 10,7 ± 1,5 | 0 | 17,0 ± 0,4 s |

Nach der vorab festgelegten Reihenfolge Lückenabdeckung, neue Zellen,
Gesamtzellen liegt das feine Low-Preload-Raster vorn. Seed 20261228 traf
39/48 Lückenzellen, maß 58 neue obere XZ-Zellen und erzeugte 4.056 rotierte
Schätzvoxel. Der höchste Treffer lag bei x=−70,295 mm, z=482,731 mm; das
gleichzeitig angelegte Kommando war M1/M2/M3/M4 = 4,956 / 0,750 / 3,356 /
0,750 mN·m. Keiner der drei Seeds erreichte r≥350 mm in diesem Verfahren.
Der beste Einmotorwert lag bei 27/48 Lückenzellen; die schnellen unabhängigen
Rampen erreichten im Mittel 10,7/48. Kein Verfahren schloss alle 48 Zellen.

### Alte `random_2d.npz` und Lückentreffer

In der alten 4.978-Control-Spur fallen TCP-Samples in 25 der 48 Zellen über
106 Control-Schritte, verteilt auf sechs Zeitbereiche: 23–43, 257–265,
1093–1152, 1172–1175, 2380–2387 und 2392–2395. Die Motorwerte dort lagen
zwischen M1 0–50, M2/M4 1–10 und M3 0–35 mN·m. Häufige auf 1 mN·m gerundete
Kommandos waren `[1,6,12,6]` (8 Controls), `[2,9,10,9]` (7) und `[1,7,11,7]`
(7). Beim höchsten Treffer bei Control 23 lagen x=−20,010 mm und z=465,475 mm
bei `[4,139,2,117,18,563,2,117]` mN·m an.

Der Hauptlauf und die interaktive Vergleichskarte liegen lokal in
`logs/conti/experiments/sweep-v3.1-random-20261227-191910/`. Reproduktion:

```bash
python -m robots.conti.sweep_v3_1_random \
  --source logs/conti/experiments/sweep-v3.1-20261227-174400 \
  --out logs/conti/experiments/sweep-v3.1-random-MESSUNG \
  --budget 2000 --seeds 20261228 20261229 20261230 --min-free-gib 1.5
python -m unittest tests.test_conti_sweep_v3_1_random -v
```

## V3.3 · überlappende Niedrigzug-Fenster

V3.3 nutzt dasselbe V3.1-Modell (0,2 N·m je Motor; XML-SHA256
`456995778793b2ac254986664c655a14a5bb05b7474c2634c2882a9ecf295fbe`).
M3 beziehungsweise gespiegelt M1 wandert durch überlappende 50-mN·m-Fenster
von 0 bis 200 mN·m und zurück; M2=M4 bleiben bei 5 mN·m, der Gegenmotor
bei 20 mN·m. Drei Seeds je Richtung, 2.000 Control-Schritte je Spur.

| Variante | r-z-Zellen je Seed | Rotierte 3D-Voxel je Seed | Lücke / 48 je Seed | Direkte 3D-Zellen je Seed | r ≥350 mm | Workerzeit je Seed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| M3 variabel | 145,7 ± 2,1 | 14.812 ± 177 | 23,3 ± 0,6 | 165,3 ± 4,2 | 0 | 13,9 ± 0,5 s |
| M1 gespiegelt | 145,7 ± 2,1 | 14.812 ± 177 | 23,3 ± 0,6 | 166,3 ± 4,2 | 0 | 14,1 ± 0,8 s |

Die Vereinigung einer Variante mit V3.1 langsam+schnell erhöht die Abdeckung
um 14 r-z-Zellen und 536 rotierte 3D-Voxel; die Lücke wächst von 17 auf
26/48. M1 und M3 sind nach radialer Faltung identisch. Zusammen liefern sie
keinen weiteren r-z- oder Rotationszuwachs. Die Gesamtkarte aus 41 alten
Reihen hat nach derselben radialen Auswertung 807 r-z-Zellen, 119.876
rotierte Voxel, 41/48 Lückenzellen und 94 Zellen ab r=350 mm.

Alle gefalteten Werte verwenden für jeden TCP `r=hypot(x,y)`; signierte XZ-
Messungen bleiben separat. Die Hülle nimmt je belegtem 1°-Polarwinkel Min/Max
des gemessenen Abstands von der Base. Der Regler füllt nur bis 30 mm um diese
Spanne; leere Winkel bleiben leer. Hülle und Zusatzvoxel sind Schätzungen,
keine gemessenen Zellen. Die ältere |x|-Auswertung wurde durch die radiale
Projektion ersetzt.

**Lauf, Karte und Prüfung** · `logs/conti/experiments/sweep-v3.3-intervals-20261228/`.
Die Messung und Karte lassen sich reproduzieren mit:

```bash
python -m robots.conti.sweep_v3_3_intervals \
  --out logs/conti/experiments/sweep-v3.3-intervals-20261228 \
  --seeds 20261228 20261229 20261230 --budget 2000 --min-free-gib 1.5
python -m robots.conti.sweep_v3_3_compare \
  --run logs/conti/experiments/sweep-v3.3-intervals-20261228
python tests/test_conti_sweep_v3_3_intervals.py
python tests/test_conti_sweep_v3_3_compare.py
node tests/test_conti_sweep_v3_3_compare.js \
  logs/conti/experiments/sweep-v3.3-intervals-20261228/gesamtvergleich.html
```

## V3.4 · 18 neue 2D-Muster

V3.4 hält Modell, Messgrenzen und 2.000-Control-Budget konstant und variiert
die kontinuierlichen Motorwertfolgen. Die Muster umfassen Slow-/Speed-Fades,
Differenz- und Vorspannungs-Chirps, schnelle Gegenbewegung, kleine und große
Random Walks, log-verteilte und geclusterte Zufallsziele, stratifizierte
Ziele, Bursts mit Halten, Low-Preload-Raster, hohen gemeinsamen Zug,
Vorzeichenwechsel, Phasen-Jitter, q-d-Spirale, Sägezahn und Paar-Fade.
Alle 18 Muster liefen mit Seeds 20261231–20261233; alle 54 Kommandospuren
haben unterschiedliche Hashes. Das anfänglich seed-gleiche Speed-Fade wurde
nach einem phasenabhängigen Seed-Fix gezielt für alle drei Seeds neu gemessen.

Der Hauptlauf umfasst 108.000 Control-Schritte und 10.800.054 TCP-Samples.
Sechs MuJoCo-Worker liefen mit `nice +15`, BLAS=1 und RAM-Mindestreserve
1,5 GB; ohne Pause und ohne GPU. Die aufsummierte Messzeit der Worker beträgt
939,0 s; die parallele Wandzeit einschließlich der gezielten Speed-Fade-
Neumessung 181,9 s. Modellhash und Motorgrenze stimmen mit V3.1 überein.

| Auswahl · deduplizierte Messvereinigung | r-z-Zellen | Rotierte 3D-Voxel · Schätzung | Direkte 3D-TCP-Zellen | Lücke /48 | r ≥350 mm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| V3.1 langsam+schnell | 699 | 104.544 | 1.318 | 17 | 51 |
| langsam+schnell + alle V3.4-Muster | 750 | 113.472 | 1.426 | 25 | 80 |
| alle 41 bisherigen Reihen | 807 | 119.876 | 25.432 | 41 | 94 |
| alle bisherigen + V3.4 | 817 | 121.812 | 25.502 | 41 | 101 |

Der effiziente Zusatz ist **Random Bursts · kurze Rampen und Halte** zusammen
mit V3.1 langsam+schnell. Er braucht 51,1 Worker-Sekunden für drei Seeds;
die Vereinigung erreicht 722 r-z-Zellen, 107.400 rotierte Voxel, 25/48
Lückenzellen und 60 Zellen ab r=350 mm. Gegen langsam+schnell sind das
+23 r-z-Zellen, +2.856 Voxel und +8 Lückenzellen. Gegenüber allen 41 alten
Reihen bleiben +8 r-z-Zellen und +1.740 Voxel neu; die Gesamt-Lücke bleibt
41/48, der Außenbereich steigt von 94 auf 101.

| Muster (Top nach Zuwachs gegen alte Reihen) | r-z je Seed · Mittel ± SD | Rotierte 3D-Voxel je Seed · Mittel ± SD | Neu vs langsam+schnell · r-z / 3D | Neu vs alle alten Reihen · r-z / 3D | Lücke nach langsam+schnell | Workerzeit |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Random Bursts | 399,0 ± 17,6 | 58.361 ± 3.818 | 23 / 2.856 | 8 / 1.740 | 25/48 | 51,1 s |
| Feines Low-Preload-Raster | 339,0 ± 14,1 | 51.559 ± 1.431 | 12 / 2.752 | 6 / 1.288 | 17/48 | 54,5 s |
| Log-verteilte Zufallsziele | 348,7 ± 32,9 | 50.203 ± 5.285 | 30 / 5.944 | 3 / 404 | 18/48 | 60,1 s |

Die log-verteilten Ziele haben den größten Einzelzuwachs gegenüber langsam+
schnell, aber fast alles ist schon in den alten Reihen enthalten. Zusammen
mit Random Bursts kosten sie 111,2 Worker-Sekunden und bringen gegenüber
allen alten Reihen nur zwei zusätzliche r-z-Zellen und 196 weitere Rotations-
voxel im Vergleich zu Random Bursts allein. Das ist kein effizienter Zusatz.
Keines der 18 Muster füllt die sieben verbliebenen Zellen der alten Gesamt-
vereinigung; alle V3.4-Muster zusammen ändern die Lücke nicht über 41/48.

**Karte und Reproduktion** · `logs/conti/experiments/sweep-v3.4-patterns-20261228/`.
Die interaktive Karte hat 113 Reihen (41 bisherige, 18 Mustergruppen,
54 Seeds), feste gleichmaßstäbliche r-z-, signierte XZ- und Draufsichtachsen,
Einzelauswahl je Seed und deduplizierte Summen. V1 mit 0,01 N·m fehlt wegen
des anderen XML-Hashes. Direkte 3D-Zellen, rotierte Schätzung und dynamische
1°-Hülle bleiben getrennt. Das vollständige Ranking samt Streuung steht in
`vergleich-analyse.json`.

```bash
python -m robots.conti.sweep_v3_4_patterns \
  --out logs/conti/experiments/sweep-v3.4-patterns-20261228 \
  --seeds 20261231 20261232 20261233 --budget 2000 --workers 6 \
  --min-free-gib 1.5 --poll-s 60
python -m robots.conti.sweep_v3_4_compare \
  --run logs/conti/experiments/sweep-v3.4-patterns-20261228
python tests/test_conti_sweep_v3_4_patterns.py
python tests/test_conti_sweep_v3_3_compare.py
python tests/test_conti_sweep_v3_3_intervals.py
python -m robots.conti.sweep_v3_4_hull_compare
python tests/test_conti_sweep_v3_4_hull_compare.py
node tests/test_conti_sweep_v3_3_compare.js \
  logs/conti/experiments/sweep-v3.4-patterns-20261228/gesamtvergleich.html
node tests/test_conti_sweep_v3_4_hull_compare.js
```

Die Node-Prüfung bestätigt die 104.544er langsam+schnell-Referenz, 105.320
nach Aktivieren des alten random_2d, interaktive Vereinigungen und leere
Hülle. Das Ergebnis ist eine lokale Diagnose; bestehende Workspace-,
Trainings- und Testdaten bleiben unverändert.


## V3.4 · interaktiver Vergleich geglätteter Hüllen

`huellenvergleich.html` ist eine separate Karte; `gesamtvergleich.html` bleibt
unverändert. Startauswahl sind V3.1 langsam+schnell plus V3.4 Random Bursts.
Schnellwahl-Schaltflächen trennen V3.4 Slow-Fade und Speed-Fade und bieten
zusätzlich beide gemeinsam mit Bursts. Alle 113 Messreihen und die bisherigen
Summen-/Hüllenansichten bleiben wählbar.

Die Kurven haben unabhängige Innen- und Außenalgorithmen: Rohkontur, konstanter
Kreis um die Base mit Mittelwert-Fit, versetzter Kreis mit Least-Squares-Fit,
formtreuer kubischer PCHIP-Spline, adaptiver PCHIP, einhüllender Kreis sowie
kubische Bézierkurve mit zwei angepassten inneren Handles. Der Stützpunktregler
setzt bei PCHIP zwei innere Punkte plus Endpunkte (weitere Werte wählbar); beim
adaptiven PCHIP ist er die Obergrenze zusätzlicher Stützpunkte. Dieser Fit fügt
jeweils das größte noch nicht abgedeckte Extrem als Knoten hinzu und stoppt bei
erreichter Toleranz (Startwert 5 mm) oder Stützpunktgrenze. Der Glättungsregler
beeinflusst normalen PCHIP und Bézier. Mess-Extrema pro belegtem 1°-Bin,
Fit-RMSE, Kontrollpunkte, Kreuzungskorrektur und zusätzliche r-z-/3D-Zellen
sind sichtbar. Ein x-y-Projektionsbild legt direkte TCP-Zellen und geschätzte
Kurvenvoxel getrennt übereinander. Der Außenkreis umschließt alle äußeren
Mess-Extrema; der innere Einhüller ist der größte Basiskreis unter den
gemessenen Minima.

L ist aus `qpos_spring` des V3.1-XML bei deaktivierter Gravitation zwischen
`boundary_0_center` und TCP ermittelt: 500 mm. `qpos0` ergibt 497 mm und wird
nicht als Länge verwendet. Optional fixierte Außenpunkte sind oben `(r=0,z=L)`
und unten `(r=max gemessen nahe z=0,z=0)`. Bei PCHIP, adaptivem PCHIP und Bézier
gehen diese Punkte als Fit-Endbedingungen ein und formen benachbarte Messwinkel
mit. Rohkurve und Kreise werden nach dem Fit an den Außenrändern fixiert; ihre
Kurve zwischen den Enden ändert sich dabei nicht. Alle Methoden zeichnen die
Fixpunkte exakt an der Achse ein. Kurven, Pad bis 30 mm und geschätzte
2D-/3D-Zellen werden auf `sqrt(r²+z²) ≤ L` begrenzt; Kreuzungen werden an jedem
1°-Bin verhindert. Leere Polarbins bleiben bei den Messkurven leer. Bei leerer
Auswahl entstehen keine Kurven, Endpunkte oder geschätzten Zellen.

Der live initialisierte Fit ist gemischt: innen PCHIP, außen adaptiver PCHIP,
maximal vier adaptive innere Stützpunkte, Glättung 0 %, adaptive Toleranz 0 mm,
Pad 9 mm und beide Außen-Endpunkte fixiert. Er ergibt 893 r-z-Zellen (171
zusätzliche gegenüber Messung), 135.816 rotierte 3D-Schätzvoxel (134.442
zusätzliche gegenüber direkten TCPs), 46/48 obere Lückenzellen und 141 Zellen
im Außenbereich r≥350 mm. Kein gespeichertes Extrem liegt außerhalb; die
adaptive Restlücke beträgt 0,1 mm. Der Fit nutzt insgesamt acht Knoten: vier
adaptive Stützpunkte, zwei gemessene Run-Enden und zwei fixierte Randpunkte.

Die folgende Tabelle ist ein separater Methodenvergleich: jede Zeile erzwingt
denselben Algorithmus innen und außen, unter den übrigen Startparametern.
„Zusatz“ vergleicht mit den ausgewählten direkten Messzellen; „Extrema außen“
zählt die gespeicherten Min/Max-Werte pro 1°-Polarbin, nicht jede
Physik-Zeitscheibe. Daher ist die Adaptive-Zeile (933 r-z-Zellen) nicht der
gemischte Live-Startfit (893 r-z-Zellen).

| Algorithmus | RMSE innen/außen · mm | r-z-Schätzung | Zusatz r-z | 3D-Schätzung | Zusatz 3D | Extrema außen | adaptive Restlücke · mm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Rohkurve | 0,0 / 0,0 | 760 | 41 | 113.132 | 111.761 | 0 | — |
| Kreis um Base | 40,2 / 40,1 | 762 | 216 | 115.492 | 114.436 | 88 | — |
| Versetzter Kreisbogen | 1,0 / 12,5 | 767 | 68 | 113.644 | 112.298 | 15 | — |
| Kubischer PCHIP-Spline | 0,1 / 14,1 | 794 | 87 | 113.644 | 112.285 | 9 | — |
| Adaptiver PCHIP · Extremstützen | 9,3 / 23,9 | 933 | 211 | 140.616 | 139.242 | 0 | 0,1 |
| Einhüllender Kreis | 85,5 / 72,1 | 1.487 | 765 | 227.748 | 226.374 | 0 | — |
| Bézier · zwei innere Handles | 0,1 / 17,3 | 787 | 96 | 113.536 | 112.209 | 26 | — |

Die Tabelle macht den Trade-off sichtbar: der einhüllende Kreis deckt alle
gespeicherten Extrema ab, fügt aber viele unbestätigte Zellen hinzu. PCHIP und
Bézier glätten stärker, lassen einige gemessene Extrema außerhalb. Keine dieser
Kurven ist ein Messwert oder ein freigegebener Workspace. Die Algorithmen sind
für diese konkrete Auswahl vergleichbar; andere Auswahl, Pad oder Stützpunkte
aktualisieren alle Zahlen.

Als weitere Vergleichskonfiguration (Innen versetzter Kreis, außen adaptiver
PCHIP, höchstens 8 zusätzliche adaptive Stützpunkte, Toleranz 5 mm, kein Pad
und keine fixierten Endpunkte) ergeben sich 805 r-z-Zellen und 121.464 rotierte 3D-Schätzvoxel;
119 r-z-Zellen und 120.158 Voxel liegen zusätzlich zu den direkten Messzellen.
Der adaptive Außenfit verwendet vier Stütz-/Endpunkte, seine größte verbleibende
Unterdeckung beträgt 0,6 mm. 44/48 oberen Lückenzellen werden von der Hülle
geschätzt. Insgesamt liegen 48 gespeicherte Extrema außerhalb: 45 an der
inneren Kreisgrenze und 3 an der adaptiven Außenkurve; die größte Abweichung
beträgt 2,8 mm. Diese Werte zeigen die gewählte Geometrie, keine zusätzliche
physische Abdeckung.

**Karte** · `logs/conti/experiments/sweep-v3.4-patterns-20261228/huellenvergleich.html`.
Erstellung und Prüfungen:

```bash
python -m robots.conti.sweep_v3_4_hull_compare
python tests/test_conti_sweep_v3_4_hull_compare.py
node tests/test_conti_sweep_v3_4_hull_compare.js
```
