# Nur gemessene Spuren füllen den Arbeitsraum

[#22](https://github.com/anton-seifert/LAMA_ITW/issues/22) · [Messung](../experiments/conti-workspace.md)

Jede belegte obere Zelle stammt aus einem gemessenen TCP-Punkt oder aus einem
älteren, als gemessen gekennzeichneten Workspace-Artefakt. Rotation und
Hüllenfüllung sind im Workspace-Artefakt ausdrücklich ausgeschlossen. Der
versionierte `lama-itw.conti.workspace`-Datensatz speichert sortierte,
eindeutige ganzzahlige XYZ-Zellindizes, Meter, Weltkoordinaten, einen
base-anchored Ursprung `[0, 0, 0]`, die Zellgrenze, Rastergröße, Armradius,
effektive XML-Identität, Startposen, Herkunft und SHA-256-ID. Schätzungen
bleiben in einem Diagnoseformat und erscheinen nicht als gemessene Belegung.

Workspace-Ermittlung und Validation sind getrennte Schritte. `--prepare-only`
misst beziehungsweise lädt nur das Arbeitsraum-Artefakt und benötigt weder
W&B noch Training. Die Validation liest anschließend genau dieses Artefakt,
erzeugt eine eigene versionierte Split-Datei, die `workspace_id` referenziert,
und übernimmt daraus die Trainings- und Evaluationszuordnung. Eine Änderung
an Modell, Raster oder Zellen macht die Split-Referenz ungültig. Eine
`explicit_transfer`-Karte erhält die ursprüngliche Modell- und Workspace-ID;
übertragene Zellen werden nicht als unter dem Zielmodell gemessen umgedeutet.

Der Resolver nutzt zuerst eine Karte mit exakt passender Physik, Armlänge,
Zielradius und Rastergröße. Passende Rohspuren können ein anderes Raster ohne
neuen Sweep erzeugen. Ohne beides werden 72 Sweep-Fälle und 20 eingeschwungene
Startposen gemessen. `--resweep` erzwingt eine neue Aufnahme. `--workspace PATH`
prüft einen expliziten Artefaktpfad streng.

`--reuse PATH` ist ein expliziter Transfer für ein Modell mit gleicher
Gesamtlänge. Bei geänderter Physik werden 20 Startposen neu gemessen. Die
Zellen werden als `kind=explicit_transfer` markiert und gelten nicht als
unter der Zielphysik gemessene Reachability.
Nach einer Änderung von Seilführung, Motorlimit oder Mechanik neu messen.
Die 45° pro Modul sind ein Reward-Term und kein physischer Anschlag.

## Sweep V3 · Messdaten getrennt halten

Die V3-Aufnahme fügt 3.309 direkt beobachtete 10-mm-Zellen gegenüber V2
hinzu. Sie misst 11.372 V2-Zellen nicht erneut und enthält insgesamt weniger
Zellen als die vollständige V2-Aufnahme. Deshalb bleibt V2 unverändert; V3
ersetzt keine bestehende Karte. Falls später eine neue Karte gebaut wird,
kann sie aus der Vereinigung der beiden direkt gemessenen Rohdatensätze neu
berechnet werden.

Die Kontrollbahnen stützen 90°-Rotation für die festen Zugrichtungen, zeigen
aber bei 135° und 315° rund 68 mm P95-Abweichung. Dynamischer Mix4 weicht bei
90° und 270° ebenfalls stark ab. Die Ein- und Vier-Schnitt-Näherungen decken
zwar 89,4 % beziehungsweise 91,6 % der direkten V3-Zellen ab, ergänzen aber
5.960 beziehungsweise 6.170 Zellen, die in V2 oder V3 nicht gemessen wurden.
Hüllenfüllung deckt noch weniger beobachtete Zellen ab. Keine Näherung füllt
Training, Validierung oder Test.

Ein V3-Halteindiz bleibt eine 100-ms-Simulationsbeobachtung im 10-mm-Voxel.
Es ersetzt weder eine Messung mit der Hardware noch die bestehenden
Reachability- und Splitregeln.

## V3.1 · XZ-Messung und Hülle bleiben Diagnose

V3.1 misst die 2D-XZ-Motorwertabdeckung separat. Die vollständige Aufnahme
unter `logs/conti/experiments/sweep-v3.1-20261227-174400/` umfasst 1.638
signierte XZ-Zellen; Faltung über negative x ergibt 895 Zellen und fügt
111 Zellen gegenüber der gemessenen positiven Seite hinzu. Die obere Lücke
r=20–75 mm, z=420–500 mm enthält 30 von 48 Zellen; 18 fehlen weiterhin.
Der äußere Bereich ab 350 mm enthält 51 gefaltete XZ-Zellen. Die gemessene
seitliche Abweichung bleibt im verwendeten Modell bei 0 mm.

Die aus 720 gemessenen (r,z)-Paaren gedrehte 3D-Karte enthält 105.320
geschätzte Zellen und überdeckt 98,8 % der 18.252 V3-Direktzellen. 87.286
Ringzellen kommen in V3 nicht direkt vor. Die V3.1-Polarhülle enthält
95.092 Zellen bei 0 mm Abstand und ergänzt 408 Zellen über das gedrehte
V3.1-Ringprofil hinaus. Diese Vergleichswerte sind rechnerische Schätzungen.

**Entscheidung:** V3.1-Zellen, Rotationsprofile und Polarschätzungen werden
nicht in RL-Ziele, Benchmark-Splits oder die vorhandene V2/V3-Karte übernommen.
Die Karte zeigt Messung, Faltung, Rotation und Hülle getrennt. Das gute
V3-Abdeckungsmaß der Ringrotation ersetzt keine unabhängige Messung der
zusätzlichen Azimute. Eine spätere Änderung ist erst begründet, wenn
unabhängige Messdaten die zusätzlichen Zellen bestätigen und die obere Lücke
separat geprüft ist. Reproduktion, Steuerfolgen und methodische Grenzen stehen
in der [V3.1-Messung](../experiments/conti-workspace.md#sweep-v31--motorwertabdeckung-in-xz).

## V3.1 Random-Folge · Low-Preload verbessert die obere Lücke

Fünf Verfahren wurden mit gleichem Budget von 2.000 Control-Schritten und
drei gepaarten Seeds gemessen. Das feine Low-Preload-Raster erreicht im Mittel
36,0 ± 2,6 der 48 Zellen in r=20–75 mm, z=420–500 mm und ergänzt 49,7 ± 7,2
obere XZ-Zellen gegenüber den langsamen und schnellen V3.1-Spuren. Die
Baseline kommt auf 5,0 ± 4,6 Lückenzellen, einzelne Einmotorvarianten auf
26,7 ± 0,6 und schnelle unabhängige Rampen auf 10,7 ± 1,5. Kein Verfahren
füllt die Lücke vollständig; keins erreicht in diesen Läufen r≥350 mm.

**Entscheidung:** Die Low-Preload-Spur ist der beste nächste 2D-Messmodus für
diese Lücke, aber die 10-mm-Zellen bleiben Diagnose. Ihr aus Rotation
abgeleiteter 3D-Wert ist nicht als direkter 3D-Nachweis zu behandeln. Die
Bestandskarte, RL-Ziele und Benchmarks bleiben unverändert. Neu bewerten,
wenn unabhängige Richtungen oder andere Physik die Lückenzellen bestätigen.
Die Seeds, Kommandos, Laufzeiten und Streuungen stehen in der
[Random-2D-Messung](../experiments/conti-workspace.md#gepaarter-random-2d-vergleich-v31).

## V3.3 · Intervallwandern bleibt ein Diagnosemodus

Die radial neu ausgewertete V3.3-Fensterfahrt ergänzt V3.1 langsam+schnell um
14 r-z-Zellen und 536 rotierte 3D-Schätzvoxel; die obere Lücke wächst von
17 auf 26/48. M1 und M3 sind nach `r=hypot(x,y)` gefaltet gleich. Die Vereinigung
aller 41 bisherigen Reihen umfasst 807 r-z-Zellen, 119.876 Rotationsvoxel und
41/48 Lückenzellen. Ältere |x|-Summen sind damit ersetzt.

**Entscheidung:** V3.3 bleibt Messdiagnostik. Direkte TCP-Zellen bleiben von
Ringrotation und polaren Hüllenschätzungen getrennt. Keine abgeleiteten Zellen
werden in Workspace, RL-Ziele, Validierung oder Tests übernommen.

## V3.4 · Random Bursts sind der effiziente Zusatz

18 Muster mit drei Seeds wurden je 2.000 Controls auf demselben 0,2-N·m-Modell
gemessen. Die Vereinigung von V3.1 langsam+schnell mit Random Bursts erreicht
722 r-z-Zellen, 107.400 rotierte Schätzvoxel und 25/48 Lückenzellen. Gegenüber
den 41 bisherigen Reihen fügt sie 8 r-z-Zellen und 1.740 rotierte Voxel hinzu;
die Lücke bleibt bei 41/48. Alle 18 V3.4-Muster zusammen steigern die alte
Gesamtsumme auf 817 r-z-Zellen und 121.812 Rotationsvoxel, ohne weitere
Lückenzelle. Weitere Mustervarianten sind für diese Lücke weniger effizient.

**Entscheidung:** Random Bursts bleibt eine lokale Vergleichsreihe. Keine
V3.4-Messung ändert Workspace, RL-Ziele, Trainingsdaten oder Tests. Die sieben
fehlenden Zellen brauchen unabhängige physische oder 3D-Bestätigung, falls sie
für ein konkretes Ziel relevant werden. Karte und vollständige Auswertung
stehen unter [V3.4](../experiments/conti-workspace.md#v34--18-neue-2d-muster).

## V3.4 · geglättete Hüllen bleiben Vergleichsmodelle

Die interaktive Kurvenkarte verwendet L=500 mm aus `qpos_spring` bei g=0.
Der reset-`qpos0`-Abstand 497 mm ist dafür nicht verwendet. Rohkurve, Kreis,
versetzter Bogen, PCHIP, adaptiver PCHIP, Einhüller und Bézier liefern
unterschiedliche Zusatzflächen und Zahl an Extrempunkten außerhalb. Spline,
adaptiver Spline und Bézier binden optionale Endpunkte als Fitbedingungen ein;
Rohkontur und Kreise setzen sie sichtbar nach dem Fit. Die Fits sind
Schätzungen auf Min/Max je belegtem 1°-Bin; der einhüllende Kreis vergrößert
besonders stark die unbestätigte Fläche.

**Entscheidung:** Keinen Glättungsalgorithmus als Messung oder Workspace-Ziel
übernehmen. Das UI dient dazu, den Einfluss der Kurvenform und Randbedingungen
sichtbar zu machen. Alle Kurven und Pad bleiben innerhalb der 500-mm-Kugel;
leere Auswahl erzeugt keine Kurve. Methodik und Vergleichszahlen stehen in der
[Hüllenkarten-Auswertung](../experiments/conti-workspace.md#v34--interaktiver-vergleich-geglätteter-hüllen).
