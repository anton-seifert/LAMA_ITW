# [Issue #5](https://github.com/anton-seifert/LAMA_ITW/issues/5) · Biegung und Axialfeder im 2/4/5-Modul-Vergleich

27.12.2026 · MuJoCo 3.4.0 · ohne Policy oder Training

## Fragestellung

Kann eine gemeinsame Biegekennlinie den 560-g-Einseilversuch mit zwei Modulen
und das freie Ausschwingen von vier losen Modulen erklären? Wie verhält sich
dieselbe Kennlinie bei fünf Modulen, und wie stark bestimmt der axiale
Kompressionsanschlag das Ergebnis?

## Versuchsaufbau

Alle Modelle stammen unverändert aus `robots.conti.model_generator`. Pro
physischem Modul gelten 100 mm Länge, 28 g Masse, drei Elemente und 25 mm
Seilführungsradius. Der Motorrollenradius ist 10 mm, Schwerkraft 9,81 m/s²,
Integrator `implicitfast`. Freie Fälle verwenden 100 µs Physikschritt, vier
Seile mit Sollmoment null und einen anfänglichen Gesamtwinkel von 1°, 15° oder
25°, gleichmäßig auf alle Module und Elemente verteilt. Der Arm startet mit
null Winkelgeschwindigkeit. Bei drei Elementen gilt pro Modul `θ=3·q_bend`
für jede Biegeachse und bei gleicher Verkürzung `x=−3·q_slide`. Der Startwert
`qpos0=−0,2 mm` je Axialelement entspricht dem vorhandenen 0,6-mm-Guard pro
Modul; die Federreferenz bleibt `q=0`. TCP-Werte werden nach `mj_forward` mit
dem zugehörigen Simulationszeitpunkt erfasst.

Der 560-g-Fall nutzt zwei Module und nur einen Zugstrang. `m·g = 5,494 N`
entspricht bei der 10-mm-Rolle `0,054936 N·m`. Der gemeinsame Axialzug nutzt
vier gleiche Motorwerte, entweder 0,054936 oder 0,1 N·m je Motor. Diese
Lastsprünge sind numerische Stressfälle.

Der degressive Biegekandidat lautet pro Modul

`M(θ)=k∞·θ+(k0−k∞)·θ0·tanh(θ/θ0)`

mit `k0=0,47 N·m/rad`, `k∞=0,16616 N·m/rad` und `θ0=0,12450 rad` (7,13°).
Damit liegt die Anfangssteigung über der Sekantensteifigkeit von 0,21432
N·m/rad bei 45°. Die gemessene Endbiegung wird nicht als Materialmessung
interpretiert; `k0` und die Kurvenform sind ein Screening-Kandidat.

Für die Axialprüfung bleibt die Generatorfeder `490,5 N/m` aktiv. Die
Zusatzfeder setzt ab absoluter Verkürzung `x=−q=10 mm` ein:

`F(x)=490,5·x + 12,19·10⁶·max(x−0,010,0)³ N`.

Hier ist `x` die absolute Verkürzung pro physischem Modul. Bei gleichmäßig
verkürzten Elementen erhält jedes Element den zusätzlichen Rückstellterm
`3³·12,19·10⁶·max(−q_slide−0,010/3,0)³ N`.

Der bisherige 20-mm-Kompressionsweg stammt aus der ungemessenen Annahme in
[`parametric_model.md`](../../robots/conti/parametric_model.md), dokumentiert
seit Commit `14f845b`; er ist keine belegte harte Grenze. Der konstante
Axialanschlag bleibt in einer Variante aktiv. In der No-stop-Diagnose wird nur
die untere Kompressionsgrenze geöffnet; die obere Grenze gegen Verlängerung
bleibt. Die Zusatzkraft hat das Rückstellvorzeichen.

## Ergebnisse

| 560-g-Test | `k0`-Beginn / Kurve | Module (gesamt) | Module 1 + 2 | MuJoCo-Warnungen |
| --- | ---: | ---: | ---: | --- |
| Linear, d=0,009 N·m·s/rad | 0,21432 konstant | 90,002° | 47,326° + 42,677° | keine |
| Degressiv, d=0,009 N·m·s/rad | 0,47 → 0,16616 | 90,818° | 48,484° + 42,334° | keine |

Der degressive Verlauf passt den 560-g-Endpunkt innerhalb 0,82° an und erhöht
gleichzeitig die Steifigkeit nahe null. Die statische TCP-Position des
degressiven Falls ist `[127,1; 0; 96,1] mm`.

| Freier Fall | Anfangsbiegung gesamt | Periode gleicher TCP-x-Seite | Spitzenquote pro Zyklus | TCP nach Lauf | TCP-Bereich letzte Sekunde |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4 Module | 1° | 1,10–1,11 s | 0,475 | `[0,003; 0; 395,2] mm` | x 0,04 mm; z <0,001 mm |
| 4 Module | 15° | 1,10–1,12 s | 0,471–0,475 | `[0,100; 0; 395,2] mm` | x 0,63 mm; z <0,001 mm |
| 4 Module | 25° | 1,10–1,13 s | 0,466–0,475 | `[0,277; 0; 395,2] mm` | x 0,96 mm; z <0,001 mm |
| 5 Module | 1° | späte Faltung; Restbewegung nach 20 s | — | `[395,2; 0; −158,8] mm` | x 3,74 mm; z 6,72 mm |
| 5 Module | 15° | gefaltete Ruhelage | — | `[396,6; 0; −156,2] mm` | x 0,50 mm; z 0,89 mm |
| 5 Module | 25° | gefaltete Ruhelage | — | `[396,3; 0; −156,7] mm` | x 0,39 mm; z 0,71 mm |

Für Clip `23.51.50` wurden bei 172 px Bildbreite grob folgende Spitzen-X-Werte
abgelesen; die Basis liegt bei etwa 90 px:

| Zeit (s) | 2,1 | 2,6 | 3,1 | 3,6 | 4,1 | 4,6 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Spitze x (px) | 159 | 20 | 123 | 57 | 99 | 73 |
| Spitze minus Basis (px) | +69 | −70 | +33 | −33 | +9 | −17 |

Die Peak-to-Peak-Spanne sinkt grob von 139 auf 66 und 26 px. Clip `23.53.49`
zeigt gleichseitige Maxima bei ungefähr 2,1/3,2/4,2 s und Gegenseiten bei
2,65/3,75 s. Damit liegen die gleichseitigen Perioden bei etwa 1,0–1,1 s;
die Spitzenprojektion fällt ungefähr auf die Hälfte und später stärker. Die
Simulation ergibt 1,10–1,13 s und 0,466–0,475. Basis- und Handbewegung sind
nicht nachgestellt; verglichen wird die freie Antwort nach einer
Anfangsauslenkung. Die Spitze ist im zweiten Clip teilweise abgeschnitten.

Bei fünf Modulen entsteht eine gefaltete Ruhelage. Ihr TCP liegt rund 156 mm
unter der Basis. **Die negative TCP-Höhe ist eine Fehlpassung zur fotografierten
Pose.** Das Foto schneidet die linke Spitze ab; ein vollständiger Bildausschnitt
ist nötig, bevor sich diese Abweichung räumlich bewerten lässt. Das Modell hat
keinen Selbstkontakt und kann daher keine reale gefaltete Kontaktpose
bestätigen. Nach 15° und 25° sind x/z-Restbereiche nach 20 s unter 1 mm; der
1°-Fall bewegt sich nach 20 s noch stärker.

| Vierfacher gemeinsamer Zug | Linear + Anschlag: Endkompression / Peak | Progressiv + Anschlag: Endkompression / Peak | Progressiv ohne Kompressionsanschlag: Ende / Peak |
| --- | ---: | ---: | ---: |
| 0,054936 N·m je Motor (5,494 N je Seil) | 19,40 / 19,95 mm | 19,40 / 19,87 mm | 20,03–20,22 / bis 27,57 mm |
| 0,1 N·m je Motor (10 N je Seil) | 19,40 / 20,00 mm | 19,40 / 19,96 mm | 23,30–23,42 / bis 32,14 mm |

Die beiden Varianten mit Anschlag verbringen jeweils mehr als 99 % der Sekunde
in dessen Aktivierungszone. Die progressive Axialfeder vor demselben Anschlag
entfernt also nicht die Abhängigkeit vom Anschlag. Ohne frühen
Kompressionsanschlag bleibt die Simulation endlich und meldet keine
MuJoCo-Warnung. Die Peaks von 27,57 und 32,14 mm liegen über der bisher
angenommenen, aber ungemessenen 20-mm-Grenze; sie bestätigen oder widerlegen
diesen Wert nicht. Es gibt keinen belegten harten mechanischen Anschlag.
Für die nächste physische Kraft-Verkürzungs-Messung ist die progressive
Axialvariante ohne frühen Kompressionsanschlag der bevorzugte Kandidat.

Für den 0,054936-N·m-Vierfachzug unterscheiden sich 100 µs und 5 µs bei der
Endkompression kaum. Die No-stop-Progressivvariante endet bei beiden
Zeitschritten bei rund 20,22 / 20,16 / 20,09 / 20,03 mm je Modul. Der Peak
liegt in beiden Fällen bei rund 27,6 mm. Dieser CPU-Zeitschrittvergleich ist
kein MuJoCo-Warp-Vergleich; die separate [Warp-Notiz](conti-axial-warp.md)
untersucht die extensionsseitige Aktivierungsmarge.

## Dämpfungsabgleich mit beiden Videos

Für beide Clips wurden 32 Spitzen-X-Punkte im Abstand 0,1 s manuell bei
144×256 px abgelesen; die Unsicherheit beträgt etwa ±2 px. Clip `23.51.50`
hat Ruhezentrumsannahme 70 px, Basis etwa 75 px und projizierte Länge etwa
130 px. Clip `23.53.49` hat 86 px, Basis etwa 81 px und Länge etwa 140 px;
die Spitze ist teilweise abgeschnitten. Die Ausrichtung t=0 liegt jeweils auf
dem ersten linken lokalen Minimum (Rohzeit 2,5 bzw. 2,7 s). Video und Simulation
werden um ihr jeweiliges Ruhezentrums-X zentriert und auf den ersten negativen
Ausschlag −1 normiert. Das Video liefert keine kalibrierte Z-Koordinate und
keine zeitliche Basisbewegung.

Der 4-Modul-Arm startet mit gleichmäßig verteilter Biegung, die so gewählt ist,
dass der projizierte Anfangs-X-Ausschlag dem jeweiligen Video entspricht. Die
Spuren enthalten alle fünf Modulgrenzen und die Weltposition der Basis alle
0,1 s. Verglichen wurden lineare Biegung (0,21432 N·m/rad) und die degressive
Kurve oben mit `d=0,006`, `0,009`, `0,012`, `0,015`, `0,018` und `0,024`
N·m·s/rad. Die progressive Axialfeder bleibt aktiv; die untere
Kompressionsgrenze ist geöffnet. Das 70-mm-Mindestlängenmaß entspricht einer
geschätzten Verkürzung von 30 mm, nicht einem harten Anschlag.

Dieser Videosweep verwendet noch die ältere Axialfeder `490,5 N/m` plus
kubische Zusatzkraft. Die getrennte [Glaslasten-Messung](conti-axial-glass.md)
hat `L0=100,7 mm` und fünf zugeordnete Massen (316, 402, 540, 690 und 760 g)
bis maximal 12,7 mm beobachtete Verkürzung. Ihr Kandidatenfit mit 1,057 mm
Längen-RMSE wurde **nicht** in den Videosweep übernommen. Größere Verkürzung
bleibt als Bereich offen; 70 mm hat keinen zugeordneten Lastmesspunkt. Die
[Warp-Entlastung](conti-axial-warp.md) ist eine separate Constraint-Diagnose.

Das danach eingerichtete policy-freie [Viermodul-Profil](../../robots/conti/experimental_profile.md)
verwendet exakt 100,0 mm je Modul (400 mm gesamt) und übernimmt `420 N/m`,
9-mm-Knie und `40·10⁶ N/m³` nur als vorläufige Annahme bis 30 mm. Es ist nicht
der historische `L0=100,7 mm`-Messkörper; dessen Rohreihe bleibt unverändert.
Der formale Kraftwert von 383,04 N bei 30 mm ist unbestätigt und keine
Bauteilprognose. Das Profil ist getrennt vom vorherigen Videosweep und vom
Trainingsstandard.

| Biegekurve | d (N·m·s/rad) | Mittelwert X-Spur-RMS | Mittelwert Peakquoten-RMSE | Quotientenpaare je Clip |
| --- | ---: | ---: | ---: | ---: |
| linear | 0,006 | 1,851 | 1,890 | 1 |
| linear | 0,009 | 1,859 | 1,847 | 1 |
| linear | 0,012 | 1,854 | 1,804 | 1 |
| degressiv | 0,006 | 0,346 | 0,159 | 3 |
| degressiv | 0,009 | 0,289 | **0,065** | 3 |
| degressiv | 0,012 | 0,264 | 0,067 | 3 |
| degressiv | **0,015** | **0,257** | 0,129 | 3 |
| degressiv | 0,018 | 0,259 | 0,184 | 3 |
| degressiv | 0,024 | 0,274 | 0,266 | 3 |

Die X-Spur-RMS enthält Kurvenform, Phase/Periode und Abklingen. Die
Peakquoten-RMSE vergleicht nur Quotienten aufeinanderfolgender negativer
Minima und positiver Maxima; die Zahl der Paare ist je Fall offengelegt. Damit
liegen die Kennzahlen nicht auf derselben Frage: `d=0,015` minimiert knapp den
gesamten Spurenfehler, `d=0,009` den Fehler der reinen Peakabnahme, und
`d=0,012` liegt bei beiden nahe daran. Die höheren Dämpfungen lassen die
simulierten Spitzen zu schnell kleiner werden. Die Videoannahmen sind wegen
unbekannter Hand- und Basisbewegung keine eindeutige Dämpfungsmessung.

Die Videospur bevorzugt die degressive Biegung gegenüber der linearen. Das
widerspricht der unabhängigen statischen Gegenprobe: Für sieben Lastpunkte
betrug der Winkel-RMSE 3,662° linear und 10,501° degressiv bei d=0,009
([Biegekurvenvergleich](conti-biegekurve.md)). Daher ist weder die degressive
Biegekurve noch ein einzelner Dämpfungswert freigegeben.

Bei d=0,009 ergibt der 560-g-Einseilfall mit zwei Modulen 90,838° Gesamtwinkel;
Modul 1 liegt bei 48,501° und Modul 2 bei 42,337°. Nur Modul 1 setzt das
45°-Reward-Flag. Es gibt keine künstliche Zusatzkraft oder Gelenkgrenze bei
45°. Die Endverkürzungen betragen 11,458 und 10,993 mm, die Peaks 13,329 und
11,880 mm; keine erreicht die geschätzten 30 mm.

Der freie 5-Modul-Fall mit Anfangsbiegung 15° bzw. 25° faltet trotz weniger
als 1 mm TCP-Bewegung in der letzten Sekunde bei z≈−156 mm unter die Basis.
Die größten Modulbiegungen erreichen etwa 100,5° und 53,4° und bleiben als
Reward-Überschreitungen sichtbar; das Modell erzeugt dabei keine künstliche
Kraft. Die größte Verkürzung bleibt bei rund 3,3 mm. Das ist weiterhin eine
Fehlpassung zur fotografierten Pose.

Die vollständigen normierten Video- und Simulationszeitreihen einschließlich
Grenzpositionen stehen lokal und gitignored in
`logs/conti/experiments/mechanics-damping-20261227/damping-traces.json`;
der Offline-Viewer liegt daneben. Das JSON enthält Schema v1, beide Video-
Ablesungen, Unsicherheiten, Parameter und Fallmetriken.

## Reproduktion

```bash
source .venv/bin/activate
python -m robots.conti.mechanics_probe --output /tmp/conti-mechanics.json
python -m robots.conti.mechanics_probe --damping-traces logs/conti/experiments/mechanics-damping-20261227/damping-traces.json
python -m robots.conti.mechanics_probe --extend-damping-traces logs/conti/experiments/mechanics-damping-20261227/damping-traces.json
python -m robots.conti.mechanics_trace_view
```

Das Skript schreibt nur eine Ergebnis-JSON. Es ändert weder Generator,
Baseline-XML, lokale Config noch Training. Die Modellauswahl bleibt offen, bis
Biegemoment-Winkel- und Axialkraft-Verkürzungs-Kurven am echten Modul gemessen
sind. Vollständige Tabellen und Grenzen stehen in der
[Entscheidung](../decisions/conti-mechanics.md).
