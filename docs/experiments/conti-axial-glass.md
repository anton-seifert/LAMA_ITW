# [Issue #5](https://github.com/anton-seifert/LAMA_ITW/issues/5) · Einmodul-Axialkennlinie aus Glaslasten

28.12.2026 · isoliertes MuJoCo-Modell · ohne Training

## Messreihe

Die verbindliche Serie hat eine unbelastete Länge von 100,7 mm. Bei den fünf
bekannten Lasten wurden folgende Längen abgelesen; die 70 mm sind nur eine
Längenschätzung ohne zugeordnetes Gewicht und gehören nicht in den Fit.

| Masse | Gewichtskraft | beobachtete Länge | Verkürzung ab 100,7 mm |
| ---: | ---: | ---: | ---: |
| 316 g | 3,10 N | 95,0 mm | 5,7 mm |
| 402 g | 3,94 N | 90,0 mm | 10,7 mm |
| 540 g | 5,30 N | 88,6 mm | 12,1 mm |
| 690 g | 6,77 N | 89,0 mm | 11,7 mm |
| 760 g | 7,46 N | 88,0 mm | 12,7 mm |

Die Messpunkte sind nicht streng monoton: 690 g ergeben 0,4 mm weniger
Verkürzung als 540 g. Ein monotoner Federverlauf kann diese Differenz nicht
genau nachbilden; die Messreihe enthält deshalb sichtbare Ablese- oder
Versuchs-Streuung.

## Modellvergleich

Isoliertes Modell aus `robots.conti.model_generator.generate_xml` mit einem
Modul, drei Elementen und 100,7 mm Länge,
28 g Eigenmasse, ohne Gravitation und mit einer axialen Endkraft `m·g`. Beide
Modelle werden je Plateau 0,5 s gehalten, erst aufsteigend belastet und dann
in umgekehrter Reihenfolge entlastet. Die Slide-Limits liegen bei ±16,7 mm je
Element (±50 mm über das Modul). Über alle Schritte blieb jeder Slide außerhalb
der Limit-Aktivierungsmarge; kein Anschlag wurde erreicht. Die Peak-Verkürzung betrug 13,83 mm im
bisherigen Modell und 12,79 mm im Kandidaten; die Plateau-Endwerte waren
13,82 mm und 12,75 mm. Beide Läufe waren endlich und warnungsfrei.

Der bisherige Verlauf ist

`F(x) = 490,5·x + 12,19·10⁶·max(x−0,010, 0)³ N`.

Als kompakter monoton progressiver Kandidat wurde auf einem groben Raster der
Längen-RMSE minimiert. Das Raster war `k=360…500 N/m` in 10er-Schritten,
`xₖ=6…10 mm` in 1-mm-Schritten und `k₃ ∈ {10, 20, 30, 40}·10⁶ N/m³`.
Das Minimum liegt bei `k=420 N/m`, Knie `xₖ=9 mm` und `k₃=40·10⁶ N/m³`.
Der lineare Term gilt beidseitig; nur die zusätzliche kubische Rückstellkraft
wirkt bei Kompression oberhalb des Knies:

`F(x) = 420·x + 40·10⁶·max(x−0,009, 0)³ N`.

Der kubische Koeffizient liegt am oberen Rand des geprüften Rasters; er ist ein
Screeningwert aus fünf verrauschten Punkten, keine kalibrierte Materialzahl.

| Last | Länge gemessen | bisheriges Modell | Kandidat |
| ---: | ---: | ---: | ---: |
| 316 g | 95,0 mm | 94,38 mm | 93,32 mm |
| 402 g | 90,0 mm | 92,66 mm | 91,32 mm |
| 540 g | 88,6 mm | 89,91 mm | 89,34 mm |
| 690 g | 89,0 mm | 87,62 mm | 88,31 mm |
| 760 g | 88,0 mm | 86,88 mm | 87,95 mm |
| **RMSE** | — | **1,570 mm** | **1,057 mm** |

Beide Modelle kehren bei Entlastung auf dieselben Längen zurück: 760 g bis
316 g folgen rückwärts derselben Kurve; nach vollständiger Entlastung stehen
beide wieder bei 100,700 mm. Das ist die erwartete elastische Modellantwort,
keine Aussage über Hysterese des echten Moduls.

## Grenze der Extrapolation

70 mm entsprächen 30,7 mm Verkürzung. Das liegt weit außerhalb der Messreihe,
deren größte beobachtete Verkürzung 12,7 mm beträgt. Die Kandidatenformel ist
bis dorthin monoton; ihr algebraischer Kraftwert bei 30,7 mm wäre 421,6 N.
Dieser Wert ist **keine reale Lastprognose**: Es gibt an 70 mm keinen
zugeordneten Kraftmesswert, und der hohe Rasterrandwert für `k₃` wurde nur
innerhalb des beobachteten Bereichs ausgewählt. Für die physische Kraft bei
30,7 mm braucht es eine Messung.

Die Kandidatenformel reduziert den RMSE der fünf Längenpunkte, beseitigt aber
weder deren Streuung noch die Unsicherheit jenseits 12,7 mm. Sie bleibt ein
lokaler Screeningkandidat. Generator, Baseline, Trainingskonfiguration und
produktive Mechanikparameter wurden nicht geändert.

## Reproduktion

```bash
source .venv/bin/activate
python docs/experiments/conti-axial-glass.py
```

Das Begleitskript führt den kleinen Rasterfit aus, simuliert Last- und
Entlastungsfolge mit beiden Profilen und schreibt alle Messwerte nach
`/tmp/conti_axial_glass_results.json`.
