# [Issue #5](https://github.com/anton-seifert/LAMA_ITW/issues/5) · Degressive Biegefeder an sieben statischen Lastpunkten

28.12.2026 · MuJoCo · zwei Module · ohne Policy oder Training

## Frage und Aufbau

Passt die bestehende degressive Biegefeder die statische Biegekennlinie besser
als die lineare Feder? Als Messbasis dienen die sieben Lastpunkte der
`K_rotation`-Tabelle in
`Continum-Robot-Info/Documentation/Calculating k_rot/cals_for_k_rot.xlsx`:
28, 100, 200, 300, 400, 500 und 560 g mit 4°, 9°, 17,5°, 23,5°, 31,5°,
36,5° und 45° Biegung pro Segment.

Jeder Lastpunkt wurde in `robots.conti.mechanics_probe.run_load` mit zwei
identischen 100-mm-Modulen, drei Elementen pro Modul, 28 g je Modul und
100 µs Zeitschritt ausgeführt. Die Dämpfung ist in beiden Varianten
0,009 N·m·s/rad. Beide verwenden dieselbe progressive Axialfeder. Die untere
Axialgrenze ist im Probe auf −0,5 m verschoben, also weit außerhalb des
gemessenen Wegs; sie wurde nicht entfernt. Die obere Grenze gegen Verlängerung
bleibt aktiv. Das Motormoment ist `m · 9,81 · 0,010 m`; damit zieht der
Seilstrang mit `m · g` und greift am 25-mm-Führungsradius an.

Die Tabelle nennt den Winkel eines Segments. Für den Vergleich wurde daher
der doppelte Tabellenwinkel als Ziel für `tip_angle_deg` der Zwei-Modul-Pose
verwendet. Die Referenzsekantensteifigkeit bei 45° wurde aus dem 560-g-Endpunkt
abgeleitet. In diesem Vergleich wurden weder der lineare noch der degressive
Parametersatz erneut gefittet:

- linear: `k = 0,214322668 N·m/rad`;
- degressiv: `k0 = 0,47`, `k∞ = 0,166157761 N·m/rad`, `θ0` wie im Probe
  aus der 45°-Sekantensteifigkeit berechnet.

Je Last lief die Simulation 3 s. Es gab keine MuJoCo-Warnungen. Der RMSE
ohne 560 g nutzt dieselben unveränderten Parameter und entfernt nur den
letzten Messpunkt.

## Ergebnisse

| Gewicht | Ziel gesamt | Linear | Degressiv |
| ---: | ---: | ---: | ---: |
| 28 g | 8° | 4,23° | 1,79° |
| 100 g | 18° | 15,44° | 6,74° |
| 200 g | 35° | 31,58° | 16,29° |
| 300 g | 47° | 48,07° | 33,58° |
| 400 g | 63° | 64,52° | 55,93° |
| 500 g | 73° | 80,61° | 78,09° |
| 560 g | 90° | 90,02° | 90,84° |

| Kennzahl | Linear | Degressiv |
| --- | ---: | ---: |
| RMSE, alle sieben Punkte | 3,662° | 10,501° |
| RMSE ohne 560 g | 3,955° | 11,338° |

## Einordnung

Der vorhandene degressive Kandidat trifft den 560-g-Endpunkt, erklärt die
übrigen statischen Punkte aber deutlich schlechter als die lineare Feder.
Sein RMSE ist über alle sieben Punkte rund 2,9-mal so hoch; ohne den
560-g-Punkt rund 2,9-mal so hoch. Insbesondere unterschätzt er die Zielbiegung
bei 100–400 g stark. Diese Tabelle stützt die konkrete degressive Kurve daher
nicht als statische Kennlinie.

Das widerlegt keine degressive Materialantwort allgemein: Die Messreihe hat
keine dokumentierten Entlastungspunkte, Wiederholungen oder Unsicherheiten,
und die Übertragung auf zwei Module setzt gleiche Zielbiegung pro Modul
voraus. Der Test ist ein Vergleich der vorhandenen Parameter, kein neuer Fit
und keine physische Kalibrierung. Die Mechanikparameter bleiben
Versuchskandidaten; Generator, Baseline und Trainingspipeline wurden nicht
geändert.

## Reproduktion

```bash
source .venv/bin/activate
python docs/experiments/conti-biegekurve.py
```

Das Begleitskript nutzt `mechanics_probe.run_load` und schreibt die vollständige
JSON nach `/tmp/conti_biegekurve_results.json`. Für einen anderen Zielpfad
`--output /pfad/datei.json` angeben.
