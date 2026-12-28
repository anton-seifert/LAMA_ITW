# Parametrisches Modell unter Eigengewicht

24.12.2026 · MuJoCo 3.4.0 · fünf Module à 100 mm und 28 g · ohne Policy

**Das ursprüngliche Modell kippt aus der Senkrechten.** Bei perfekt geradem
Start verdeckt die Symmetrie diesen Effekt. Ein kleines Verkippen am ersten
Biegegelenk zeigt ihn auch ohne Motorzug. Für das Training bleibt die
nominale Sechs-Gelenk-XML der Standard.

## Warum zwei Parametersätze?

In der Motorrechnung im Info-Repo (`Documentation/Motor Selection/torque_calculation.py`)
steht `krot = 0.0029` pro Grad. Die Rechnung verwendet sechs Segmente und
180° Gesamtwinkel. Die Länge des gemessenen Prüfkörpers fehlt.

- Die ursprüngliche XML interpretiert den Wert pro Modul als 0,16616 N·m/rad.
- Der [Versuch](../../robots/conti/segment_parameters_upright_trial.json)
  prüft, wie sich derselbe Wert als Gesamtsteifigkeit eines **fünfteiligen**
  Arms auswirkt. Fünf gleiche Federn in Reihe erfordern dann je
  5 × 0,16616 = 0,83079 N·m/rad. Die Biegedämpfung ist versuchsweise
  zehnmal höher. Die axialen Parameter bleiben gleich.

Beide Interpretationen sind unbestätigt. Für die Kalibrierung braucht es
eine Moment-Winkel-Kurve an einem einzelnen 100-mm-Modul sowie das
Abklingen nach einer Auslenkung.

## Störung und Lastfälle

Erstes X-Biegegelenk aus der XML-Startpose um 0,0001 rad auslenken.
Seitlicher TCP-Versatz zu Beginn rund 0,050 mm. Zwei Sekunden unter
Eigengewicht simulieren, alle Sollmomente null. Zeitschritt 5 µs.

| Steifigkeit pro Modul (N·m/rad) | Dämpfung (N·m·s/rad) | Seitlicher Versatz nach 2 s |
| ---: | ---: | ---: |
| 0,16616 | 0,01 | 111,391 mm |
| 0,16616 | 0,10 | 3,327 mm |
| 0,83079 | 0,01 | 0,025 mm |
| 0,83079 | 0,10 | < 0,001 mm |

Mehr Dämpfung allein verlangsamt das Kippen. Die steifere Variante mit
der ursprünglichen Dämpfung schwingt länger um die Mittelachse.
Beim einseitigen Zug mit 0,01 N·m blieb die steifere Variante mit alter
Dämpfung bis zum Timeout in Bewegung. Umgekehrt kam die weichere Variante
mit mehr Dämpfung nach 2,87 s zur Ruhe, aber 240 mm unter der Basis.

| Konstanter Zug | Ursprünglicher Parametersatz | Steifer und stärker gedämpft |
| --- | --- | --- |
| 0 N·m | TCP-Höhe 492,64 mm | 492,64 mm |
| 4 × 0,0122625 N·m | TCP-Höhe 443,05 mm | 443,05 mm |
| Motor 1 mit 0,01 N·m | Timeout bei 7 s, 81,27° | 1,47 s, 4,39° |
| Motor 1 mit 0,04 N·m | Timeout bei 7 s, 84,76° | 1,39 s, 15,69° |
| Zufallsstart mit Seed 128745 | 5,41 s, TCP 175 mm unter Basis | 1,28 s, TCP 352 mm über Basis |

Winkel beziehen sich auf das am stärksten gebogene Modul beim Reset oder
Timeout. Die zwei symmetrischen, zwei einseitigen und fünf Zufallsstarts
der Versuchsvariante blieben in den anschließenden 100 ms innerhalb von
0,355 mm. Das prüft einzelne statische Posen. Der Arbeitsraum und die
Eignung für das Training sind offen.

In den [Lastwechseltests](../decisions/conti-bending.md) lag der höchste
axiale Slide-Wert der Versuchsvariante bei −120 µm (0,1 N·m, Seed 786321)
und −3,667 µm (4,6 N·m, vier Seeds). Keines der 25 Elemente überschritt
in diesen Sequenzen die Nennlänge. Die 4,6 N·m sind ein numerischer
Stresstest. Selbstkontakt fehlt weiterhin.

## Nachvollziehen

Die Versuchsdatei überschreibt nur Steifigkeit und Dämpfung der Biegeachsen.
Die übrigen Werte kommen aus den Generator-Defaults. Die neue XML wird in
einem temporären Ordner erzeugt. Alle Kommandos ab Repo-Root.

```bash
source .venv/bin/activate
TRIAL="$(mktemp -d)/robot.xml"
python -m robots.conti.model_generator --parameters robots/conti/segment_parameters_upright_trial.json --output "$TRIAL"
python -m robots.conti.check_starts --xml "$TRIAL"
python -m robots.conti.stress_test --xml "$TRIAL" --torque 0.1 --seed 786321
python -m robots.conti.stress_test --xml "$TRIAL" --torque 4.6
```

Der Startcheck nutzt die versionierte Baseline für Motorgrenzen, Radius und
Settling. Jeder Start hat genau einen Versuch. Ein Timeout, Bodenkontakt, eine
MuJoCo-Warnung oder mehr als 1 mm Drift führen zu einem Fehlerstatus. Ein
statischer Check kann auch bei einer stark gefalteten Pose bestehen. Deshalb
im CSV zusätzlich Höhe und Modulwinkel prüfen.
