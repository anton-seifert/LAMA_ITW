# Conti · Offene Versuche

Neue Idee hier mit Hypothese und nächstem Test eintragen. Ergebnisse mit
Modell- und Config-Version unter [experiments](../experiments/) ablegen.
Übernommene Änderungen unter [decisions](../decisions/) begründen.

| Frage | Hypothese | Nächster Test |
| --- | --- | --- |
| Welcher Arbeitsraum ist statisch erreichbar? | Ein Teil des geometrischen Trainingssektors ist bei 0,1 N·m zu weit innen. | Unabhängige Torques und Halteversuche pro Radiusband messen. Getrennt nach Modell, besonders bei 0,30–0,40 m. [Audit](../experiments/conti-static-reset.md) |
| Welche Steifigkeit hat ein Modul? | Die Bezugslänge von `krot` entscheidet über die Stabilität im Stand. | Kraft und Verkürzung bei Be- und Entlastung messen. Biegemoment und Winkel am gleichen Modul aufnehmen. [Versuch](../experiments/conti-upright.md) |
| Welche Sensorsignale sind stabil? | Getrennte Datenalter von Motoren und IMUs beeinflussen die Regelung. | [#19](https://github.com/anton-seifert/LAMA_ITW/issues/19) · CAN- und IMU-Zeitstempel unter Last loggen. Achsen, Homing, Jitter, Aussetzer und Spiel bei Richtungswechseln prüfen. |
| Bringt eine zweite IMU einen Vorteil? | Eine zusätzliche lokale Messung hilft, ähnliche TCP-Posen zu unterscheiden. | Montagepunkt festlegen und 21 gegen 27 Inputs vergleichen. Danach einzeln Velocity History, gefilterte Winkelbeschleunigung und getrenntes Torque Feedback testen. |
| Wie gelingt der Wechsel zum nächsten Ziel? | Curriculum Learning erleichtert das getrennte Lernen von Anfahren und Halten. | [#21](https://github.com/anton-seifert/LAMA_ITW/issues/21) · Zurückgestellt. Später Reach Rate, Hold Success, Drift und Überschwingen je Phase auswerten. |

Für Policy-Vergleiche dieselben Seeds, Trainingsbudgets und separaten
Validierungsfälle verwenden. Die 500 festen Fälle bleiben dem Abschlusstest
vorbehalten.

## Drei kleine Versuche vor dem nächsten großen Training

1. **Gleicher TCP, unterschiedliche Vorspannung.** Diagnosefälle 15 und 16 mit derselben Policy abspielen. Beim Nominalmodell bleibt die Startposition gleich. Beim Spring-Modell verkürzt sich die Kette. TCP-Höhe beim Reset, erste Positionsänderung und Zeit bis zum Ziel vergleichen. Das zeigt, ob die Policy auf die Kompression reagiert.
2. **Steifigkeit aus einem Seitenvideo schätzen.** Eine Skala und je eine Markierung pro Modulgrenze ins Bild nehmen. Aus den sechs Punkten pro Frame die fünf Längen und Richtungen bestimmen. Zuerst eine ebene Bewegung mit bekannter Last auswerten. Steifigkeit an einer Last anpassen und den Fehler bei einer zweiten Last messen. Ein Video in einer Ebene reicht für räumliche Biegung nicht aus.
3. **Zweite IMU gezielt platzieren.** In der Simulation dieselben Lastwechsel mit einem zusätzlichen Sensor an Modul 2, 3 oder 4 wiedergeben. Jeweils die TCP-IMU und Motorwerte allein gegen die Variante mit Zusatzsensor vergleichen. Als Kriterium den Vorhersagefehler des größten Modulwinkels auf separaten Lastwechseln nutzen. Damit lässt sich der Montageort vor einem erneuten PPO-Training eingrenzen.
