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
