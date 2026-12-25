# Conti · Stand vom 24.12.2026

**Für Training und Replay das nominale Modell verwenden.** Die Pipeline ist auf
[`codex/conti-stable-pipeline`](https://github.com/anton-seifert/LAMA_ITW/tree/codex/conti-stable-pipeline)
gepusht. Der Branch baut auf `codex/parametric-continuum` auf. `main` blieb unverändert.
[Quickstart und Befehle](../../robots/conti/README.md) ·
[GitHub-Issues](https://github.com/anton-seifert/LAMA_ITW/issues) ·
[Übergabe](conti-uebergabe-2026-12-24.md)

## Was funktioniert

| Bereich | Ergebnis auf dem Branch |
| --- | --- |
| #9, #7 · Cleanup und Reset | Korrigierte Sensordaten, Kontakt am Basispivot und Joint Stops. Der Reset prüft 100 ms durchgehend TCP- und Gelenkgeschwindigkeit. Nach 7 s meldet ein fester Start einen Fehler. |
| #8, #13 · Tests | 500 neue feste Fälle für das nominale Modell. 20 separate Diagnosefälle, darunter ein absichtlich unerreichbares Ziel. Einzelne Fälle per ID auswerten oder wiedergeben. |
| #11, #12 · Actions und Reward | −1 / 0 / +1 ergeben 0 / 0,05 / 0,1 N·m Zugmoment. Ab 45° pro Modul steigt der Reward-Abzug quadratisch. Das parametrische Modell hat dort keinen mechanischen Anschlag. |
| #10, #20 · Replay | Training, Evaluation und Replay verwenden dieselbe Env-Konstruktion. Gespeicherte XML, Policy, Config und Normalisierung werden zusammen geprüft. Die HTML-Timeline zeigt die vollständigen Kurven, Einzelbilder, Speed-Regler und den größten Momentensprung. |
| #14, #15, #18 · Workflow | Lokale Config bleibt aus Git. Template und Baseline sind versioniert. Jeder Run hat einen Ordner unter `logs/conti/<timestamp>/`. Die README enthält kopierbare Befehle. |
| #16, #17 · W&B | Online wartet der Runner vor dem Lernen auf das Modell-Artifact. Validierung während des Trainings und der abschließende 500er-Test haben getrennte Metriken. Teilläufe erscheinen separat. |
| #19 · Observation Space | Baseline mit relativen Motorwinkeln, Geschwindigkeiten, letztem Sollmoment, einer IMU und Ziel. Keine Seilspannung. Zweite IMU als Option mit passendem XML-Sensorpaar. |

## Was geprüft wurde

- **80/80 automatisierte Tests bestanden** auf [db0835d](https://github.com/anton-seifert/LAMA_ITW/commit/db0835dba3b5e2f06ecf3441100878afd97acc83). PPO-Smoke-Test mit zwei Workern, 24 Transitions, zwei Validierungen und Checkpoint-Reload. Alle 20 Diagnosefälle liefen ohne Reset-Fehler. Das Budget von acht Actions pro Episode reicht nicht für 50 Halteintervalle. Die Policy wurde nicht ausgelernt.
- **288/288 Starts** im nominalen und im Spring-Modell eingeschwungen. Größte Drift in den folgenden 100 ms bei konstantem Moment **0,757 mm**.
- **1.000/1.000 Start- und Zielzustände** der neuen 500 Fälle reproduziert, maximale Drift **0,706 mm**. Die alte Suite bleibt für ältere Runs erhalten. Nur 107 ihrer 500 gespeicherten Ziele ließen sich mit denselben Momenten im korrigierten Modell auf 5 cm genau reproduzieren.
- **Kein Policy-Score auf den 500 Fällen.** Der Abschlusstest bleibt bis zum fertigen Training reserviert. 316 Ziele liegen außerhalb des geometrischen Trainingsbereichs. Der Bericht weist die Teilgruppen separat aus. [Messwerte und Grenzen](conti-static-reset.md)
- **Replay von Fall 7** mit 305 Actions plus Reset-Pose geprüft. Alle 306 gespeicherten Zustände ergaben erneut dieselben TCP-Positionen und Motorbefehle. HTML auf Desktop- und Mobilansicht, MP4 mit EGL und der native Viewer mit X11 liefen durch. Die direkte Wayland-Ausgabe ist auf diesem Rechner abgestürzt. Die Replay-Befehle wählen hier automatisch X11.
- **W&B** lokal im Offline-Modus geprüft. Die Upload-Bestätigung im Online-Modus wurde mit einem Testdouble geprüft.

## Offene Punkte

**Parametrisches Modell.** Bei 4,905 N zusätzlichem symmetrischem Zug verkürzten
sich die fünf Module zusammen um 49,6 mm. In den geprüften Lastwechseln trat
keine axiale Verlängerung über Nennlänge auf. Das kostet 2.000 Physikschritte
pro Action und 3 mm Vorspannweg im gesamten Modell.
Bei einseitig 0,01 oder 0,04 N·m überschritt die Biegung eines Moduls 80° und
der Reset lief nach 7 s ins Timeout. Ein weiterer Start kam unterhalb der
Basis zur Ruhe. Unter Eigengewicht wächst ein seitlicher Versatz von 0,05 mm
in 2 s auf 111 mm. Die [separate Versuchsvariante](conti-upright.md) kehrt
mit fünffacher Biegesteifigkeit und zehnfacher Biegedämpfung in die Senkrechte
zurück. Die Bezugslänge aus der Motorrechnung und die Messwerte am Roboter
bleiben offen. [Biegung und Lastwechsel](../decisions/conti-bending.md)

**Hardware.** 0,1 N·m ist eine vorläufige Simulationsgrenze. Der separate
Motorgrenzwert beträgt 4,6 N·m. Auch das Reward-Gewicht 100, die Dämpfung und
die Kompression von 10 mm pro Modul unter 500 g sind Annahmen. IMU-Montage,
Homing, CAN-Timing und ein Vergleich der Observation Spaces stehen aus.

**GitHub-Stand am 25.12.** 13 von 15 Issues sind als erledigt geschlossen.
Offen sind der [Hardwareabgleich #19](https://github.com/anton-seifert/LAMA_ITW/issues/19)
und [Sequential Tracking #21](https://github.com/anton-seifert/LAMA_ITW/issues/21).

**Nachtrag zu #13** · [443eecf](https://github.com/anton-seifert/LAMA_ITW/commit/443eecfc225470d4a55c60dfddb496d3ecae32e8)
gleicht die Richtung der Diagnoseziele 17/18 an. Der Radiusunterschied
beträgt nominal 7,00 mm und beim Spring-Modell 58,65 mm. Der Einzelbericht
zu Fall 17 stimmte in allen 33 Spalten mit dem Gesamtlauf überein.
12 gezielte Tests für Diagnose und Replay bestanden. Alle 20 Fälle liefen
mit einem separaten Smoke-Checkpoint ohne Reset-Fehler, der Negativtest
bestand. Es wurde keine Policy auf den 500 Fällen ausgewertet.

Beim Wechsel auf einen älteren Branch vorher die lokale
`robots/conti/config.py` sichern. Ältere Branches führen diese Datei noch in Git.
