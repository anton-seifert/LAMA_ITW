# Wie belastbar sind die Arm-Validierungen?

27.12.2026 · [#24](https://github.com/anton-seifert/LAMA_ITW/issues/24) · [Entscheidung](../decisions/conti-validation.md)

## Offline-Smoke mit vier Modulen

Die Beispielparameter beschreiben vier Module à 120 mm, gemischte Elementzahl,
0,009 N·m je Motor und 40 mm Zielradius. Die vorbereitete 10-mm-Karte enthält
348 Zellen: 268 Training und vier Pools zu je 20.

Der Offline-PPO-Smoke lief mit 24 Transitions. Er nutzte `DummyVecEnv` im
Prozess. Drei Kandidaten mit 0/2 Erfolgen auf demselben Zusatzpanel wurden
verglichen. Der Stand bei 8 Transitions gewann nach den Tiebreakern. Policy
und Normalisierung stimmten bytegenau mit dem ausgewählten Paar überein.
Der Reload lief acht Steps. Die 500er-Suite wurde erzeugt und geladen, aber
nicht ausgeführt. Daraus folgt keine Aussage über Policy-Qualität.

## Zwischenstand der 0,2-N·m-Validation

Unter `logs/conti/20261227-042004-arm/tracking/validation/` liegen sechs
Evaluationen `eval-001.json` bis `eval-006.json`. Das wiederholte feste Panel
und die wechselnden Fälle ergeben 240 Episoden. Alle Zielhöhen liegen zwischen
2,8 und 487,9 mm. 190 Starts liegen unterhalb der Base bei z = 0. Der Boden
liegt bei z = −0,8 m. Es gab null Bodenkontakte und null Resetfehler.

127 Episoden verzeichneten mindestens einen gemessenen Modulpeak über 45°.
Der höchste Episodenpeak war 53,398°. Die 20 Reset-Posen ließen sich mit
gespeichertem XML und Config über
`env.reset(seed=1111, options={"start_torque": row["start_torque"], "target_pos": [0., 0., .5]})`
bis auf 0 mm Abweichung reproduzieren. Schon im Reset lagen 12 von 20 Posen
über 45°, bis 53,51° bei benachbarten Startmomenten von je 0,15 N·m. Bei
125 der 127 Episoden über 45° galt das bereits vor der ersten Action. Nur
zwei Episoden starteten darunter und überschritten die Schwelle später.

Diese sechs Validierungen sind ein Zwischenstand mit wiederholtem festen
Panel. Die Häufigkeit erlaubt keine Kausalbehauptung über die Policy.
Die sechs bestehenden `eval-*.json`-Dateien enthalten diese neuen
Biegefelder noch nicht. In künftigen Validierungen mit aktualisiertem Code
werden `reset_max_bend_deg`, `over_limit_at_reset` und
`crossed_limit_from_within` je Episode gespeichert. Aggregierte `bending`-Werte
kommen dann in `eval-*.json` und `summary.json`.

## Grenzen

Der Sweep schätzt erreichbare TCP-Zellen und belegt kein sicheres Halten.
Ein Reset über 45° ist bereits vor der Action vorhanden. Die 500 Testfälle
bleiben bis zum Ende der Checkpoint-Auswahl reserviert. Es gab keinen Lauf der
500er-Suite und aus diesem Zwischenstand folgt keine Aussage über Hardware.
