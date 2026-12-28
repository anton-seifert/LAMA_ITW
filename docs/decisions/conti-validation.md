# Erfolgsquote vor dem reservierten Test auswerten

[#24](https://github.com/anton-seifert/LAMA_ITW/issues/24) · [Versuch](../experiments/conti-validation.md)

Alle 30.000 Vector Steps laufen 20 feste und 20 wechselnde Fälle. Die feste
Gruppe hält 20 Ziele konstant. Die wechselnde Gruppe zieht die Voxel über
aufeinanderfolgende Fenster gleichmäßig durch.

Die besten drei Checkpoints treten mit jeweils eigener Normalisierung auf
denselben 100 erweiterten Fällen an. Zuerst zählt die Erfolgsquote. Bei
Gleichstand folgen weniger Resetfehler, kleinerer Endabstand und weniger
Steps. Dateien `tracking/validation/eval-*.json` dokumentieren einzelne
Fenster. `tracking/validation/selection.json` hält das Ranking fest.

Erst nach der Auswahl wird die 500er-Suite für den Gewinner erstellt und
ausgewertet. Sie steuert kein Training und keine Checkpoint-Wahl. Künftige
Validierungen mit aktualisiertem Code speichern `reset_max_bend_deg`,
`over_limit_at_reset` und `crossed_limit_from_within` je Episode. Aggregierte
`bending`-Werte kommen in Eval und `summary.json`. Die sechs aktuellen
`eval-*.json`-Dateien enthalten diese Felder noch nicht.

Die sechs aktuell vorliegenden Validierungen sind ein Zwischenstand mit
wiederholtem festen Panel. Da 125 der 127 Episodenpeaks über 45° schon vor
der ersten Action im Reset vorlagen, lässt sich daraus keine Kausalwirkung
der Policy ableiten. Bei häufig wechselnder Rangfolge oder hohem Zeitbedarf
die Fallzahlen anhand mehrerer Trainings-Seeds überprüfen.
