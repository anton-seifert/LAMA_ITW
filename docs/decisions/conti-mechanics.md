# [Issue #5](https://github.com/anton-seifert/LAMA_ITW/issues/5) · Biege- und Axialparameter bleiben Versuchskandidaten

27.12.2026 · Entscheidung nach dem [Mechanik-Screen](../experiments/conti-mechanics-robustness.md)

## Entscheidung

Die degressive Biegekurve `k0=0,47 N·m/rad`, `k∞=0,16616 N·m/rad` und
`θ0=7,13°` bleibt ein Screening-Kandidat. Der Dämpfungssweep über beide
Videospuren hat keinen eindeutigen Wert ergeben: `d=0,015 N·m·s/rad`
minimiert den vollständigen normierten X-Spur-RMSE knapp mit 0,257; der
Vergleich reiner Peak-Abnahmequoten bevorzugt `d=0,009` mit RMSE 0,065.
`d=0,012` liegt bei beiden Metriken nahe. Video und Simulation haben
unterschiedliche Projektion und unbekannte Basisbewegung.

Die Videoauswertung bevorzugt die degressive Biegekurve gegenüber der linearen.
Die statische Gegenprobe auf sieben Lastpunkten kommt zum gegenteiligen
Ergebnis (Winkel-RMSE 3,662° linear gegen 10,501° degressiv; siehe
[Biegekurvenvergleich](../experiments/conti-biegekurve.md)). Der Konflikt
verhindert eine Auswahl für den Trainingsstandard; Biegesteifigkeit und
Dämpfung bleiben physisch zu messen.

Das ist keine Freigabe für den Trainingsstandard. Der Fünfmodul-Arm findet
zwar eine stabile gefaltete Lage, aber der TCP liegt dabei etwa 156 mm unter
der Basis. Das Selbstkontaktmodell fehlt. Die beobachtete Foto-Pose ist damit
nicht ausreichend erklärt.

Die progressive Axialvariante ohne frühen Kompressionsanschlag als bevorzugten
Kandidaten für die nächste physische Kraft-Verkürzungs-Messung verwenden. Der
20-mm-Kompressionsweg ist die ungemessene Annahme aus
[`parametric_model.md`](../../robots/conti/parametric_model.md), dokumentiert
seit `14f845b`; ein harter mechanischer Anschlag ist nicht belegt. Mit dem
Anschlag liegt der Arm bei vier gemeinsamen Zügen fast durchgehend in dessen
Aktivierungszone. Als neuer Nutzerschätzwert gelten 70 mm Mindestlänge bzw.
30 mm Stauchung, ohne belegten harten Anschlag. Die No-stop-Peaks von 27,57
und 32,14 mm liegen nahe an bzw. knapp über diesem Schätzwert; sie bestätigen
oder widerlegen ihn nicht. Die axiale Kennlinie und der tatsächliche Weg
bleiben zu messen.

Die getrennte [Glaslasten-Messung](../experiments/conti-axial-glass.md) hat
`L0=100,7 mm` und fünf zugeordnete Massen von 316 bis 760 g bis 12,7 mm
Verkürzung. Ihr Screeningfit mit 1,057 mm Längen-RMSE wurde im Videosweep
nicht verwendet; dort blieb die ältere Federkennlinie aktiv. Nur der größere
Verkürzungsbereich ist in der Lastmessung noch offen. Die
[Warp-Entlastung](../experiments/conti-axial-warp.md) dokumentiert separat den
Constraint-Befund.

Ein separates policy-freies [Viermodul-Profil](../../robots/conti/experimental_profile.md)
ist jetzt nutzbar. Es setzt die Modelllänge verbindlich auf 100,0 mm je Modul
und 400,0 mm gesamt. Die Kennlinie `420 N/m`, 9-mm-Knie und `40·10⁶ N/m³`
bleibt bis 30 mm eine Annahme. Der formale Wert 383,04 N bei 30 mm ist
unbestätigt; er ist keine reale Lastprognose. Das Profil und die
Glaslasten-Rohmessung mit `L0=100,7 mm` sind getrennte Fälle. Kein Training
wird dadurch umgestellt.

## Erneut prüfen, wenn

- ein einzelnes Modul mit Winkel, Zugkraft und Verkürzung belastet und entlastet wurde;
- tatsächliche axiale Kraft-Verkürzungs-Kurven und ein möglicher mechanischer
  Anschlag vermessen sind;
- die 5-Modul-Fotopose in Weltkoordinaten relativ zur Basis vermessen ist und
  Selbstkontakt oder andere physische Abstützung berücksichtigt werden kann.

Bis dahin bleiben `model_generator.py`, versionierte Parameter, lokale Config
und Trainingspipeline unverändert. Kein Commit.
