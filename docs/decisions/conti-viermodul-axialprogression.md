# [Issue #32](https://github.com/anton-seifert/LAMA_ITW/issues/32) · Viewerprofil mit lokaler Axialprogression

31.12.2026 · Entscheidung zur
[Versuchsnotiz](../experiments/conti-viermodul-axialprogression.md)

## Entscheidung

Das Viermodulmodell mit lokaler Axialprogression wird als eigener, policy-freier
Viewerpfad `four-local-axial` angeboten. Die Axialkennlinie besteht aus einer
nativen linearen Feder mit 420 N/m je Modul und einem zusätzlichen kubischen
Anteil je Slide ab ±3 mm. Bei gleichmäßiger Verkürzung stimmt die resultierende
Kraft für jede Verkürzung mit der 40·10⁶-N/m³-Modulkennlinie überein. Das
Modulknie bei 9 mm entspricht der Knieschwelle bei 3 mm je Slide. Bei
konzentrierter Verkürzung wird nur das betroffene Teilelement progressiver.

Die Variante bleibt vom bestehenden Glasprofil, dessen Checkpoints und der
Trainingsmechanik getrennt. Sie wird direkt mit `model four-local-axial` oder
über den gleichnamigen Eintrag am Ende von `model -l` geöffnet. Die
[Viewer-Anleitung](../../README.md#schneller-einstieg) dokumentiert die
Auswahl und die rechten Motorsteuerungen.

## Begründung und Reichweite

Die lokale Federform bildet die Fragestellung von #32 direkt ab, und der
headless-Test vergleicht den angepassten Verlauf mit einer Inline-Referenz.
Die im Chat gemeldeten 45 bestandenen Tests und fünf optionalen Warp-Skips
unterstützen die Implementierungsprüfung. Die Live-GUI wurde nach der
Änderung nicht geöffnet. Laut Umsetzung blieben Legacy-XML und Snapshots zu
`cdfe6f0` identisch. Frühere Inline-Viewer-Beobachtungen und ein nicht
archivierter Timingvergleich sind in der Versuchsnotiz ausdrücklich als
vorläufig bzw. nicht reproduzierbar markiert.

Das Profil ist weder physisch kalibriert noch ein allgemeiner
Stabilitätsnachweis. Die Ergebnisse zu asymmetrischen Starts (#28) und zum
Viersegment-Sweep (#31) bleiben eigene Fragestellungen. Die Änderung erlaubt
keine Schlussfolgerung zur Hardwaretauglichkeit und ändert keinen
Checkpoint.

## Erneut prüfen, wenn

- Kraft und Verkürzung an einzelnen Slides gleichmäßig und konzentriert
  gemessen wurden.
- ein Live-Viewer-Lauf konkreten Änderungsbedarf zeigt.
- das Modell für Training oder Sim-to-Real verwendet werden soll. Dafür sind
  zuerst eine eigene Verhaltensprüfung und kalibrierte Mechanikparameter nötig.
