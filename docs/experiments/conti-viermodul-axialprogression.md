# [Issue #32](https://github.com/anton-seifert/LAMA_ITW/issues/32) · Viermodulmodell mit lokaler Axialprogression

31.12.2026 · policy-freies Viewerprofil · keine Trainingsänderung

## Fragestellung und Modell

Issue #32 stellt ein reproduzierbar auswählbares Viermodulmodell bereit. Beim
gemeinsamen Zug kann die axiale Verkürzung auf ein Teilelement konzentriert
sein. Das neue Viewerprofil gibt jedem Slide dafür einen eigenen kubischen
Zusatz ab 3 mm. Der ursprüngliche Viermodul-Glasprofilpfad bleibt erhalten.
Der Befund grenzt an die getrennten Diagnosen zu asymmetrischen Starts in
[#28](https://github.com/anton-seifert/LAMA_ITW/issues/28) und zum
Sweep-Untertritt in
[#31](https://github.com/anton-seifert/LAMA_ITW/issues/31). Der neue Befund
ersetzt ihre Prüfungen nicht.

| Größe | Wert |
| --- | ---: |
| Module / Länge | 4 × 100 mm = 400 mm |
| Teilelemente | 3 je Modul |
| Physik / Viewer-Sync | 100 µs, `implicitfast` / 10 ms |
| Biegesteifigkeit, Basis nach Spitze | 0,8307888029 / 0,7105258686 / 0,5902629343 / 0,47 N·m/rad je Modul |
| Biegedämpfung | 0,009 N·m·s/rad je Modul |
| Axiale lineare Steifigkeit | 420 N/m je Modul, 1260 N/m je Slide |
| Axiale Dämpfung | 5 N·s/m je Modul |
| Kubischer Zusatz | 1,08·10⁹ N/m³ je Slide ab ±3 mm |

Die absolute Größe des zusätzlichen Rückstellkraftanteils je Slide mit
Verschiebung `x` ist

`1,08·10⁹ · max(|x| − 0,003 m, 0)³ N`.

Bei gleichmäßiger Kompression `y` pro Modul ist die resultierende Kennlinie
für jede Verkürzung genau `420·y + 40·10⁶·max(y−0,009, 0)³ N`. Die 9 mm sind
die Knickschwelle, an der der kubische Zusatz beginnt. Bei ungleichmäßiger
Verkürzung bleibt der Zusatz lokal am betroffenen Slide. Für insgesamt 12 mm
Modulverkürzung ergibt die
gleichmäßige Verteilung `4/4/4 mm` je Slide 1,08 N kubischen Zusatz pro Slide.
Die Verteilung `1/10/1 mm` ergibt `0/370,44/0 N`. Die Vorzeichen sind bei
Verkürzung und Verlängerung entgegengesetzt.

Das Modell beginnt bei Nullsteuerung. Der Viewer-Steuerbereich ist
`0…0,2 N·m` je Motor. Die getrennte physische Aktuatorgrenze wird dadurch
nicht geändert. Der kubische Zusatz wird pro 100-µs-Schritt vom
Viewer-Schritthelfer aufgebracht. Ein direktes `mujoco.mj_step` ohne diesen
Helfer bildet das Profil nicht ab.

## Viewer-Aufruf und headless-Prüfung

Nach dem normalen Editable-Install aus dem [Schnelleinstieg](../../README.md#schneller-einstieg)
die Befehle im Repo-Root ausführen.

```bash
source .venv/bin/activate
model -l
model four-local-axial
```

Alternativ `model` ausführen und die Nummer des Listeneintrags
`four-local-axial` wählen. `model -l` listet ohne Viewer. Für den direkten
Aufruf braucht MuJoCo eine grafische Anzeige. Rechts im Viewer liegen die
Motorsteuerungen.

Diese Befehle führen die gezielten Mechanik- und Menütests ohne Live-GUI aus.

```bash
python -m unittest discover -s tests -p 'test_conti_experimental_profile.py' -v
python -m unittest discover -s tests -p 'test_conti_shortcuts.py' -v
```

Die erste Datei prüft unter anderem die lokale, symmetrische Kraftverteilung
und einen Kontroll-/Lastwechsel-/Entlastungsverlauf gegen eine Inline-Referenz.
Die zweite prüft Schlüssel, Listenposition und passive Viewer-Initialisierung
mit einem Mock. Laut Übergabe aus der Umsetzung bestanden 45 Tests.
Fünf optionale Warp-Tests wurden übersprungen. Für den Lastwechselvergleich wurden
`qpos` innerhalb `1e−12` und `qvel` innerhalb `1e−10` der Inline-Referenz
gehalten. Laut Umsetzung blieben Legacy-XML und Snapshots gegenüber
`cdfe6f0` identisch. Der Live-Viewer wurde nach der Implementierung nicht
geöffnet.

## Früherer Inline-Viewer-Test

Eine frühere, im Chat ausgeführte Inline-Sequenz nutzte eine deterministische
Y-Störung von 0,5°, danach eine 50-ms-Rampe auf `0,12 N·m` auf allen vier
Motoren und anschließend 250 ms Halten bei diesem Wert. In der dort notierten
Vergleichsreihenfolge sank der maximale Slide-Hub
von 8,66 auf 7,48 mm. Die TCP-Endhöhe sank von 323,81 auf 323,46 mm. Es gab
keine MuJoCo-Warnung. Das Inline-Skript wurde nicht gespeichert. Diese Zahlen
sind deshalb kein eigenständig reproduzierbares Regressionsergebnis.

Bei manuellen Viewer-Versuchen wurde kein sichtbares Aufrollen beobachtet.
Der TCP kann dabei ober- oder unterhalb der Basisebene liegen. Das war für
diese Betrachtung akzeptiert. Daraus folgt keine allgemeine Stabilitäts- oder
Hardwareaussage.

## Synthetischer Timingvergleich

Ein separater, nicht gespeicherter CPU-Lauf verglich den nativen linearen
Anteil mit kubischem Zusatz gegen eine vollständig in Python berechnete
Feder. MuJoCo 3.4.0 lief auf einem Ryzen 5 1600 mit 100-µs-Physik. Nach
Warm-up wurden zehn Läufe je Variante mit je 12.000 Schritten abwechselnd
ausgeführt. Das Profil rampte alle Motoren auf `0,12 N·m` und wechselte dann
auf `0,12/0,08/0,105/0,07 N·m`.

| Variante | Median je Lauf | Spannweite |
| --- | ---: | ---: |
| Native lineare Feder + kubischer Zusatz | 690,2 ms | 477,4–755,5 ms |
| Vollständig kombinierte Python-Feder | 694,5 ms | 495,2–779,0 ms |

Die maximale TCP-Abweichung zwischen den Varianten betrug `3,4·10⁻¹³ mm`.
Beide liefen warnungsfrei. Das Messskript und Rohdaten wurden nicht
aufbewahrt. Der Lauf ist eine vorläufige Einmalmessung, keine reproduzierbare
Benchmark-Referenz und keine allgemeine Aussage über Laufzeit oder
Modellqualität.

## Grenzen

Die Kraftprüfung bestätigt die implementierte Kennlinie, nicht ihre
physikalische Kalibrierung. Es gibt keine Messung lokaler Kräfte im echten
Glasprofil, keinen neuen Hardwareversuch und keine neue Aussage zur
Reset-Stabilität. Die frühere manuelle Viewer-Beobachtung, die synthetischen
Timingwerte und die gemeldeten Unit-Tests sind drei getrennte Evidenzarten.

Der Code steht in [experimental_profile.py](../../robots/conti/experimental_profile.py)
und [view.py](../../robots/conti/view.py). Zugehörige
[Entscheidung](../decisions/conti-viermodul-axialprogression.md).
