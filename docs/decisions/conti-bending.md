# 45° pro Modul als Soft Limit

24.12.2026 · [Issue #12](https://github.com/anton-seifert/LAMA_ITW/issues/12)

Das reale Modul hat bei 45° keinen gemessenen Anschlag. Im parametrischen
Modell bleiben die Biegeachsen daher frei. Der Reward bewertet den Winkel
zwischen den beiden lokalen Längsachsen jedes Moduls. Nur die Überschreitung
geht quadratisch in rad² ein. Gewicht 100 ist eine vorläufige Wahl.
Die nominale und die Spring-XML bleiben als separate Referenzen unverändert
bezüglich ihrer Biegegrenzen.

**Warum 5 µs und 0,60 mm axiale Margin pro Modul?** Nach Entfernen der
Biegeanschläge ergab die bisherige Einstellung (10 µs, 0,15 mm) bei abruptem
einseitigem Zug bis zu 39,32 µm numerische Verlängerung pro Element. Bei
schnellen Wechseln waren es 82,11 µm. Die bisherige Toleranz beträgt 10 µm.
Der kleinere Zeitschritt und die frühere Aktivierung des axialen Anschlags
halten die getesteten Lastfolgen innerhalb der Toleranz. Der Preis sind
2.000 Substeps pro Action und eine Referenzlänge von 497 statt 500 mm.
Die Gleichgewichtslänge eines einzelnen geraden Moduls unter 4,905 N bleibt
90 mm, gemessen ohne Schwerkraft.

## Reproduktion mit MuJoCo 3.4.0

```bash
python -m unittest discover -s tests -p test_conti_model_generator.py -v
python -m robots.conti.stress_test
python -m robots.conti.stress_test --torque 0.1 --seed 786321
```

Der Stresstest wechselt alle 10 ms das Sollmoment und prüft nach jedem
Physikschritt alle 25 axialen Koordinaten. Positive Werte bedeuten
Verlängerung gegenüber der Nennlänge. Die vier Seeds decken jeweils neun
Richtungswechsel und Entlastungen, 50 kontinuierlich gezogene Kommandos,
ein Nullkommando und 100 binäre Lastkombinationen ab.

| Obergrenze pro Motor | Seed | Höchster Slide-Wert |
| --- | ---: | ---: |
| 4,6 N·m | 786321 | −44,086 µm |
| 4,6 N·m | 1207 | −28,960 µm |
| 4,6 N·m | 13211 | −29,239 µm |
| 4,6 N·m | 2043789 | −0,771 µm |
| 0,1 N·m | 786321 | −119,748 µm |

Diese Prüfung gilt für die getesteten Sequenzen. Volllast kann die Kette
unrealistisch falten. Selbstkontakt fehlt und gegenläufige Biegungen innerhalb
eines Moduls können sich bei der Winkelmessung aufheben. Das reale
Betriebslimit und die Materialkennlinien bleiben zu messen.
