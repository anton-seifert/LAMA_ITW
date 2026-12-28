# Issue #27 · Axialanschläge im MuJoCo-Warp-CPU-Vergleich

[Issue #27](https://github.com/anton-seifert/LAMA_ITW/issues/27) fragte, ob die Abweichung zwischen MuJoCo CPU und MuJoCo-Warp CPU aus dem Kompressions- oder Extensionsanschlag kommt. In diesem isolierten Nullmomentvergleich liegt der relevante Unterschied an der extensionsseitigen Aktivierungsmarge.

## Messaufbau

Am 28.12.2026 wurden drei Varianten desselben generierten Modells je 0,3 s simuliert: Baseline, alle Axiallimits aus, und nur der Extensionsanschlag aus. Der Motorbefehl blieb auf allen vier Motoren bei 0 Nm; Gravitation blieb aktiv. Das Modell hat vier physische Module mit je drei Elementen, `k_Biegung = 0,2143 Nm/rad` pro Modul und `dt = 100 µs`.

Die übrigen Segmentwerte kamen aus den Referenzvorgaben von `RobotParameters`: Länge 0,1 m und Masse 0,028 kg pro Modul, axiale Steifigkeit 490,5 N/m, Biege-Dämpfung 0,01 N·m·s/rad, Axial-Dämpfung 5 N·s/m, Kompressionsweg 0,02 m pro Modul, gesamter Axial-Guard 0,6 mm pro Modul und Gravitation −9,81 m/s² in z. Der Guard teilt sich auf drei Elemente auf, also 0,2 mm je Slide; der Startwert jedes axialen `qpos` liegt bei −0,2 mm. Der Baseline-XML-Hash dieses Vergleichs lautet `d018680edbba42d0c0b2f279c1dd089e0513fa36c7b2a1cb10cf4d6ed26d764e`.

Getestet wurde mit MuJoCo 3.4.0, MuJoCo-Warp 3.5.0 und Warp 1.11.0 auf CPU. Die Zustände und aktiven Axial-Constraint-Zeilen wurden bei Schritt 0 und danach alle 10 Physikschritte (1 ms) verglichen; simuliert wurden trotzdem alle 3.000 Schritte.

## Ergebnisse

| Variante | max. Δ qpos (m/rad) | max. Δ qvel (m/s, rad/s) | max. Δ `accel.z` (m/s²) | erster gesampelter Active-Set-Unterschied |
| --- | ---: | ---: | ---: | --- |
| Baseline | 4,8628e−7 | 4,5149e−3 | 53,3384 | 31 ms: MuJoCo 3, Warp 2 Zeilen |
| Alle Axiallimits aus | 5,5217e−10 | 4,0662e−8 | 4,5217e−6 | keiner |
| Nur Extensionsanschlag aus | 5,5217e−10 | 4,0662e−8 | 4,5217e−6 | keiner |

Der maximal abweichende Sensorkanal war **`accel.z`**, Index 2 im `sensordata`-Array. Die 53,3384 m/s² gelten für diesen Kanal bei 225 ms; es ist keine pauschale Abweichung über gemischte Sensorarten.

Beim ersten gesampelten Active-Set-Unterschied bei 31 ms hatte MuJoCo extensionsseitige Limitzeilen für `seg4_elem1_compression`, `seg4_elem2_compression` und `seg4_elem3_compression`. Warp hatte Zeilen für `seg4_elem2_compression` und `seg4_elem3_compression`. Das Abschalten nur der Extensionsseite beseitigte die beobachtete Abweichung ebenso wie das Abschalten aller Axiallimits. Der Kompressionsanschlag erklärt sie in diesem Lauf nicht.

Für „alle Axiallimits aus“ wurden die zwölf Slide-Joints auf `jnt_limited = false` gesetzt. Für „nur Extensionsanschlag aus“ blieb die untere Grenze unverändert; die obere `qpos`-Grenze wurde von 0 auf +0,1 m verschoben. Die physischen Anschlagkoordinaten wurden nicht erreicht. Das kleinste Axial-`qpos` war −0,000872 m bei einer unteren Grenze von −0,006667 m; das größte war etwa −0,000200 m bei der oberen Grenze 0 m. Der Befund betrifft daher die Constraint-Aktivierungsmarge nahe der Extensionsseite, nicht einen gemessenen Kontakt mit dem physischen Anschlag.

## Nachtrag · Zug und Entlastung

Am gleichen gemeinsamen Startzustand folgten 1.000 Schritte mit `0,010 N·m` pro Motor (0,1 s), danach 3.000 Schritte mit 0 N·m (0,3 s). Bei `gear = −100` entspricht der Motorbefehl nominal 1 N Seilzug je Motor. Verglichen wurden die normale obere Slide-Grenze `qpos = 0` und eine auf `qpos = +0,1 m` verschobene obere Grenze. Die untere Kompressionsgrenze blieb in beiden Fällen bei −0,006667 m; Feder- und Dämpfungsparameter blieben gleich.

| Obere Grenze | Δ `accel.z` am Lastende, 100 ms (m/s²) | Δ nach erstem Nullschritt, 100,1 ms (m/s²) | max. Δ während Entlastung (m/s², absolute Zeit) | max. Slide-Ausfedern ab Lastende (mm) | max. Modullängen-Zunahme ab Lastende (mm) | höchstes axiales `qpos` (mm) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| normal, 0 m | 4,4701e−5 | 1,85895e−4 | 64,7900 bei 218 ms (118 ms nach Lastende) | 3,2309 | 9,5147 | −0,1459 |
| entfernt, +0,1 m | 4,4701e−5 | 1,85895e−4 | 1,85895e−4 bei 100,1 ms | 4,2004 | 12,5005 | +0,8419 |

Die Ausfedern-Werte sind Zunahmen gegenüber `qpos` beim Ende der Last, nicht gegenüber dem XML-Start. Das Maximum pro Slide und pro Modul wurde bei jedem Physikschritt erfasst: bei normaler Grenze in Schritt 1347 (34,7 ms nach Lastende), bei entfernter Grenze in Schritt 1571 (57,1 ms nach Lastende). `accel.z` und Constraint-Zeilen wurden bei 1-ms-Abständen erfasst, zusätzlich an Schritt 1000 (letzter Lastschritt) und 1001 (erster Nullschritt). `accel.z` blieb der Sensor-Kanal; die Werte sind keine gemischte `sensordata`-Metrik.

Mit normaler Grenze blieb das höchste `qpos` bei −0,1459 mm; `qpos = 0` wurde nicht erreicht. Trotzdem erschienen im Entlastungsabschnitt ab dem ersten gesampelten Unterschied bei 197 ms (97 ms nach Lastende) extensionsseitige Limitzeilen: MuJoCo hatte `seg4_elem2_compression` und `seg4_elem3_compression`, Warp nur `seg4_elem3_compression`. Beide Backends erreichten im Entlastungsabschnitt jeweils bis zu neun aktive extensionsseitige Axialzeilen; es gab keine aktiven Kompressionszeilen. Das passt zur extensionsseitigen Aktivierungsmarge von 0,2 mm je Slide.

Mit der oberen Grenze bei +0,1 m gab es in den Samples keine aktiven Axiallimitzeilen und keinen Active-Set-Unterschied. Die Feder ließ die Slides bis `qpos = +0,8419 mm` über die ursprüngliche Extensionsgrenze hinauslaufen. Das maximale `accel.z`-Delta während Entlastung blieb bei 0,000186 m/s². In beiden Varianten blieb der Kompressionsanschlag unberührt: kleinstes `qpos` war −3,406 mm bei Lastende gegenüber −6,667 mm Anschlag.

Der Unterschied nach Lastende liegt damit weiterhin auf der Extensionsseite: Bei normaler Grenze setzt nahe der Guard-Marge ein backend-verschiedener Active Set ein und die `accel.z`-Abweichung wächst; ohne nahe Extensionsgrenze federt das Modell über `qpos = 0` hinaus und die CPU-Trajektorien bleiben in diesem Lauf eng beieinander.

Reproduktion des Zug-/Entlastungsprofils:

```bash
PYTHONPATH="$PWD" /tmp/conti-mjwarp-venv/bin/python -u docs/experiments/conti-axial-warp-release.py
```

Das Begleitskript [conti-axial-warp-release.py](conti-axial-warp-release.py) schreibt `/tmp/issue27_axial_release_probe.json`. Es verwendet denselben über `PYTHONPATH` gewählten Checkout und lädt die gemeinsamen Modell- und Constraint-Helfer aus [conti-axial-warp.py](conti-axial-warp.py).

## Reproduktion

Vom Repo-Hauptverzeichnis aus mit der isolierten Warp-Venv:

```bash
PYTHONPATH="$PWD" /tmp/conti-mjwarp-venv/bin/python -u docs/experiments/conti-axial-warp.py
```

Das Skript schreibt den vollständigen JSON-Bericht nach `/tmp/issue27_axial_guard_probe.json` und gibt ihn auf stdout aus. Es nutzt das `robots.conti.model_generator`-Modul des über `PYTHONPATH` gesetzten Checkouts; der Worktree-Pfad ist nicht im Skript fest eingetragen.

## Grenzen der Aussage

Beide Messungen sind lokale CPU-Vergleiche ab gemeinsamem XML-Start mit aktivierter Gravitation; sie enthalten kein reguläres `RobotWorldEnv.reset()`-Settling und keine CUDA-Trajektorie. Der Zug-/Entlastungslauf prüft genau ein symmetrisches Profil mit 1 N je Seil. Sensor- und Constraint-Zeitpunkte haben 1-ms-Sampleauflösung; ein Ereignis zwischen Samples kann früher begonnen haben. Die Axial-qpos-Peaks im Entlastungslauf wurden dagegen pro 100-µs-Physikschritt erfasst. Der Befund gilt für diese Startzustände und Eingaben, nicht automatisch für andere Lastprofile oder den gesamten Warp-Cross-Backend-Vergleich.

Begleitdatei: [conti-axial-warp.py](conti-axial-warp.py).
