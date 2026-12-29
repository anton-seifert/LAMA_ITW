# Issue #27 · Entscheidung zu modularem Conti-Training

## Entscheidung

Der modulare MuJoCo-Warp/Torch-Pfad bleibt opt-in und verwendet weiter die
vier Zugmotoren und die geprüfte Viermodul-Glasprofil-Mechanik. `segments`
ordnen serialisierte Module; sie führen keine neuen Verbinder oder Aktuatoren
ein. Der normale Conti-Runner und die fünfmodulige Parametrik bleiben
getrennt. Der Nutzer hat die frühere Fünfmodul-C2-Prüfung abgeschlossen;
dieses historische Ergebnis liegt außerhalb der Viermodul-Abnahme und wurde
nicht erneut untersucht.

Die CPU-MuJoCo-Referenz und der Warp-Batch-Backend müssen dieselbe erzeugte
MJCF und dieselben Profilkräfte je Physikschritt verwenden. Bei Dual-IMU darf
das zusätzliche Sensorpaar XML- und Sensordimension ändern; die mechanische
XML muss nach Entfernen genau dieses Paars bytegleich zum Single-IMU-Modell
sein. qpos/qvel/ctrl und vier Motoren bleiben unverändert. Die beobachteten
6 bzw. 12 Sensorwerte sind die TCP- bzw. TCP-plus-Boundary-Daten.

Nach dem 3200-Welten-CUDA-Graph-Smoke wurde ein vollständiger 10-Mio.-PPO-Lauf
auf CUDA ausgeführt. Er nutzte Seed 42, 1600 Welten, 25 Schritte pro Rollout
und 250 Updates. Derselbe gespeicherte Checkpoint wurde mit identischen
Starts, Zielzellen und eingefrorener Normalisierung auf CPU-MuJoCo und
Warp-CPU gegen alle acht Testzellen replayt. Beide Läufe werteten acht Fälle
mit 1.152 Schritten aus; die exakten Episodenfelder stimmten überein und alle
numerischen Replayabweichungen blieben innerhalb der vorab festgelegten
Grenzen (Details im [G-Bericht](../experiments/conti-vast-g.md)). Damit ist
die Replay-Parität für diese eine Konfiguration und diese beiden CPU-Backends
bestanden. Das ist keine Policy-Freigabe und schließt keinen Vergleich über
mehrere Seeds ein.

Die 10-Mio.-Zahl ist ein Transitionsbudget. Beim dokumentierten Lauf waren
1600 Welten × 25 Vectorsteps = 40 000 Übergänge je Update, also 250 Updates.
Die H-Graphrechnung mit 3200 Welten × 25 = 80 000 Übergängen und 125 Updates
bleibt eine separate Budgetvariante.

## Warum und wann erneut prüfen

Die H-Durchsatzmessung ist ein Software- und Physiksmoke ohne PPO-Optimierung.
Der G-Lauf misst PPO-Ausführung, aber nur mit einem Seed und acht gehaltenen
Testzellen. Die lokale GTX 980 Ti kann mit dem installierten Torch-Wheel kein
CUDA ausführen; Graph- und Trainingsmessungen stammen daher von einem Remote-
RTX-4090. Das belegt keine Policyverbesserung über mehrere Seeds, Robustheit,
Hardwaretauglichkeit oder Sim-to-real.

Die gemeinsame Trainingsschnittstelle wählt Policygerät, Physikbackend und
Physikgerät unabhängig; CPU und Warp nutzen denselben Torch-Rolloutvertrag.
Ein lokaler 100-ms-No-Policy-Replay eines gespeicherten Trainingsstarts
(Start 21) hatte auf beiden Backends dieselbe kontaktfreie Menge über 1.000
Physikschritte. Die größte Sensorabweichung betrug `1.10e-4` je
Physikschritt und `8.28e-5` an 10-ms-Policygrenzen. Der TCP driftete dabei
`0.477 mm`; Spitzengeschwindigkeiten waren `6.97` und `7.00 mm/s` auf CPU
und Warp, über der konfigurierten 4-mm/s-Settlinggrenze. Eine CPU-Prüfung
der 24 gespeicherten Trainingsstarts fand 14 Starts mit mindestens einem
Grenzverstoß in den folgenden 100 ms; keiner überschritt eine per-DOF-
Grenze. Bei Start 15 waren kontinuierlicher Verlauf, kalter Restore und
Restore mit `qacc_warmstart` identisch, sodass der Warmstart nicht die
Ursache ist. Eine 0.5-s-Ruhephase beseitigte den Verstoß bei diesem einzelnen
Start, ist aber keine ausreichende Evidenz für eine globale Änderung der
Bankkonfiguration. Die Reset-Abdeckung bleibt als separate Viermodul-
Einschränkung offen, ist nach der aktuellen Scopeentscheidung aber kein
Abnahmeblocker. Dieser Befund ändert die abgeschlossene Fünfmodul-Prüfung
nicht.

Erneut entscheiden, wenn eine neue Modulmechanik oder ein nicht passiv
abgeleiteter Sensorstart hinzukommt, wenn der Zieladapter zwischen Geräten
abweicht oder wenn ein Replayfehler auftritt. Neue mechanische Profile
benötigen erneut geprüfte Settlingstarts.

Details: [H-Experiment](../experiments/conti-modular-h.md) ·
[Issue-#27-Übergabe](../experiments/conti-vast-c-uebergabe.md) ·
[Issue #27](https://github.com/anton-seifert/LAMA_ITW/issues/27).
