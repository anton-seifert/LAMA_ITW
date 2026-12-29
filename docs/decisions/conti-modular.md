# Issue #27 · Entscheidung zu modularem Conti-Training

## Entscheidung

Der modulare MuJoCo-Warp/Torch-Pfad bleibt opt-in und verwendet weiter die
vier Zugmotoren und die geprüfte Viermodul-Glasprofil-Mechanik. `segments`
ordnen serialisierte Module; sie führen keine neuen Verbinder oder Aktuatoren
ein. Der normale Conti-Runner, die fünfmodulige Parametrik und das strenge
C2-Gate bleiben getrennt.

Die CPU-MuJoCo-Referenz und der Warp-Batch-Backend müssen dieselbe erzeugte
MJCF und dieselben Profilkräfte je Physikschritt verwenden. Bei Dual-IMU darf
das zusätzliche Sensorpaar XML- und Sensordimension ändern; die mechanische
XML muss nach Entfernen genau dieses Paars bytegleich zum Single-IMU-Modell
sein. qpos/qvel/ctrl und vier Motoren bleiben unverändert. Die beobachteten
6 bzw. 12 Sensorwerte sind die TCP- bzw. TCP-plus-Boundary-Daten.

Der 3200-Welten-CUDA-Graph-Smoke rechtfertigt den nächsten Schritt mit dem
gemessenen Start-/Zieladapter. Er ist kein Training und keine Freigabe für
Policyqualität. Ein 10-Mio.-PPO-Lauf beginnt erst, wenn der Adapter auf CUDA
dieselben Reset-, Reward-, Done- und Sensorverträge wie der CPU-Pfad hält und
ein kurzer End-to-End-PPO-Smoke einschließlich Checkpoint-Replay besteht.
Der 10-Mio.-Wert bleibt ein Transitionsbudget; 3200 Welten × 25 Vectorsteps
ergeben rechnerisch 80 000 Übergänge je Update, also 125 Updates.

## Warum und wann erneut prüfen

Der gemessene Warp-Durchsatz ist ein Software- und Physiksmoke ohne PPO-
Optimierung. Die lokale GTX 980 Ti kann mit dem installierten Torch-Wheel kein
CUDA ausführen; für die Graphmessung wurde daher ein Remote-RTX-4090 verwendet.
Die CPU-Contracttests bestanden, und die Remote-Graphläufe erzeugten endliche
Sensoren. Das belegt weder eine bessere Policy noch Robustheit, Benchmark-
Speedup des vollständigen PPO-Laufs, Hardwaretauglichkeit oder Sim-to-real.

Erneut entscheiden, wenn eine neue Modulmechanik oder ein nicht passiv
abgeleiteter Sensorstart hinzukommt, wenn der gemessene-Zieladapter beim
CUDA-Reset vom CPU-Vertrag abweicht oder wenn der 10-Mio.-Run/Replay Fehler
zeigt. Neue mechanische Profile benötigen erneut geprüfte Settlingstarts.
Die frühere C/D-Constraint-Abweichung wird durch H nicht aufgehoben.

Details: [H-Experiment](../experiments/conti-modular-h.md) ·
[Issue-#27-Übergabe](../experiments/conti-vast-c-uebergabe.md) ·
[Issue #27](https://github.com/anton-seifert/LAMA_ITW/issues/27).
