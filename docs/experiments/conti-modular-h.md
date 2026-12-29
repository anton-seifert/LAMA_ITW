# Issue #27 · H: Modulares Conti-Backend und CUDA Graph

**Stand 29.12.2026 ·** Branch `codex/conti-vast-ai` bei `9357f90`. Die hier
beschriebenen H-Graphmessungen stammen aus einem geprüften Bundle von
`d659a9f`; der aktuelle Branch generalisiert den modularen Trainer weiter.
H ist ein optionaler Viermodulpfad. Er ersetzt weder den Standardrunner noch
die fünfmodulige Parametrik und löst die frühere Cross-Backend-Abweichung in
C/D nicht.

## Modell und Vertrag

Ausgangspunkt ist `robots/conti/profiles/four_module_glass_trial.json` aus
`origin/main`. Das Modell hat vier Module mit je drei Elementen, `nq=36`,
`nv=36`, `nu=4`, `dt=100 µs` und ein 10-ms-Policyintervall mit 100
Physikschritten. Die vorhandenen vier Tendonmotoren bleiben die einzige
Actuation. Die generierte XML stimmt mit
`robots/conti/experimental_profile.py` überein (SHA-256
`53461ea7392af286c256b4b8cd339beddb7ea5ca7f74e29b8771e950969f0f7e`).
Motor-Control liegt bei `[0, 0.2] N·m`; die MJCF-Kraftgrenze ist 4.6 N·m.

`robots/conti/modular_profile.py` unterstützt globale Parameter und
modulweise JSON-Overrides für Länge, Masse, Diskretisierung, Axial- und
Biegesteifigkeit sowie Dämpfung. Segmentgruppen legen nur die Reihenfolge
serieller Module fest. `warp_backend_contract.py` stellt CPU-MuJoCo und
batched MuJoCo-Warp bereit. Beide nutzen dieselbe erzeugte XML und dieselben
nichtlinearen Profilkräfte; Warp aktualisiert Kräfte bei jedem Physikschritt.
Der Torch-Pfad liefert geräte-residente Zustands- und Sensorsichten. Ein
selektiver Reset setzt qpos, qvel, ctrl, Zeit, `qacc_warmstart` und
`qfrc_applied` zurück und aktualisiert Sensoren danach einmal.

`imu_boundary=2` fügt an einer inneren Modulgrenze ein Accelerometer und Gyro
hinzu. Das ändert die XML- und Sensorabmessung, nicht `nq`, `nv` oder `nu`:
Single IMU hat 6 Sensorwerte, Dual IMU 12. Der Profiltest entfernt das
optionale Sensorpaar und vergleicht die verbleibende XML bytegleich mit dem
Single-IMU-Modell.

## Lokale Prüfungen

Mit dem isolierten CPU-Warp-Paketpfad und Hauptvenv-Paketen bestanden:

| Prüfung | Ergebnis | Umfang |
| --- | ---: | --- |
| `test_conti_modular_backend.py` | 3/3 | XML-Identität, Dual-IMU-Override, invalidierte Grenzen, maskierter Reset, Sensor-/Biege-Sichten |
| `test_conti_warp_backend_contract.py` | 2/2 | CPU/Warp Kräfte, Sensoren, Zustände, selektiver Reset und Eingabevalidierung |

Der erste CPU-Warp-Lauf brauchte 76.2 s für die JIT-Erstkompilierung; mit
warmem Cache dauerte der Contracttest 5.2 s. Die Tests belegen keine CUDA-
Leistung. Auf dem lokalen GTX 980 Ti kann die installierte Torch-Version kein
CUDA verwenden; die CUDA-Messung unten stammt vom Remotehost.

## Remote-Smoke und Timing

Remotehost: RTX 4090, 24 564 MiB; Python 3.11.14, MuJoCo 3.4.0,
MuJoCo-Warp 3.5.0, Warp 1.11.0, PyTorch 2.9.1+cu128, NVIDIA-Treiber
595.112.13. Die Dual-IMU- und Skalierungsläufe verwendeten ein geprüftes
Quellbundle aus `d659a9f` (SHA-256
`6480e614d71f4fc8a04f94f1357bb0c8543cb42e92bca8c539919c0be9ea4afd`).

| Welten | IMU | Ergebnis | Zeit / Durchsatz | NVML-Spitzenbelegung |
| ---: | --- | --- | --- | ---: |
| 2 | Single | CUDA Graph erfasst; `qpos (2,36)`, `sensordata (2,6)`, Werte finite | Erstkompilierung etwa 2 min; kein belastbares Durchsatzmittel | nicht protokolliert |
| 3200 | Dual, Grenze 2 | CUDA Graph erfasst; `qpos (3200,36)`, `sensordata (3200,12)`, Biegewinkel `(3200,4,2)`, Werte finite | Init 82.10 s; Capture 4.80 s; 10 Launches 3.695 s = 369.5 ms/Control; 8 659 Welt-Control-Übergänge/s; 865 923 Physikschritte/s | 10 504 / 24 564 MiB |

Die PyTorch-Allocatoranzeige lag bei 1.01 MiB allocated / 2.0 MiB reserved,
weil MuJoCo-Warp den Großteil des Gerätespeichers besitzt. Für die Belegung
wird deshalb NVML berichtet. Die gemessene Rate ist nur Physik- und Sensor-
Durchsatz; sie enthält keinen PPO-Update-Nachweis. Bei 3200 Welten und 25
Controlschritten pro Rollout wären es 80 000 Übergänge pro Update und 125
Updates für 10 Mio. Übergänge. Das ist eine Budgetrechnung, kein absolviertes
Training. Die PPO-Messung mit 1600 Welten steht separat im
[G-Bericht](conti-vast-g.md). Sie ist keine isolierte Graph- oder
Physikmessung und ersetzt deren Init-, Capture- und Speicherdaten nicht.

## Reproduktion

Das Remote-Smoke ruft das Backend direkt auf, ohne PPO-Update:

```python
import torch
from robots.conti.warp_backend_contract import create_modular_backends

_, backend = create_modular_backends(
    "robots/conti/profiles/four_module_glass_trial.json",
    worlds=3200,
    warp_device="cuda:0",
    cuda_graph=True,
    imu_boundary=2,
)
controls = torch.zeros((3200, 4), dtype=torch.float32, device="cuda:0")
state = backend.step_policy_torch(controls)
torch.cuda.synchronize()
```

Für die Messung wurden Init und Graph-Capture getrennt vom zehnfachen
Control-Launch-Timing erfasst. Vor einem 10-Mio.-PPO-Lauf muss zusätzlich der
Torch-Vectoradapter mit gemessenen Start-/Zielzellen, episodischen Resets und
Reward-/Done-Tensoren geprüft werden. Keine Aussage über Policyqualität,
Robustheit oder Sim-to-real.

Die Remote-Ressourcen und das Timerprotokoll bleiben im ignorierten
`logs/conti/vast-issue27/`; sie sind nicht Teil dieses Pulls. Siehe auch die
[Entscheidung H](../decisions/conti-modular.md), den
[Issue-#27-Status](conti-vast-c-uebergabe.md) und
[Issue #27](https://github.com/anton-seifert/LAMA_ITW/issues/27).
