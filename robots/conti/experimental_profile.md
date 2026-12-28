# Viermoduliges Glaslasten-Profil (experimentell)

Dieses Profil ist ein policy-freier MuJoCo-Versuchspfad. Es ändert weder
Baseline-XML noch Trainingsprofil. Startpunkt ist
[`profiles/four_module_glass_trial.json`](profiles/four_module_glass_trial.json);
die Laufzeit und nicht der Trainer erzeugt das Modell.

## Festgelegte Annahmen

- Vier Module, jeweils exakt 100,0 mm unbelastete Modelllänge und 28 g;
  zusammen 400,0 mm. Das unterscheidet sich bewusst von der historischen
  Glaslasten-Rohmessung `L0=100,7 mm`; diese Rohmessung bleibt unverändert.
- Drei Elemente je Modul, 100 µs `implicitfast`, Schwerkraft −9,81 m/s² in z.
- Axial: nativer linearer Spring mit `K=420 N/m` je ganzem Modul plus
  symmetrischer kubischer Zusatz mit Knie 9 mm und `k3=40·10⁶ N/m³`. Beide
  axialen Stops sind im erzeugten MJCF ausgeschaltet. Die Progressive-Form ist
  eine vorläufige Annahme auch bis 30 mm Kompression.
- 70 mm ist nur die geschätzte minimale Modullänge und entspricht 30 mm
  Kompression. Die unbestätigte Formel liefert dort formal `383,04 N`; für
  diesen Bereich liegt kein Kraftmesspunkt vor. Das ist keine reale Last- oder
  Bauteilprognose.
- Biegung je Modul: `M(θ)=k∞·θ+(k0−k∞)·θ0·tanh(θ/θ0)`, mit
  `k0=0,47 N·m/rad`, `k∞=0,1661577606 N·m/rad`, `θ0=0,1245 rad` und
  Dämpfung `d=0,009 N·m·s/rad`. Die 45°-Marke ist eine weiche Rewardstrafe
  `−100·Σ max(θ_modul−45°,0)²` in rad² und ein Diagnoseflag. Das Modell
  begrenzt die Gelenke dort nicht und setzt keine künstliche Kraft.
- Motorbefehl je Kanal ist auf 0…0,2 N·m begrenzt; 4,6 N·m bleibt die getrennte
  Aktuatorgrenze.

Die vorläufigen Parameter `420 N/m`, 9-mm-Knie und `40·10⁶ N/m³` entsprechen
dem letzten [Glaslasten-Kandidaten](../../docs/experiments/conti-axial-glass.md).
Dessen RMSE von 1,057 mm gilt nur für die fünf Lastpunkte mit Roh-`L0=100,7
mm`; das hier getrennt festgelegte Profil nutzt exakt `L0=100,0 mm`. Der
Kandidat wird bis 30 mm nur als Annahme fortgeführt. Die 70-mm-Schätzung hat
kein zugeordnetes Gewicht. Die Axialkurve wurde nicht am Handvideo gefittet.

## Kraftpfad

Für Modul `m` ist `e_m = Σ(q_slide − qpos0)` über seine drei axialen Slides;
positives `e_m` ist Verlängerung, negatives `e_m` Kompression. Die gesamte
Rückstellkraft lautet

`F(e) = −420·e − 40·10⁶·sign(e)·max(|e|−0,009, 0)³ N`.

Der lineare Anteil und die Dämpfung bleiben native MuJoCo-Jointterme. Der
kubische Zusatz wird als gleiche generalisierte Kraft an jedes der drei Slides
des Moduls angelegt. Das verwendet die Modulsumme; bei ungleichmäßiger
Verkürzung unterscheidet sich die lokale Verteilung vom Einmodul-Glasversuch.

MuJoCo-Jointfedern sind hier linear. `generate_profile_xml()` enthält deshalb
die linearen Grundfedern und dokumentiert im `custom`-Block, dass die
Nichtlinearitäten über den Wrapper ergänzt werden. `step()` leert
`data.qfrc_applied`, legt den kubischen Axial- und degressiven Biegekorrekturterm
für genau einen Physikschritt an und ruft danach `mj_step` auf. Ein direktes
`mujoco.mj_step` überspringt die Zusatzterme; es gibt keine globale Callback-
Registrierung.

## Verwendung

```bash
source .venv/bin/activate
python -m robots.conti.experimental_profile \
  --duration-s 2 --initial-bend-deg 2 --control-nm 0 0 0 0 \
  --output /tmp/conti-four-module-free.json
```

Ein gleichmäßiger Zug von 0,01 N·m pro Motor lässt sich beispielsweise mit
`--control-nm 0.01 0.01 0.01 0.01` auslösen. Der Trace enthält Weltkoordinaten
der fünf Modulgrenzen, Modulverkürzung, Biegewinkel und 45°-Flags.

Python-API:

```python
from robots.conti.experimental_profile import make_model, step

model, data, profile = make_model()
step(model, data, profile, nstep=100, control=(0, 0, 0, 0))
```

Für nichtlineare MuJoCo- oder Cross-Backend-Schritte sind außerdem
`apply_profile_forces`, `axial_nonlinear_restoring_force` und
`bending_nonlinear_moment` öffentlich verfügbar. Diese Profil-API wird nicht
vom RL-Trainer verwendet.

Gezielte Regressionen:

```bash
python -m unittest discover -s tests -p 'test_conti_experimental_profile.py' -v
python -m unittest discover -s tests -p 'test_conti_model_generator.py' -v
```
