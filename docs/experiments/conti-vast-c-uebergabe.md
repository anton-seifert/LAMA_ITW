# Issue #27 · C1–C3-Übergabe: Axial-Guard und Warp-Vergleich

**Stand 29.12.2026 · Branch `codex/conti-vast-ai` · Worktree
`/home/ant/Coding/LAMA_ITW-vast27`.** Die C1-Offsetprüfung wurde ausgeführt;
der 1-µm-Offset verschiebt die spätere Cross-Backend-Abweichung nur. C2
bleibt wegen der unverändert festen Trajektoriengrenzen offen. C3 ist nur als
historische Diagnose aus dem Recovery-Snapshot bekannt. D ist nicht freigegeben.

## C1 · Axialen Startoffset lokal geprüft

Die sechs Profile liefen über 3000 Schritte beziehungsweise 0,3 s bei 100 µs
Physikschritt mit 1 µm zusätzlicher Kompression auf allen 15 Axial-Slides.
Der Offset bleibt in den Joint-Ranges; XML-Hash und Grenzwerte blieben gleich.
Die Active-Sets stimmen von Reset bis 20 ms überein. Das Ruheprofil weicht
erstmals bei 111 ms ab, vier Millisekunden vor dem größten Sensorfehler; Warp
hat dort zusätzlich `seg5_elem1_compression` aktiv. `unload` weicht bei
174,1 ms ab.

| Größe | Maximum | feste Grenze | Ergebnis |
| --- | ---: | ---: | --- |
| qpos | 4,9118e-7 | 1e-5 | bestanden |
| qvel | 0,0047593 m/s bei 176 ms | 1e-3 m/s | nicht bestanden |
| TCP-Position | 5,0947e-7 m | 1e-5 m | bestanden |
| Sensorwert | 67,1159 m/s² (`rest`, 115 ms) | 1e-3 | nicht bestanden |
| Segment-Biegung | 9,4662e-9 rad | 1e-4 rad | bestanden |
| Tendonlänge | 5,0947e-7 m | 1e-5 m | bestanden |
| Aktuatorkraft | 4,6215e-10 | 1e-4 | bestanden |

Der erste gesampelte qvel-Grenzübertritt liegt bei 118 ms. Der unmittelbare
Resetvergleich hat bei `accel.z` 4,0183e-6 m/s² gegenüber 1e-6; dieses eine
Reset-Signal wird nach der C2-Regel bei t=0 nur diagnostisch gewertet. Der
normale `RobotWorldEnv.reset(seed=613)` beruhigt sich nach 0,86 s, alle
Axial-Slides liegen 1,486–2,358 mm innerhalb des oberen Anschlags, und zwei
gleiche Seeds ergeben bitgleiche CPU-Resetzustände. Diese Resetbeobachtung
ersetzt den fehlgeschlagenen Cross-Backend-Trajektorienvergleich nicht.

## C2 · Festes Gate und lokale Diagnose

`conti-warp-trajectory --c2-diagnose` schreibt einen schema-versionierten
Rohbericht mit den bestehenden Trajektorien- und Resetgrenzen. Nur der
Cross-Backend-Wert `accel.z` beim Reset t=0 ist als Diagnose markiert. Alle
anderen Resetwerte, alle Sensorachsen nach dem ersten gesampelten
Physikschritt, Trajektorienwerte und der 100-Schritte-Reset-Replay bleiben im
Gate. Der Bericht hält Rohvergleichsstatus, Ausnahme und jeden Teilgate-Status
getrennt fest; Grenzen werden nicht angepasst.

Der lokale Lauf auf CPU mit 1-µm-Offset endet `tolerance_failed`: der
Reset-Restore und der 100-Schritte-Reset-Replay bestehen nach der festgelegten
Ausnahme; alle anderen Resetwerte liegen innerhalb der Grenzen. Die
Trajektorie scheitert an qvel (erster sampled breach 118 ms, Maximum
0,004759 m/s bei 176 ms) und Sensorwerten nach dem Reset (erster sampled
breach 17 ms, Maximum 67,1159 m/s² bei 115 ms). Der Reset-`accel.z`-Wert
4,0183e-6 m/s² bei t=0 ist separat protokolliert. Damit besteht weder C2 noch
eine C/D-Freigabe.

## C3 · Historische Diagnose aus Recovery

`LAMA_ITW-vast-recovery-20261229/docs/decisions/conti-vast.md` beschreibt
einen RTX-4080S-Durchsatzlauf mit Batches 1 bis 8192. Bei 8192 stehen dort
630.002 Welt-Schritte/s für Eager und 1.048.757 für CUDA Graph; OOM wurde nicht
berichtet. Der Status war `diagnostic_complete`, der Abnahme-Gate blieb
`acceptance_gate_passed=false`. Rohreport und Runner fehlen im aktiven Clone
und im Recovery-Snapshot. Die Zahlen sind deshalb historische, nicht erneut
verifizierte Diagnose und kein C3-Pass.

## Grenzen und nächste Prüfung

Der lokale G-Integrationssmoke nutzte Seeds 41/43, 32 PPO-Transitionen pro
Seed und Backend, MuJoCo CPU/Warp CPU für Training und Replay sowie einen
gemeinsamen Testfall je Replay. Vier von vier Paritätsvergleichen bestanden.
Die Runs protokollieren Revision `eab5a2a`, `code_dirty=true` und den
Quellbaum-Hash aus dem [G-Bericht](conti-vast-g.md). Der Smoke ist keine
Qualitäts-, CUDA- oder Kostenprüfung; ohne belegten Tarif bleiben die
Kostenfelder offen.

Der vorhandene Vast-Host ist gestoppt. Live-`rr`/Diagnostik ist daher nicht
verfügbar; es wurde keine Instanz neu gemietet. Es gab keine Änderung an XML,
Physik, Anschlägen oder Toleranzen. D bleibt blockiert, bis die spätere
Active-Set-Abweichung numerisch behandelt und C2 mit denselben festen Grenzen
erneut bestanden ist. A–H, G-Vergleich und offene Nachweise stehen in der
[Entscheidung](../decisions/conti-vast.md), im [C/D-Hauptbericht](conti-vast.md)
und im [G-Bericht](conti-vast-g.md).

Der aktuelle lokale Rohbericht liegt ignoriert unter
`logs/conti/vast-issue27/c2-diagnostic-cpu-1um-gate.json`; er fehlt nach einem
Pull. Reproduktion mit der isolierten Warp-Venv:

```bash
env PYTHONPATH=/home/ant/Coding/LAMA_ITW-vast27:/home/ant/Coding/LAMA_ITW/.venv/lib/python3.12/site-packages \
  CUDA_VISIBLE_DEVICES= /tmp/conti-issue27-warp-venv/bin/python \
  -m robots.conti.warp_trajectory --device cpu --c2-diagnose \
  --duration-s 0.3 --sample-every-steps 10 \
  --parameters robots/conti/arm_reference.json \
  --cache-dir /tmp/conti-issue27-c2-cache \
  --output logs/conti/vast-issue27/c2-diagnostic-cpu-1um-gate.json
```
