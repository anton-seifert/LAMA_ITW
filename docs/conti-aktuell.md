# Conti · Übergabe zu Issue #27

**Stand 29.12.2026 · Branch `codex/conti-vast-ai` · Worktree
`/home/ant/Coding/LAMA_ITW-vast27`.** C1 mit 1 µm verschiebt die
Cross-Backend-Abweichung nur. C2 scheitert weiter an qvel und Sensoren;
D bleibt blockiert.

Der vorhandene RTX-4090-Run mit 10M Transitionen ist lokal gesichert. Der
gespeicherte Gewinner wurde mit identischen Starts und Normalisierung auf
CPU-MuJoCo und Warp-CPU über alle acht gehaltenen Fälle geprüft. Beide
werteten acht Episoden und 1.152 Aktionen aus; alle Replayfelder bestanden
das feste CPU-Paritätsgate. Der Warp-CPU-Lauf dauerte rund 36 Minuten. Der
Host ist gestoppt; es gab keine neue Miete.

| Etappe | Stand |
| --- | --- |
| A | Lokaler/Remote-Smoke, Rücktransfer, Hashes und `dia 12` am Snapshot geprüft; Live-Diagnostik und Resume offen. |
| B | XML, Integrator und Solver geprüft; C-Trajektorie weicht numerisch ab. |
| C | 1-µm-Offset geprüft, nicht bestanden; C3 nur historische Diagnose. |
| D | CPU/Warp-Backends und Regressionen vorhanden; Abnahme wegen C2 offen. |
| E | Torch-Batchadapter, selektiver Reset und CPU/Warp-Vertrag getestet. |
| F | 10M-Custom-PPO und CPU-Replay, ein Seed; SB3-/PPO-Vergleich offen. Neue Runs erfassen Revision und Quellbaumhash. |
| G | 10M-Gewinner über alle acht Testfälle CPU-MuJoCo gegen Warp-CPU geprüft; Replay-Parität bestanden. Vergleichsrunner prüft Episodenzahlen. Mehrseed-Training und belegte Kosten offen; Plan für 20+20, Top 3/100 und 500 dokumentiert. |
| H | Optionaler Viermodul-/CUDA-Graph-Smoke; keine Policyfreigabe. |

**Tests:** gezielter Vergleich 5/5; voll 232 gesamt, 227 bestanden,
5 übersprungen (423,916 s), keine Fehler. Vier Skips benötigen fehlende
Sweep-/XML-Artefakte, einer `CONTINUM_REFERENCE_ROOT`. Log liegt lokal unter
`logs/conti/vast-issue27/review-full-suite-g4.log`.

**Nächster Schritt:** Astra prüft den lokalen Commit und die aktualisierte
Etappenbewertung; danach die C-Active-Set-Abweichung untersuchen. Kein Push
oder Merge.

[C1–C3](experiments/conti-vast-c-uebergabe.md) ·
[G](experiments/conti-vast-g.md) ·
[VAST-Entscheidung](decisions/conti-vast.md) ·
[Issue #27](https://github.com/anton-seifert/LAMA_ITW/issues/27).
