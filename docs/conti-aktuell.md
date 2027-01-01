# Conti · Übergabe

**Repo-Stand 31.12.2026 · Basis für #32 `cdfe6f0`.** Der veröffentlichte
Workflow für [#29](https://github.com/anton-seifert/LAMA_ITW/issues/29) ist
enthalten. #27 läuft separat auf `codex/conti-vast-ai` im Checkout
`/home/ant/Coding/LAMA_ITW-vast27`.

## Issue #31 · Kalibrierter CPU-Sweep

Im Issue-Worktree `codex/issue-31-sweep-basisebene` reproduzieren die
isolierten Kaltläufe das direkte Raster und den V3.5-Workspace exakt.
Der Vierer erreicht 670 r-z-Zellen und 84.346 Workspace-Voxel in 428,095 s.
Der Fünfer erreicht 722 r-z-Zellen und 125.935 Workspace-Voxel in 623,805 s.
Je Modell sind alle 21 Pfade replay-verifiziert. Die Vollsuite meldet 272
bestandene Tests, 17 Skips und 133 bestandene Subtests. Nächster Schritt
ist die Abnahme des Fünfers durch den koordinierenden Chat.

[Versuchsnotiz](experiments/conti-constrained-sweep.md) ·
[Entscheidung](decisions/conti-constrained-sweep.md) ·
[Issue #31](https://github.com/anton-seifert/LAMA_ITW/issues/31)

## Aktuelles Arbeitspaket · Issue #32

Im Worktree `codex/issue-32-viermodul-axialprogression` enthält Feature-Commit
`3954dd1` den policy-freien Viewerpfad `four-local-axial`. Gemeldet sind 45
bestandene Tests und fünf optionale Warp-Skips. Die Teststellen sind
[experimental profile](../tests/test_conti_experimental_profile.py) und
[Viewer-Auswahl](../tests/test_conti_shortcuts.py). Der Live-Viewer wurde nach
der Implementierung nicht geöffnet. Frühere Inline-Viewerwerte und der nicht
gespeicherte Timinglauf sind in der
[Versuchsnotiz](experiments/conti-viermodul-axialprogression.md) getrennt
gekennzeichnet. Die [Entscheidung](decisions/conti-viermodul-axialprogression.md)
begrenzt die Aussage auf dieses Viewerprofil.

## Lokaler Worktree-Workflow (#29)

`tools/worktrees.py` zeigt Issue-Zuordnungen und mögliche Dateikonflikte
standardmäßig lesend an. Claims und Registrierungen bleiben lokal in
`lama-worktrees.json` unter dem gemeinsamen Git-Verzeichnis. Die Schritte für
Issue-Branches und dauerhafte Worktrees stehen in
[README · Paralleles Arbeiten](../README.md#paralleles-arbeiten); die
verbindlichen Agentenregeln stehen in [AGENTS.md](../AGENTS.md).

**Geprüft:** `tests/test_worktrees.py` sowie die Text- und HTML-Ausgabe der
Board-CLI bestanden. Andere Worktrees und Feature-Branches blieben unberührt.

## Aktives Conti-Arbeitspaket (#27)

Der optionale Viermodulpfad trennte Policy-/Optimizergerät und Physikbackend
bisher nicht vollständig. Die Integration ergänzt diese Auswahl und hält
CPU-MuJoCo und MuJoCo-Warp am gleichen Torch-Rollout-, Action-, Reward- und
Terminalvertrag.

Die abgeschlossene Fünfmodul-C2-Prüfung bleibt historische Referenz außerhalb
dieser Abnahme. C2 und `arm_reference` wurden in diesem Arbeitspaket nicht
untersucht, geändert oder erneut gemessen. Keine #23/#24-Validation und kein
500-Fall-Test wurden ausgeführt.

## Viermodulbefund

Der gespeicherte 10M-Checkpoint bestand den bereits vorhandenen Replayvergleich
über acht gehaltene Fälle zwischen CPU-MuJoCo und Warp-CPU (1.152 Aktionen,
exakte Episodenfelder, alle vorab festgelegten numerischen Grenzen bestanden).
Die aktuelle Ergänzung prüfte vier Modulsegmente, 100 µs Physik und 10 ms
Policyintervall. Über einen gespeicherten Trainingsstart und 100 ms lagen
CPU/Warp-Abweichungen in TCP bei höchstens `1.65e-7 m`; der Lauf blieb
kontaktfrei und misst keine Kontakttransition.

Ein CPU-Follow-up über die 24 gespeicherten Trainingsstarts fand in den
folgenden 100 ms bei 14 Starts mindestens einen TCP-Schritt über der
4 mm/s-Settlinggrenze; keine per-DOF-Grenze wurde überschritten. Eine
0.5-s-Ruhephase beseitigte den TCP-Verstoß für einen einzelnen Start, aber
das reicht nicht für eine globale Bankänderung. Der Viermodul-Resetbefund
bleibt als bekannte Einschränkung dokumentiert und ist kein Abnahmeblocker.
Physikparameter und Grenzwerte wurden nicht geändert; weitere
Reset-/Einschwingversuche gehören nicht zu dieser Abnahme.

## Prüfung und nächster Schritt

55 gezielte Viermodul-, Backend-, Trainer- und Launcher-Tests bestanden.
Die breite Regression führte 175 Tests aus: 170 bestanden, 5 übersprungen,
0 Fehler; 65 außerhalb des Scopes liegende Fälle wurden ausgelassen. Darunter
waren Fünfsegment-Modelltests, C2-/`arm_reference`-Prüfungen, Arm- und
arm_reference-bezogene Workspace-Tests sowie Tests der 500-Fall-Conti-
Pipeline. Die fünf Skips benötigen vier fehlende Sweep-/XML-Artefakte und
einmal `CONTINUM_REFERENCE_ROOT`.
Der lokale Torch-CUDA-Tensorlauf scheitert auf der GTX 980 Ti (`sm_52`), weil
das installierte Wheel erst `sm_70` unterstützt; es gab keinen neuen
CUDA-Trainingslauf oder Remote-Start. Der breite Log liegt ignoriert unter
`logs/conti/vast-issue27/review-full-suite-modular-four-module.log`.

Nach `924e4c4` blieb der gespeicherte 10M-Checkpoint unverändert
(`ae69552de31c3577bcf7fe959e6828a529785fbc782fe345b6c69506465f9ceb`). Der
aktuelle CPU-Pfad replayte alle acht gespeicherten internen Testfälle: 7/8
Erfolge, 1 Timeout und 0 Floor-Fehler. Der gezielte Warp-CPU-Vergleich auf
denselben ersten zwei Fällen hatte exakt gleiche
Episodenfelder, 2/2 Erfolge und bestand alle Replaytoleranzen. Die
Ergebnisse liegen lokal in
`logs/conti/vast-issue27/review-924e4c4-old-policy-2case-comparison.json`.

**Nächster Schritt** Bei Bedarf den Live-Viewer mit `model four-local-axial`
öffnen. #27 bleibt auf seinem bestehenden Branch. Die früheren
Viermodul-Reset- und Sweepbefunde sind durch Issue #32 nicht abgeschlossen.

[H-Experiment](experiments/conti-modular-h.md) ·
[H-Entscheidung](decisions/conti-modular.md) ·
[Issue #27](https://github.com/anton-seifert/LAMA_ITW/issues/27).
