# Conti · Übergabe

**Repo-Stand 29.12.2026 · lokales `main` mit integriertem Workflow für
[#29](https://github.com/anton-seifert/LAMA_ITW/issues/29).** Der Merge bleibt
lokal; es gab keinen Push. Der aktive Conti-Arbeitsstand zu
[#27](https://github.com/anton-seifert/LAMA_ITW/issues/27) liegt weiterhin auf
Branch `codex/conti-vast-ai` im Checkout `/home/ant/Coding/LAMA_ITW-vast27`.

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

**Nächster Schritt:** Astra prüft den lokalen #29-Merge und die aktualisierte
Übergabe. Der #27-Arbeitsstand bleibt auf seinem bestehenden Branch und wird
dort separat weitergeführt.

[H-Experiment](experiments/conti-modular-h.md) ·
[H-Entscheidung](decisions/conti-modular.md) ·
[Issue #27](https://github.com/anton-seifert/LAMA_ITW/issues/27).
