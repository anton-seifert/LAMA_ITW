# Conti · Übergabe

**Wo läuft welches Issue?** [#29](https://github.com/anton-seifert/LAMA_ITW/issues/29) · `codex/issue-29-worktrees` ab `main` (`5e7ab6b`). Mit `python3 tools/worktrees.py` zuerst Zuordnung und Überschneidungen prüfen. [Ablauf](../README.md#paralleles-arbeiten). Die lokale Stable-Sicherung vom 29.12. enthält auch die Rewarddiagnose zu #25. Archiv und lokale Messdaten fehlen nach einem Pull. Die aktiven Features bleiben getrennt. Beim späteren Merge die Arbeitsregeln mit den jeweiligen Robotikverträgen abgleichen.

**Prüfung #29** · Vier Board-Tests bestanden. In der Python-Suite bestanden 160 von 167 Tests, fünf wurden übersprungen. Der CUDA-Fehler im Pipeline-Test entfiel beim CPU-Nachlauf. Der Arm-Test erwartet `max_control_torque_nm`, das [stress](../robots/conti/arm_check.py) auf `main` noch nicht liefert. Beim Abgleich der Modelloptimierung den vorhandenen Stand `3db4366` prüfen.

**Conti-Stand 29.12.2026 · Issue [#22](https://github.com/anton-seifert/LAMA_ITW/issues/22).** V3.5 ergänzt den splitfreien Workspace-Resolver um versionierte Raw-Messungen, Regridding, Replay und getrennte Mess-/Rotations-/Hüllenlayer.

Der Workspace-Resolver misst bei leerem Cache sieben V3.5-Spuren auf dem 0,2-N·m-Modell und leitet Raster aus dem eigenen Raw-Cache ab. Validation lädt `workspace_cells` und speichert Splits separat. Für den 10-mm-Workspace wurden alle 135.816 finalen Zellen disjunkt aufgeteilt (101.864 Training; je 8.488 fixed/random/extended/test). Workspace enthält keine Split- oder RL-Logik.

**Geprüft:** 47 fokussierte Workspace-/Hull-/Pipeline-/Viewer-/Validation-Tests; bitgenauer TCP/Control-Referenzvergleich; vollständiger disjunkter 135.816-Zellen-Split; beide Karten im Node-Lauf geprüft. Keine Trainings- oder Mechanics-Suiten.

**Nächster Schritt:** Review der getrennten Workspace- und Validation-Diffs. Keine Mechanics-Tests oder langen Trainingsläufe.

Details, Zahlen und Befehle: [V3.5-Experimentbericht](experiments/conti-workspace-v35.md). Lokale Karten und Integrationsdaten: `logs/conti/experiments/sweep-v3.5-workspace-pipeline-20261229/` (gitignored). Historische V2/V3/V3.1-Ergebnisse: [Workspace-Bericht](experiments/conti-workspace.md).
