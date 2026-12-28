# Conti · Übergabe

**Stand 29.12.2026 · Zielbranch `codex/conti-workspace` · Issue [#22](https://github.com/anton-seifert/LAMA_ITW/issues/22).** V3.5 ergänzt den splitfreien Workspace-Resolver um versionierte Raw-Messungen, Regridding, Replay und getrennte Mess-/Rotations-/Hüllenlayer.

Der Workspace-Resolver misst bei leerem Cache sieben V3.5-Spuren auf dem 0,2-N·m-Modell und leitet Raster aus dem eigenen Raw-Cache ab. Validation lädt `workspace_cells` und speichert Splits separat. Für den 10-mm-Workspace wurden alle 135.816 finalen Zellen disjunkt aufgeteilt (101.864 Training; je 8.488 fixed/random/extended/test). Workspace enthält keine Split- oder RL-Logik.

**Geprüft:** 47 fokussierte Workspace-/Hull-/Pipeline-/Viewer-/Validation-Tests; bitgenauer TCP/Control-Referenzvergleich; vollständiger disjunkter 135.816-Zellen-Split; beide Karten im Node-Lauf geprüft. Keine Trainings- oder Mechanics-Suiten.

**Nächster Schritt:** Review der getrennten Workspace- und Validation-Diffs. Keine Mechanics-Tests oder langen Trainingsläufe.

Details, Zahlen und Befehle: [V3.5-Experimentbericht](experiments/conti-workspace-v35.md). Lokale Karten und Integrationsdaten: `logs/conti/experiments/sweep-v3.5-workspace-pipeline-20261229/` (gitignored). Historische V2/V3/V3.1-Ergebnisse: [Workspace-Bericht](experiments/conti-workspace.md).
