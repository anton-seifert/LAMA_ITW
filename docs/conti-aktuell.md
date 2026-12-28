# Conti · Übergabe

**Stand 29.12.2026 · lokaler Branch `codex/sweep-p22-workspace` · Issue [#22](https://github.com/anton-seifert/LAMA_ITW/issues/22).** Vor weiterer Arbeit `git status -sb` prüfen; der V3.5-Workspace-Patch ist lokal und noch nicht committet. Es gab keinen Push.

Der Workspace-Resolver misst bei leerem Cache sieben V3.5-Spuren auf dem 0,2-N·m-Modell, speichert sie im eigenen versionierten Raw-Cache und leitet Raster aus denselben Messungen ab. 10-mm- und 5-mm-Workspaces sowie interaktive Karten wurden erzeugt. Die Layer `measured_cells`, `rotated_cells`, `hull_cells` und `workspace_cells` bleiben getrennt; Workspace enthält keine Splits und ändert keine RL-Ziele.

**Geprüft:** 29 fokussierte Workspace-/Hull-/Pipeline-/Viewer-Tests; Pipeline-Referenzvergleich mit bitgenauen TCP- und Control-Arrays; Laufzeitprüfung der beiden HTML-Karten einschließlich leerer und überlappender Layer-Auswahl; `git diff --check`. Keine Training- oder Mechanics-Suiten.

**Nächster Schritt:** Workspace-Review und Commit, danach Validation isoliert auf den neuen Workspace-Commit stacken. Validation muss `workspace_cells` laden und Split-Zuordnung unverändert getrennt halten. Keine Pushes vor Review.

Details, Zahlen und Befehle: [V3.5-Experimentbericht](experiments/conti-workspace-v35.md). Lokale Karten und Integrationsdaten: `logs/conti/experiments/sweep-v3.5-workspace-pipeline-20261229/` (gitignored). Historische V2/V3/V3.1-Ergebnisse: [Workspace-Bericht](experiments/conti-workspace.md).
