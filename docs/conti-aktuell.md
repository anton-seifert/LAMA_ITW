# Conti · Übergabe

**Stand 29.12.2026 · Zielbranch `codex/conti-validation` · Issue [#22](https://github.com/anton-seifert/LAMA_ITW/issues/22).** Validation löst `train --arm` über den versionierten V3.5-Workspace-Resolver auf und speichert Split-Zuordnungen getrennt vom Workspace-Artefakt.

Der Validation-Loader verwendet `workspace_cells`. Auf der echten 10-mm-Karte wurden 135.816 finale Zellen disjunkt aufgeteilt: 101.864 Training und je 8.488 für fixed, random, extended und test. Der Artefakt-Load dauerte 1,90 s; die Auflösung mit Split-Erzeugung und Anbindung 24,13 s. Modell, Raster und `workspace_id` stehen im getrennten Sidecar.

**Geprüft:** 47 fokussierte Workspace-/Hull-/Pipeline-/Viewer-/Validation-Tests bestanden, einschließlich deterministischer vollständiger Splits und bitgenauem TCP/Control-Referenzvergleich. Kein Training oder Mechanics-Test.

**Nächster Schritt:** Review des Workspace/Validation-Stacks und danach die autorisierte Branch-Abnahme. Keine Mechanics-Tests oder langen Trainingsläufe.

Reproduktion und lokale Karten, Workspace-JSONs und Split-Sidecar: [V3.5-Bericht](experiments/conti-workspace-v35.md). Historische Messungen: [Workspace-Bericht](experiments/conti-workspace.md).
