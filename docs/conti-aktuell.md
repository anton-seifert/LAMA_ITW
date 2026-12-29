# Conti · Übergabe

**Stand 29.12.2026 · Branch `codex/conti-vast-ai` · Issue [#27](https://github.com/anton-seifert/LAMA_ITW/issues/27).** Der vorhandene RTX-4090-Lauf mit 10.000.000 Transitions ist vollständig und sein Checkpoint wurde lokal auf CPU replayt. Das ist ein einzelner Simulationslauf, keine Policyfreigabe.

**Geprüft:** Run-Manifest und zehn Artefakt-Hashes stimmen; Train-, Validation- und Test-Splits sind disjunkt. Warp und CPU erreichten auf acht Testfällen je 7/8 Erfolge, einen Timeout und keinen Floor-Fehler. Numerische Replay-Differenzen sind im [G-Bericht](experiments/conti-vast-g.md) dokumentiert. Die bestehende Instanz wurde nach der lokalen Sicherung gestoppt; es wurde keine neue gemietet. Gesamtgebühr 2,172 USD umfasst auch frühere Smokes und Bankaufbau. Lokale Rohdaten liegen ignoriert unter `logs/conti/vast-issue27/recovered-68745486/`.

**Code und Tests:** Die sechs zuvor lokalen Änderungen wurden unverändert in `f3bafaf` gesichert. `6f12733` hält die zwei Regressionfixes und den aktualisierten G/H-Bericht. Gezielt 2/2; modulare Backend-/Trainer-/Vast-Prüfungen 48/48; gesamte Suite: 218 bestanden, fünf datenabhängig übersprungen (223 insgesamt, 421,917 s). CUDA wurde lokal nicht getestet. Protokolle liegen unter `logs/conti/vast-issue27/`.

**Issue-Etappen:** A hat Remote-Smoke, Reconnect, Fetch/Hashes und `dia 12` am gesicherten Snapshot; Live-Diagnostik während Training und Resume nach Prozessverlust fehlen. B ist für das Arm-Modell geprüft. C bleibt an den strengen Trajektorien-/Reset-Toleranzen offen; D ist implementiert, aber dadurch nicht abgenommen. E hat den gebatchten Torch-Adapter und CPU/Warp-Contracttests. F hat den 10M-GPU-Lauf und CPU-Replay, aber nur einen Seed und keine vollständige Code-Revision. G ist offen: der geforderte automatisierte Mehrseed-Cross-Backend-, Qualitäts-, Laufzeit- und Kostenvergleich fehlt. H ist der optionale Viermodulpfad mit CUDA-Graph-Smokes und G2-Lauf, keine Qualitätsfreigabe.

**Offen:** C2-Cross-Backend-Toleranzgate; außerdem Mehrseed- und Robustheitsvergleich. Die Run-Config hat `code_revision=null`; das gesicherte Overlay belegt nur vier Remote-Dateien. Die Einordnung von G2 und die H-Messgrenzen stehen im [Entscheidungsbericht](decisions/conti-modular.md).

**Nächster Schritt:** Astra prüft die lokalen Commits und die Einordnung der Issue-#27-Etappen. Danach C2 mit vorab fixierten Toleranzen angehen. Noch kein Push oder Merge.
