# Gemeinsames Raster und V3.5-Fit des kalibrierten CPU-Sweeps

[Issue #31](https://github.com/anton-seifert/LAMA_ITW/issues/31) · [Versuchsnotiz](../experiments/conti-constrained-sweep.md)

Der kombinierte Workspace entsteht aus den gemeinsamen Grundspuren und
sämtlichen ausgewählten Höhen- und Flächenfortsetzungen. Die Belegung des
direkten r-z-Rasters muss mit der exakten Mengenvereinigung der beiden
Strategien übereinstimmen. Der anschließend gemeinsam gerechnete V3.5-Fit
liefert den separaten 3D-Workspace.

Die Lastkalibrierung bleibt ein eigenständiges Experiment. Sie teilt die
Winkelsummen- und Kontaktprüfung mit dem Sweep. Die 2-mm-Untergrenze gilt
für die exportierten Sweep-Pfade einschließlich des Grundspurpräfixes.

Der optionale CPU-Pfad erhält eigene Ausgabeverzeichnisse. Eine Nutzung als
Fallbank setzt wiederholte Parität beim direkten Raster, den Voxelsets und
den Konturen sowie eine gesonderte Entscheidung voraus.
