# Pro Trainingszyklus jedes Trainingsvoxel einmal verwenden

[#23](https://github.com/anton-seifert/LAMA_ITW/issues/23) · [Messung](../experiments/conti-voxels.md)

Jeder Worker zieht jedes Trainingsvoxel einmal je Shuffle-Zyklus. Innerhalb
des Voxels wird der Zielpunkt gleichverteilt gezogen. Ein besuchtes Voxel ist
eine räumliche Sampling-Annahme. Daraus folgt keine Haltefähigkeit.

Der kombinierte Holdout umfasst standardmäßig etwa 25 % und teilt sich auf
feste, wechselnde und erweiterte Validation sowie den Test auf. Jede Gruppe
liegt in vier Quadranten mit zusammenhängenden Feldern. Je Gruppe und Quadrant
gelten mindestens fünf Zellen. Bei asymmetrischer Abdeckung begrenzt der
kleinste Quadrant die Feldgröße, damit Training in allen Quadranten bleibt.

Die Startabdeckung wird für jedes Target-Voxel einschließlich Zielradius und
5 mm Abstand geprüft. Die 20 gemessenen Startposen des Viermodul-Beispiels
garantieren diesen Abstand bei 50 mm Zielradius nicht für alle zentralen
Voxel. Das Beispiel verwendet daher 40 mm. Testfälle werden erst nach der
Checkpoint-Auswahl erzeugt. Geänderte Physik braucht eine neue Karte oder
einen ausdrücklich markierten Transfer.
