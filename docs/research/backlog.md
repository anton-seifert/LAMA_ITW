# Conti · Offene Ideen

Sobald ein Versuch konkret ist, in [GitHub Issues](https://github.com/anton-seifert/LAMA_ITW/issues)
übernehmen und hier entfernen. [Versuche und Entscheidungen](../README.md)
enthalten die Messwerte und ihre Konsequenzen.

- Welche durchfahrenen Punkte lassen sich auch statisch halten? Besonders
  bei 0,30–0,40 m Basisabstand die Modelle einzeln betrachten.
  [Frühere Untersuchung](../experiments/conti-static-reset.md)
- Wie unterscheiden sich die Motorbeobachtungen bei gleicher TCP-Position
  und verschiedener Vorspannung? Die Diagnosefälle 15 und 16 bieten einen
  Einstieg. Interessant sind Reset-Höhe, erste Bewegung und Zeit bis zum Ziel.
- Wo sollte die zweite IMU sitzen? Modul 2, 3 und 4 kommen infrage.
  Der Vorhersagefehler des größten Modulwinkels bei unbekannten Lastwechseln
  könnte helfen, den Montageort vor einem Trainingsvergleich einzugrenzen.
  Weitere Varianten sind Velocity History, gefilterte Winkelbeschleunigung
  und getrennte Soll- und Istmomente.
