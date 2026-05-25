"""
bach_corpus_export.py — Eenmalige export van sopraanstemmen uit het Bach-corpus
================================================================================

Dit module extraheert de sopraanstemmen van alle Bach-koralen uit het
ingebouwde music21-corpus en slaat ze op als afzonderlijke MIDI-bestanden.

Waarom een aparte exportstap?
------------------------------
Vroeger laadden alle trainingsmodules het corpus on-the-fly via music21.corpus.
Dit had een aantal nadelen:

  1. Elke run parse honderden MusicXML-bestanden → 2–10 minuten overhead.
  2. Het was niet transparant welke noten het model te zien kreeg.
  3. Aanpassen van de extractie-logica vereiste aanpassing in alle modules.

Met de nieuwe aanpak:
  • De export is een **eenmalige stap**: run één keer, bewaar de MIDI-bestanden.
  • Training laadt snelle, compacte MIDI-bestanden (< 1 seconde per bestand).
  • De bestanden zijn inspecteerbaar in elke MIDI-speler of notation-software.
  • De sopraanstem-selectie zit op één plek: in deze module.

Werkwijze
---------
  uitvoer_paden = exporteer_corpus_midi(
      uitvoer_map  = "data/midi/corpus",
      max_stukken  = 350,
  )

Uitvoer
-------
  data/midi/corpus/
    bach_sopraan_0001.mid   ← sopraanstem stuk 1
    bach_sopraan_0002.mid   ← sopraanstem stuk 2
    ...
    bach_sopraan_0350.mid   ← sopraanstem stuk 350

Aanvullings-MIDI's (voor het testen van generatie)
----------------------------------------------------
Gebruik exporteer_aanvulling_midi() om een paar stukken die NIET in de
trainingsset zitten te exporteren voor gebruik als zaad bij het genereren:

  aanvulling_paden = exporteer_aanvulling_midi(
      uitvoer_map  = "data/midi/aanvulling",
      offset       = MAX_STUKKEN,   # begin ná de trainingsset
      aantal       = 4,
  )
"""

import os
from pathlib import Path

from music21 import corpus, stream


# ══════════════════════════════════════════════════════════════════════════════
# Trainings-corpus exporteren
# ══════════════════════════════════════════════════════════════════════════════

def exporteer_corpus_midi(
    uitvoer_map: str,
    max_stukken: int = 400,
    overschrijven: bool = False,
) -> list[str]:
    """
    Exporteer de sopraanstem van Bach-koralen als MIDI-bestanden.

    Elk stuk uit het music21 Bach-corpus wordt geparst. De sopraanstem
    (parts[0]) wordt geïsoleerd en als losstaand MIDI-bestand opgeslagen.
    Stukken waarbij het parsen of exporteren mislukt worden stilzwijgend
    overgeslagen.

    Parameters
    ----------
    uitvoer_map : str
        Map waar de MIDI-bestanden naartoe worden geschreven.
        Wordt aangemaakt als hij nog niet bestaat.
    max_stukken : int
        Maximum aantal te verwerken stukken (standaard 400 ≈ volledig corpus).
    overschrijven : bool
        False (standaard): sla een bestand over als het al bestaat.
        True: exporteer altijd opnieuw, ook al bestaat het bestand al.

    Returns
    -------
    list[str]
        Gesorteerde lijst van paden naar geëxporteerde MIDI-bestanden.
        Bestanden die overgeslagen zijn (corrupt of al aanwezig) staan
        niet in deze lijst als ze nieuw zijn, maar wel als ze al bestonden.

    Noten
    -----
    - parts[0] is in Bach-koralen altijd de sopraanstem (hoogste stem).
    - De MIDI-bestanden bevatten slechts één kanaal (sopraanstem).
    - Bestandsnamen zijn genummerd: bach_sopraan_0001.mid t/m ...NNNN.mid
      zodat de volgorde overeenkomt met de volgorde in het music21-corpus.
    """
    Path(uitvoer_map).mkdir(parents=True, exist_ok=True)

    # Haal de gesorteerde lijst van corpuspaden op (reproduceerbaar)
    corpus_paden = corpus.getComposer("bach")[:max_stukken]

    uitvoer_paden: list[str] = []
    geexporteerd  = 0
    overgeslagen  = 0
    al_aanwezig   = 0

    print(f"Corpus exporteren: {len(corpus_paden)} stukken → {uitvoer_map}")
    print(f"Overwrite-modus: {'aan' if overschrijven else 'uit (bestaande bestanden worden overgeslagen)'}")
    print()

    for i, pad in enumerate(corpus_paden, 1):
        uitvoer_naam = f"bach_sopraan_{i:04d}.mid"
        uitvoer_pad  = str(Path(uitvoer_map) / uitvoer_naam)

        # Sla over als het bestand al bestaat (tenzij overschrijven=True)
        if not overschrijven and os.path.exists(uitvoer_pad):
            uitvoer_paden.append(uitvoer_pad)
            al_aanwezig += 1
            continue

        try:
            # Parseer het stuk — music21 leest MusicXML, MIDI, ABC enz.
            stuk = corpus.parse(pad)

            if not stuk.parts:
                # Stuk heeft geen stemmen (onverwacht formaat)
                overgeslagen += 1
                continue

            # ── Isoleer de sopraanstem ────────────────────────────────────────
            # parts[0] is altijd Sopraan in Bach-SATB-koralen.
            # We wikkelen hem in een nieuwe Score zodat de MIDI-export
            # alleen dit kanaal bevat en geen andere stemmen.
            sopraan_deel = stuk.parts[0]
            nieuw_stuk   = stream.Score()
            nieuw_stuk.append(sopraan_deel)

            # Schrijf naar MIDI
            nieuw_stuk.write("midi", fp=uitvoer_pad)
            uitvoer_paden.append(uitvoer_pad)
            geexporteerd += 1

            # Voortgangsmelding elke 50 stukken
            if i % 50 == 0 or i == len(corpus_paden):
                print(f"  {i:3d}/{len(corpus_paden)}  geëxporteerd={geexporteerd}  "
                      f"al_aanwezig={al_aanwezig}  overgeslagen={overgeslagen}")

        except Exception as fout:
            # Corrupte of ongeldige stukken: stil overslaan
            overgeslagen += 1
            continue

    print()
    print(f"✓ Klaar: {len(uitvoer_paden)} bestanden beschikbaar "
          f"({geexporteerd} nieuw, {al_aanwezig} al aanwezig, {overgeslagen} overgeslagen)")
    return sorted(uitvoer_paden)


# ══════════════════════════════════════════════════════════════════════════════
# Aanvullings-MIDI's exporteren (testbestanden, niet in trainingsset)
# ══════════════════════════════════════════════════════════════════════════════

def exporteer_aanvulling_midi(
    uitvoer_map: str,
    offset: int = 350,
    aantal: int = 4,
    overschrijven: bool = False,
) -> list[str]:
    """
    Exporteer een klein aantal sopraanstem-MIDI's als testbestanden.

    De bestanden worden gekozen BUITEN de trainingsset: als de trainingsset
    stukken 0..offset-1 bevat, exporteren we stukken offset..offset+aantal-1.
    Zo heeft het model deze melodieën nooit eerder gezien.

    Parameters
    ----------
    uitvoer_map : str
        Map voor de aanvullingsbestanden (bijv. "data/midi/aanvulling").
    offset : int
        Eerste stukindex die NIET in de trainingsset zit (= MAX_STUKKEN).
    aantal : int
        Aantal testbestanden om te exporteren (standaard 4).
    overschrijven : bool
        False: sla over als het bestand al bestaat.

    Returns
    -------
    list[str]
        Paden naar de geëxporteerde MIDI-bestanden.
    """
    Path(uitvoer_map).mkdir(parents=True, exist_ok=True)

    alle_paden     = corpus.getComposer("bach")
    test_paden     = alle_paden[offset : offset + aantal]
    uitvoer_paden: list[str] = []

    print(f"Aanvullings-MIDI's exporteren ({len(test_paden)} stukken, "
          f"corpus-indices {offset}–{offset + len(test_paden) - 1}) ...")
    print()

    for i, pad in enumerate(test_paden, 1):
        uitvoer_naam = f"bach_aanvulling_{i:02d}.mid"
        uitvoer_pad  = str(Path(uitvoer_map) / uitvoer_naam)

        if not overschrijven and os.path.exists(uitvoer_pad):
            uitvoer_paden.append(uitvoer_pad)
            print(f"  {i}. {uitvoer_naam}  (al aanwezig, overgeslagen)")
            continue

        try:
            stuk = corpus.parse(pad)
            if not stuk.parts:
                print(f"  {i}. {uitvoer_naam}  ✗ geen stemmen gevonden")
                continue

            sopraan_deel = stuk.parts[0]
            nieuw_stuk   = stream.Score()
            nieuw_stuk.append(sopraan_deel)
            nieuw_stuk.write("midi", fp=uitvoer_pad)
            uitvoer_paden.append(uitvoer_pad)
            print(f"  {i}. {uitvoer_naam}  ✓")

        except Exception as fout:
            print(f"  {i}. {uitvoer_naam}  ✗ fout: {fout}")
            continue

    print()
    return uitvoer_paden
