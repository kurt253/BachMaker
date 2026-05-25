"""MIDI-invoerverwerking voor de Bach-compositiegenerator.

Overzicht
=========
Dit module vormt de brug tussen een MIDI-invoerbestand en de AI-modellen.
Het biedt twee hoofdfuncties:

  1. bereid_midi_voor()
     Extraheer de eerste N maten uit een MIDI-bestand als seed en sla ze
     op als een nieuw MIDI-bestand.  Handig voor het voorbereiden van invoer
     voor de maat-Transformer.

  2. vervolledige_midi()
     Laad een MIDI-bestand, gebruik de eerste N maten als seed, laat het
     BachLSTM-model het vervolg voorspellen, en sla alle versies op:
       • _seed.mid       — de seed-maten (invoer voor het model)
       • _voorspeld.mid  — de door het model gegenereerde vervolgnoten
       • _origineel.mid  — de echte vervolgnoten (ter vergelijking)

Positie in de pipeline
-----------------------
  MIDI-bestand
      ↓ bereid_midi_voor() of vervolledige_midi()
  seed_events (lijst van noot-events)
      ↓ model.voorspel() (in bach_vergelijk.py)
  voorspeld_noten
      ↓ exporteer_midi() (in bach_vergelijk.py)
  _seed.mid + _voorspeld.mid + _origineel.mid

Afhankelijkheden
-----------------
• music21  — MIDI parsing en export
• bach_vergelijk  — lees_midi_met_maten(), voorspel(), exporteer_midi()

Gebruik
-------
    from bach_midi_invoer import bereid_midi_voor, vervolledige_midi

    # Seed bereiden voor MaatTransformer
    seed_events, pad = bereid_midi_voor("Stukken/fuga.mid", n_maten=4)

    # LSTM-aanvulling
    paden = vervolledige_midi("Stukken/fuga.mid", n_maten=4,
                              model=lstm_model, n2i=n2i, i2n=i2n)
"""

import os
from datetime import datetime

from music21 import converter, stream, note as m21note, chord as m21chord, tempo

from bach_vergelijk import lees_midi_met_maten, voorspel, exporteer_midi, schrijf_pdf


# ══════════════════════════════════════════════════════════════════════════════
# Seed extraheren en opslaan
# ══════════════════════════════════════════════════════════════════════════════

def bereid_midi_voor(
    midi_pad: str,
    n_maten: int,
    uitvoer_map: str = "../data/uitvoer",
) -> tuple[list[tuple], str]:
    """Extraheer de eerste n_maten uit een MIDI-bestand en sla ze op als seed.

    Dit is de voorbereiding voor het MaatTransformer-model: de gebruiker
    kiest een MIDI-bestand als startpunt, en deze functie haalt de eerste
    N maten op als een platte (pitch, duur)-lijst.

    De seed wordt tevens als apart MIDI-bestand opgeslagen met een tijdstempel
    in de bestandsnaam, zodat meerdere experimenten niet door elkaar lopen.

    Parameters
    ----------
    midi_pad : str
        Pad naar het invoer-MIDI-bestand (bijv. "Stukken/BWV_772.mid").
        Elk MIDI-formaat dat music21 kan lezen wordt geaccepteerd
        (Standard MIDI, MusicXML, en anderen).
    n_maten : int
        Aantal maten dat als seed wordt gebruikt.  Kies 4–8 maten voor een
        goede balans tussen context en ruimte om te genereren.
    uitvoer_map : str
        Map voor het uitvoer-MIDI-bestand.  Wordt aangemaakt als het
        nog niet bestaat.

    Returns
    -------
    seed_events : list[tuple[int, float]]
        Lijst van (midi_pitch, quarterLength) tuples.  Dit is de
        geschikte invoer voor codeer_maat() in bach_maat_data.py of voor
        voorspel_meerdere_maten() in bach_maat_model.py.
    uitvoer_pad : str
        Pad naar het opgeslagen seed-MIDI-bestand.

    Implementatiedetails
    ---------------------
    • Alleen de eerste stem (parts[0]) wordt gebruikt — bij meerstemmige
      MIDI-bestanden is dit typisch de melodielijn (sopraan).
    • Maat 0 (anacruse / pickup) wordt overgeslagen: anacruses zijn
      korter dan een volledige maat en kunnen de tokenlengte verstoren.
    • Akkoorden worden gereduceerd tot de hoogste noot (de melodienoot).
    • Het seed-MIDI-bestand krijgt een metronomemerk van ♩=90 voor
      consistente afspeelsnelheid ongeacht het originele tempo.
    • Tijdstempel in de bestandsnaam (YYYYmmdd_HHMMSS) zorgt voor
      unieke namen bij meerdere runs.

    Voorbeeld
    ---------
    >>> events, pad = bereid_midi_voor("Stukken/BWV_772.mid", n_maten=4)
    Seed opgeslagen: ../data/uitvoer/BWV_772_seed4m_20260523_143021.mid  (24 noten, 4 maten)
    >>> events[:3]
    [(60, 1.0), (62, 0.5), (64, 0.5)]
    """
    # ── Parseer het MIDI-bestand en extraheer de eerste stem ─────────────────
    stuk = converter.parse(midi_pad)
    deel = stuk.parts[0]   # eerste stem = melodie (sopraan bij SATB)

    # Filter echte maten (geen anacruse, niet leeg)
    maten = [
        m for m in deel.getElementsByClass("Measure")
        if m.number != 0 and len(list(m.notes)) > 0
    ]

    # ── Extraheer noten uit de eerste n_maten ────────────────────────────────
    seed_events: list[tuple[int, float]] = []
    for maat in maten[:n_maten]:
        for el in maat.recurse().notes:
            # recurse() is nodig in music21 v10+ om geneste Voices te doorzoeken
            if isinstance(el, m21note.Note):
                seed_events.append(
                    (el.pitch.midi, float(el.duration.quarterLength))
                )
            elif isinstance(el, m21chord.Chord):
                # Akkoord → hoogste noot als melodiepitch
                midi = max(n.pitch.midi for n in el.notes)
                seed_events.append((midi, float(el.duration.quarterLength)))
            # Rust-objecten worden overgeslagen (geen pitch-informatie)

    # ── Sla de seed op als MIDI-bestand ──────────────────────────────────────
    os.makedirs(uitvoer_map, exist_ok=True)

    basisnaam   = os.path.splitext(os.path.basename(midi_pad))[0]
    tijdstempel = datetime.now().strftime("%Y%m%d_%H%M%S")
    uitvoer_pad = os.path.join(
        uitvoer_map, f"{basisnaam}_seed{n_maten}m_{tijdstempel}.mid"
    )

    # Bouw een music21 Score met de seed-noten
    s        = stream.Score()
    deel_uit = stream.Part()
    deel_uit.append(tempo.MetronomeMark(number=90))   # vaste afspeelsnelheid

    for midi_nr, duur in seed_events:
        n = m21note.Note()
        n.pitch.midi             = int(midi_nr)
        n.duration.quarterLength = duur
        deel_uit.append(n)

    s.append(deel_uit)
    s.write("midi", fp=uitvoer_pad)

    # Genereer ook bladmuziek als PDF naast de seed-MIDI
    schrijf_pdf(s, uitvoer_pad)

    print(
        f"Seed opgeslagen: {uitvoer_pad}  "
        f"({len(seed_events)} noten, {n_maten} maten)"
    )
    return seed_events, uitvoer_pad


# ══════════════════════════════════════════════════════════════════════════════
# Volledige LSTM-aanvulling van een MIDI-bestand
# ══════════════════════════════════════════════════════════════════════════════

def vervolledige_midi(
    midi_pad: str,
    n_maten: int,
    model,
    n2i: dict,
    i2n: dict,
    venster: int = 30,
    temperature: float = 0.8,
    uitvoer_map: str = "../data/uitvoer",
) -> dict[str, str]:
    """Vervolledige een MIDI-bestand met het BachLSTM-model.

    Laad het MIDI-bestand, gebruik de eerste n_maten als seed, laat het
    model het vervolg genereren, en sla drie MIDI-bestanden op:
      • _seed.mid      — de seed-maten (exact overgenomen uit het origineel)
      • _voorspeld.mid — de door het model gegenereerde vervolgnoten
      • _origineel.mid — de echte vervolgnoten uit het MIDI-bestand (vergelijking)

    Door alle drie versies op te slaan kan de gebruiker direct vergelijken:
    hoe goed imiteert het model de stijl van het origineel?

    Parameters
    ----------
    midi_pad : str
        Pad naar het invoer-MIDI-bestand.
    n_maten : int
        Aantal seed-maten (het model krijgt deze als context).
    model : BachLSTM
        Een geladen en getraind BachLSTM-model (uit bach_model.py).
    n2i : dict
        Noot-naar-index mapping (uit maak_sequenties() / laad_trainingsdata()).
    i2n : dict
        Index-naar-noot mapping (inverse van n2i).
    venster : int
        LSTM-invoervenster (moet overeenkomen met trainingstijd instelling).
        Standaard 30 (overeenkomend met bach_model.py standaardinstelling).
    temperature : float
        Samplingtemperatuur voor de LSTM-voorspelling.
        Lager = conservatiever (meer op Bach); hoger = creatiever maar
        mogelijk minder coherent.
    uitvoer_map : str
        Map voor de drie uitvoer-MIDI-bestanden.

    Returns
    -------
    dict[str, str]
        {'seed': pad_seed, 'voorspeld': pad_voorspeld, 'origineel': pad_origineel}
        Paden naar de drie gegenereerde MIDI-bestanden.

    Werkstroom intern
    -----------------
    1. lees_midi_met_maten()
       Leest het MIDI-bestand en scheidt seed (eerste n_maten) van de rest.
       Geeft ook timing-events terug voor correcte MIDI-export.

    2. voorspel()
       Geeft het seed aan het LSTM-model en genereert het vervolg.
       Gebruikt temperature sampling en top-K filtering.

    3. exporteer_midi()
       Schrijft de drie MIDI-bestanden naar schijf.

    Afhankelijkheid van bach_vergelijk.py
    ---------------------------------------
    Deze functies zijn gedefinieerd in bach_vergelijk.py omdat ze ook worden
    gebruikt voor statistieken en piano-rolvisualisatie.  Dit module roept ze
    aan als high-level interface voor aanvullen vanuit een bestand.

    Voorbeeld
    ---------
    >>> from bach_model import laad_model
    >>> model, n2i, i2n, venster = laad_model("Models/lstm.pt")
    >>> paden = vervolledige_midi("Stukken/BWV_772.mid", n_maten=4,
    ...                           model=model, n2i=n2i, i2n=i2n)
    Seed MIDI opgeslagen: .../BWV_772_20260523_143021_seed.mid
    Voorspeld MIDI opgeslagen: .../BWV_772_20260523_143021_voorspeld.mid
    Origineel MIDI opgeslagen: .../BWV_772_20260523_143021_origineel.mid
    >>> paden
    {'seed': '..._seed.mid', 'voorspeld': '..._voorspeld.mid', 'origineel': '..._origineel.mid'}
    """
    # Zorg dat de uitvoermap bestaat
    os.makedirs(uitvoer_map, exist_ok=True)

    # ── Stap 1: Lees MIDI en splits in seed en rest ────────────────────────────
    # lees_midi_met_maten() geeft:
    #   seed_noten   : list[int]   — alleen pitches (voor vergelijking)
    #   rest_noten   : list[int]   — origineel vervolg (voor vergelijking)
    #   alle_noten   : volledige melodie
    #   seed_events  : list[(pitch, duur)] — met duurinfo voor het model
    #   rest_events  : idem voor het vervolg
    seed_noten, rest_noten, _, seed_events, _ = lees_midi_met_maten(
        midi_pad, n_maten
    )

    # ── Stap 2: Genereer vervolg met het LSTM-model ───────────────────────────
    # voorspel() gebruikt compound tokens (pitch × duur → één integer):
    #   - seed_events bevat (pitch, duur)-tuples als startcontext
    #   - Het model genereert len(rest_noten) nieuwe (pitch, duur)-events
    #   - Zowel melodie als ritme worden door het model bepaald
    voorspeld = voorspel(
        model       = model,
        seed_events = seed_events,   # bevat duurinformatie
        venster     = venster,
        lengte      = len(rest_noten),
        rest_noten  = rest_noten,
        temperature = temperature,
    )

    # ── Stap 3: Bouw unieke bestandsnaam met tijdstempel ─────────────────────
    basisnaam   = os.path.splitext(os.path.basename(midi_pad))[0]
    tijdstempel = datetime.now().strftime("%Y%m%d_%H%M%S")
    prefix      = os.path.join(uitvoer_map, f"{basisnaam}_{tijdstempel}")

    # ── Stap 4: Exporteer alle drie MIDI-versies ─────────────────────────────
    # exporteer_midi() schrijft drie bestanden:
    #   {prefix}_seed.mid      — de seed-maten
    #   {prefix}_voorspeld.mid — de gegenereerde noten
    #   {prefix}_origineel.mid — de echte noten (rest_noten)
    # en geeft een dict met de drie paden terug
    return exporteer_midi(seed_events, voorspeld, rest_noten, prefix)
