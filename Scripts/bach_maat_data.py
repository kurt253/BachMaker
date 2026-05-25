"""Maat-niveau tokenisatie en preprocessing voor de Bach-maat-Transformer.

Overzicht
=========
Dit module bereidt het Bach-corpus voor op het trainen van de MaatTransformer
(zie bach_maat_model.py).  Het centrale idee is om muziek niet als een vlakke
reeks van losse noten te beschouwen (zoals in bach_model.py voor het LSTM),
maar als een reeks van **maten** — de meest natuurlijke structuureenheid in
westerse muziek.

Waarom maat-niveau tokenisatie?
---------------------------------
Een standaard LSTM ziet noten één voor één en moet zelf leren dat elke 4 tellen
een "grens" vormen.  Door maten expliciet te coderen:

  1. Geeft het model direct toegang tot de maatgrenzen als structureel signaal.
  2. De encoder-decoder architectuur kan een volledige maat als één eenheid
     voorspellen — net zoals een dirigent een maat als blok dirigeert.
  3. Aandachtsmechanisme (attention) over vorige maten leidt tot muzikaal
     coherentere phrasen die meerdere maten omspannen.

Compound token-schema
---------------------
Elke noot in een maat wordt omgezet naar één integer (compound token):

  token = NOTE_OFFSET + pitch * N_DUR + dur_idx

Waarbij:
  • pitch   : MIDI-nootnummer 0–127  (128 mogelijkheden)
  • dur_idx : index in DUUR_GRID     (12 mogelijkheden)
  • N_DUR   : aantal duurklassen = 12

DUUR_GRID bevat de meest voorkomende notenwaarden (in quarterLength):
  [0.125, 0.25, 0.333, 0.375, 0.5, 0.625, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0]
  = [32e,  16e,  16e±, 16e·, 8e,  8e±,   8e·,  kwart, punt kwart, half, punt half, heel]

Speciale tokens (lage indices, geen conflict met compound noten):
  PAD        = 0  → opvulling tot vaste maat_len
  MAAT_START = 1  → markeer het begin van elke maat (zoals [CLS] in BERT)
  MAAT_EINDE = 2  → markeer het einde (stop-signaal voor decoder)
  REST_TOKEN = 3  → gereserveerd voor rusten (momenteel niet actief gebruikt)
  NOTE_OFFSET= 4  → eerste compound-token index

Totaal vocabulaire:
  VOCAB_SIZE = NOTE_OFFSET + N_PITCH * N_DUR = 4 + 128 * 12 = 1540

Sequentie-structuur voor de Transformer
-----------------------------------------
Encoder-invoer  : [maat_i-8 || maat_i-7 || ... || maat_i-1]   (venster_maten maten aaneengeplakt)
Doelsequentie y : [maat_i]                                       (de te voorspellen maat)

Elke maat in X en y heeft exact maat_len = max_noten_per_maat + 2 tokens
(+2 voor MAAT_START en MAAT_EINDE).  Kortere maten worden aangevuld met PAD.

Werkstroom
----------
1. laad_bach_maten()          – parse corpus, extraheer maten als event-lijsten
2. maak_maat_sequenties()     – sliding window → numpy arrays X en y
3. sla_maat_data_op()         – cache naar schijf (.npz + .pkl)
4. laad_maat_data()           – herstel cache voor training zonder herverwerking

Gebruik (typisch in notebook):
    maten   = laad_bach_maten(max_stukken=200)
    X, y, maat_len = maak_maat_sequenties(maten, venster_maten=8)
    sla_maat_data_op(X, y, maat_len, "Data/maat_data.npz", "Data/maat_meta.pkl")
"""

import os
import pickle
from glob import glob
from pathlib import Path

import numpy as np
from music21 import chord, converter, note

# ══════════════════════════════════════════════════════════════════════════════
# Token-schema constanten
# ══════════════════════════════════════════════════════════════════════════════
#
# De tokenindeling weerspiegelt de structuur van een maat:
#
#   [MAAT_START]  [tok1] [tok2] ... [tokN] [MAAT_EINDE] [PAD] [PAD] ...
#        1          ≥4    ≥4           ≥4        2          0     0
#
# Door MAAT_START en MAAT_EINDE als speciale tokens te gebruiken leert de
# decoder precies wanneer hij moet beginnen en stoppen met genereren.

PAD         = 0   # Opvulteken — nooit een echte noot, veilig te negeren
MAAT_START  = 1   # Markeer begin maat — het model "weet" dat het een nieuwe maat start
MAAT_EINDE  = 2   # Stop-signaal — decoder stopt zodra hij dit genereert
REST_TOKEN  = 3   # Gereserveerd voor rusten (toekomstig gebruik)
NOTE_OFFSET = 4   # Compound tokens beginnen vanaf hier, zodat 0–3 vrij blijven

# Duurquantisatierooster in quarterLength-eenheden (4.0 = hele noot).
# Gekozen op basis van de meest voorkomende notenwaarden in Bach-koralen.
# Langere of korte waarden worden afgerond naar de dichtstbijzijnde klasse.
DUUR_GRID = [
    0.125,  # 32e noot
    0.25,   # 16e noot
    0.333,  # 16e-triool (afgerond)
    0.375,  # gestippelde 16e noot
    0.5,    # 8e noot
    0.625,  # gestippelde 8e noot (zelden)
    0.75,   # gestippelde 8e noot (3/16)
    1.0,    # kwartnoot
    1.5,    # gestippelde kwartnoot
    2.0,    # halve noot
    3.0,    # gestippelde halve noot
    4.0,    # hele noot
]
N_DUR      = len(DUUR_GRID)               # 12 duurklassen
N_PITCH    = 128                           # MIDI-pitchbereik 0–127
VOCAB_SIZE = NOTE_OFFSET + N_PITCH * N_DUR  # 4 + 128*12 = 1540 tokens


# ══════════════════════════════════════════════════════════════════════════════
# Token ↔ noot conversies
# ══════════════════════════════════════════════════════════════════════════════

def kwantiseer_duur(dur: float) -> int:
    """Zoek de dichtstbijzijnde duurklasse in DUUR_GRID.

    Parameters
    ----------
    dur : float
        Notenwaarde in quarterLength (bijv. 0.5 = 8e noot).

    Returns
    -------
    int
        Index 0–11 in DUUR_GRID.

    Waarom quantisatie?
    -------------------
    MIDI-bestanden bevatten soms licht afwijkende duurwaarden door expressief
    spel of imprecieze invoer (bijv. 0.499 in plaats van 0.5).  Door te
    kwantiseren naar een vast rooster van 12 klassen verkleinen we het
    vocabulaire drastisch en maken we het model robuuster.

    Voorbeeld
    ---------
    >>> kwantiseer_duur(0.26)   # dichtst bij 0.25 → index 1
    1
    >>> kwantiseer_duur(1.0)    # exact kwartnoot → index 7
    7
    """
    # np.argmin geeft de index van het kleinste absolute verschil
    return int(np.argmin([abs(dur - d) for d in DUUR_GRID]))


def noot_naar_token(pitch: int, dur: float) -> int:
    """Encodeer een (pitch, duur)-noot als één compound integer-token.

    Parameters
    ----------
    pitch : int
        MIDI-nootnummer (0–127).  Waarden buiten dit bereik worden ingeklemd.
    dur : float
        Notenwaarde in quarterLength.

    Returns
    -------
    int
        Compound token in bereik [NOTE_OFFSET, VOCAB_SIZE).

    Berekening
    ----------
    token = NOTE_OFFSET + pitch * N_DUR + dur_idx

    Elke pitch heeft N_DUR=12 opeenvolgende tokenslots.
    Het is als een tweedimensionale matrix (128 rijen × 12 kolommen) die
    plat gemaakt is tot een vector, verschoven met NOTE_OFFSET=4.

    Voorbeeld
    ---------
    >>> noot_naar_token(60, 1.0)   # Midden-C, kwartnoot: 4 + 60*12 + 7 = 731
    731
    """
    safe_pitch = int(np.clip(pitch, 0, 127))   # bewaken tegen ongeldige MIDI-waarden
    dur_idx    = kwantiseer_duur(dur)
    return NOTE_OFFSET + safe_pitch * N_DUR + dur_idx


def token_naar_noot(token: int) -> tuple[int, float]:
    """Decodeer een compound token terug naar (pitch, quarterLength).

    Parameters
    ----------
    token : int
        Een compound integer uit het bereik [NOTE_OFFSET, VOCAB_SIZE).
        Speciale tokens (PAD, MAAT_START, MAAT_EINDE, REST_TOKEN) worden
        als fallback behandeld en geven (60, 0.5) terug.

    Returns
    -------
    tuple[int, float]
        (midi_pitch, quarterLength)

    Inversie van noot_naar_token
    ----------------------------
    idx   = token - NOTE_OFFSET
    pitch = idx // N_DUR          (integer divisie → rij in de matrix)
    dur   = DUUR_GRID[idx % N_DUR] (rest → kolom in de matrix)

    Voorbeeld
    ---------
    >>> token_naar_noot(731)   # → (60, 1.0)
    (60, 1.0)
    """
    if token < NOTE_OFFSET:
        # Speciaal token — geef een veilige standaard (midden-C, 8e noot)
        return 60, 0.5

    idx   = token - NOTE_OFFSET
    pitch = int(np.clip(idx // N_DUR, 0, 127))  # rij → pitch
    dur   = DUUR_GRID[idx % N_DUR]               # kolom → duur uit rooster
    return pitch, dur


# ══════════════════════════════════════════════════════════════════════════════
# Maat encodering en decodering
# ══════════════════════════════════════════════════════════════════════════════

def codeer_maat(events: list[tuple], max_noten: int = 16) -> list[int]:
    """Encodeer één maat als een token-reeks met grensbewakers.

    De uitvoerreeks heeft altijd de vorm:
        [MAAT_START, tok1, tok2, ..., tokN, MAAT_EINDE]
    waarbij N ≤ max_noten.  Langere maten worden afgekapt; kortere maten
    worden door maak_maat_sequenties() aangevuld met PAD.

    Parameters
    ----------
    events : list of tuple
        Lijst van (pitch, dur) of (pitch, dur, offset) tuples.
        Het derde element (offset) wordt genegeerd — het wordt alleen
        bijgehouden in bach_vergelijk.py voor MIDI-export.
    max_noten : int
        Maximaal aantal noten dat wordt opgenomen.  Standaard 16, wat voor
        bijna alle Bach-koralen voldoende is (een 4/4-maat met voornamelijk
        8e noten heeft 8 noten; met 16e noten maximaal 16).

    Returns
    -------
    list[int]
        Tokenreeks van lengte 2 + len(events[:max_noten]).

    Voorbeeld
    ---------
    >>> codeer_maat([(60, 1.0), (62, 0.5), (64, 0.5)])
    [1, 731, 744, 756, 2]   # MAAT_START, C4, D4, E4, MAAT_EINDE
    """
    tokens = [MAAT_START]  # Elke maat begint met het startteken

    for ev in events[:max_noten]:
        # Haal pitch en duur op; offset (ev[2] indien aanwezig) negeren
        pitch = int(ev[0])
        dur   = float(ev[1])
        tokens.append(noot_naar_token(pitch, dur))

    tokens.append(MAAT_EINDE)  # Stop-signaal voor de decoder
    return tokens


def decodeer_tokens(tokens: list[int]) -> list[tuple[int, float]]:
    """Zet een tokenreeks terug naar een lijst van (pitch, dur) events.

    Speciale tokens (PAD, MAAT_START, MAAT_EINDE, REST_TOKEN) worden
    overgeslagen — alleen compound noot-tokens worden gedecodeerd.

    Parameters
    ----------
    tokens : list[int]
        Een tokenreeks zoals geproduceerd door codeer_maat() of de decoder
        van MaatTransformer.

    Returns
    -------
    list[tuple[int, float]]
        Lijst van (midi_pitch, quarterLength) tuples.

    Gebruik in generatie
    --------------------
    Na het genereren van een maat door de Transformer:
        gegenereerde_tokens = model.voorspel(...)
        noten = decodeer_tokens(gegenereerde_tokens)
        # Noten kunnen nu in een music21.stream.Measure worden gezet.

    Voorbeeld
    ---------
    >>> decodeer_tokens([1, 731, 744, 756, 2, 0, 0])
    [(60, 1.0), (62, 0.5), (64, 0.5)]
    """
    events = []
    for t in tokens:
        if t in (PAD, MAAT_START, MAAT_EINDE, REST_TOKEN):
            # Sla alle niet-noot tokens over
            continue
        events.append(token_naar_noot(t))
    return events


# ══════════════════════════════════════════════════════════════════════════════
# Bach-corpus laden
# ══════════════════════════════════════════════════════════════════════════════

def laad_bach_maten(
    midi_map: str,
    max_stukken: int | None = None,
) -> list[list[tuple[int, float]]]:
    """Laad sopraanstem-MIDI-bestanden en extraheer maten als event-lijsten.

    De MIDI-bestanden worden aangemaakt door
    ``bach_corpus_export.exporteer_corpus_midi()`` en bevatten elk
    uitsluitend de sopraanstem van één Bach-koraal.  Deze functie leest
    die bestanden en retourneert een platte lijst van maten, waarbij elke
    maat een lijst van ``(pitch, duur)``-events is.

    Voordelen ten opzichte van het rechtstreeks parsen van het corpus:
      • Sneller: MIDI lezen is ~10× sneller dan MusicXML parsen.
      • Transparant: de bestanden zijn controleerbaar in elke MIDI-speler.
      • Eenvoudiger: geen ``alle_stemmen``-parameter meer nodig — de
        sopraanselectie is al gedaan bij de export.

    Parameters
    ----------
    midi_map : str
        Map met sopraanstem-MIDI-bestanden (``*.mid``), typisch
        ``data/midi/corpus/``.  Bestanden worden alfabetisch geladen.
    max_stukken : int, optional
        Maximum aantal MIDI-bestanden te verwerken.  ``None`` = alle bestanden.

    Returns
    -------
    list[list[tuple[int, float]]]
        Platte lijst van maten: elk element is ``[(pitch, dur), ...]``.
        Lege maten (zonder noten) worden overgeslagen.

    Details van het parsing-proces
    --------------------------------
    • ``converter.parse(pad)`` leest het MIDI-bestand als Score-object.
    • ``parts[0]`` is de sopraanstem (de MIDI-bestanden bevatten al slechts
      één kanaal, maar via ``parts[0]`` zijn we zeker van de juiste stem).
    • ``deel.getElementsByClass("Measure")`` geeft alle Measure-objecten.
    • Maat 0 wordt overgeslagen: dit is de anacruse (opmaatmaat).
    • ``maat.recurse().notes`` geeft alle Note- en Chord-objecten, ook
      geneste in Voices (music21 v10+ vereist ``.recurse()``).
    • Akkoorden → hoogste noot (melodienoot).
    • Corrupte of lege bestanden worden stilzwijgend overgeslagen.

    Voorbeeld
    ---------
    >>> maten = laad_bach_maten("data/midi/corpus", max_stukken=10)
    Maten geladen: 347 uit 10 MIDI-bestanden
    >>> maten[0][:3]
    [(76, 1.0), (74, 0.5), (72, 0.5)]
    """
    # Verzamel alle .mid-bestanden in de map, gesorteerd op naam
    bestanden = sorted(glob(os.path.join(str(midi_map), "*.mid")))
    if max_stukken is not None:
        bestanden = bestanden[:max_stukken]

    if not bestanden:
        raise FileNotFoundError(
            f"Geen MIDI-bestanden gevonden in: {midi_map}\n"
            "Voer eerst 'exporteer_corpus_midi()' uit (notebook cel 3)."
        )

    alle_maten: list[list[tuple[int, float]]] = []

    for pad in bestanden:
        try:
            # Lees het MIDI-bestand
            stuk = converter.parse(pad)

            # Sopraanstem is parts[0]; bij een plat MIDI-bestand → flatten()
            if stuk.parts:
                deel = stuk.parts[0]
            else:
                deel = stuk.flatten()

            # Filter op echte maten: sla anacruse (maat 0) en lege maten over
            maten_obj = [
                m for m in deel.getElementsByClass("Measure")
                if m.number != 0 and len(list(m.notes)) > 0
            ]

            for maat in maten_obj:
                events: list[tuple[int, float]] = []

                for el in maat.recurse().notes:
                    if isinstance(el, note.Note):
                        # Enkelvoudige noot: pitch en duur rechtstreeks
                        events.append(
                            (el.pitch.midi, float(el.duration.quarterLength))
                        )
                    elif isinstance(el, chord.Chord):
                        # Akkoord: neem de hoogste noot als melodiepitch
                        hoogste = max(n.pitch.midi for n in el.notes)
                        events.append(
                            (hoogste, float(el.duration.quarterLength))
                        )
                    # Rest-objecten worden overgeslagen (geen pitch)

                if events:
                    alle_maten.append(events)

        except Exception:
            # Corrupt of onleesbaar bestand — stilzwijgend overslaan
            continue

    print(f"Maten geladen: {len(alle_maten)} uit {len(bestanden)} MIDI-bestanden")
    return alle_maten


# ══════════════════════════════════════════════════════════════════════════════
# Sequentie constructie (sliding window op maatbasis)
# ══════════════════════════════════════════════════════════════════════════════

def maak_maat_sequenties(
    maten: list[list[tuple[int, float]]],
    venster_maten: int = 8,
    max_noten_per_maat: int = 16,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Bouw sliding-window trainingssequenties op maatbasis.

    Dit is het hart van de preprocessing: voor elke positie i in de
    maat-reeks maken we:
      • X[i] = de aaneengeplakte tokenreeksen van maat i t/m maat i+venster-1
      • y[i] = de tokenreeks van maat i+venster (de te voorspellen maat)

    Visueel (venster_maten=3):
        maten:  [m0] [m1] [m2] [m3] [m4] [m5] ...
        X[0]  = [m0 || m1 || m2]          y[0] = m3
        X[1]  = [m1 || m2 || m3]          y[1] = m4
        X[2]  = [m2 || m3 || m4]          y[2] = m5
        ...

    Parameters
    ----------
    maten : list[list[tuple[int, float]]]
        Uitvoer van laad_bach_maten().
    venster_maten : int
        Aantal vorige maten als context.  8 is empirisch goed gebleken:
        groot genoeg voor phrasestructuur (2× 4-maten frase), klein
        genoeg voor efficient geheugengebruik.
    max_noten_per_maat : int
        Maximaal aantal noten per maat vóór afkapping.  16 dekt >99% van
        Bach-koralen (4/4 met 16e noten = 16 noten/maat).

    Returns
    -------
    X : np.ndarray, shape (N, venster_maten * maat_len), dtype int64
        Encoder-invoer: de venster_maten vorige maten aaneengeplakt.
    y : np.ndarray, shape (N, maat_len), dtype int64
        Doel-maat: de te voorspellen maat (incl. MAAT_START, MAAT_EINDE, PAD).
    maat_len : int
        Tokens per maat = max_noten_per_maat + 2.

    Waarom vaste maat_len?
    -----------------------
    De Transformer heeft een vaste sequentielengte nodig voor de positie-
    embeddings en aandachtsmaskers.  Door elke maat op te vullen tot
    maat_len tokens kunnen we efficiënt in batches trainen zonder per-batch
    dynamisch masken.

    Interne hulpfunctie _pad_maat
    ------------------------------
    Zorgt voor drie garanties:
      1. Lengte ≤ maat_len (afkappen bij te lange maten)
      2. Laatste noot-token gevolgd door MAAT_EINDE (stop-signaal)
      3. Aanvullen met PAD tot exact maat_len

    Voorbeeld
    ---------
    >>> maten = laad_bach_maten(max_stukken=5)
    >>> X, y, maat_len = maak_maat_sequenties(maten, venster_maten=4)
    Sequenties: 1234 (venster=4, maat_len=18)
    >>> X.shape, y.shape
    ((1234, 72), (1234, 18))   # 72 = 4 * 18
    """
    # Elke maat heeft: 1 (MAAT_START) + max_noten_per_maat + 1 (MAAT_EINDE) tokens
    maat_len = max_noten_per_maat + 2

    def _pad_maat(tokens: list[int]) -> list[int]:
        """Normaliseer één maat-tokenreeks tot exact maat_len tokens.

        Stappen:
          1. Afkappen tot maat_len tekens (voorkom overschrijding)
          2. Zorg dat MAAT_EINDE aanwezig is als laatste niet-PAD token
          3. Aanvullen met PAD tot maat_len
        """
        # Stap 1: afkappen
        t = tokens[:maat_len]

        # Stap 2: voeg MAAT_EINDE toe als het ontbreekt of als de reeks te kort is
        if len(t) == 0 or t[-1] != MAAT_EINDE:
            # Maak ruimte voor MAAT_EINDE door evt. 1 token af te knippen
            t = (t[:maat_len - 1] if len(t) >= maat_len else t) + [MAAT_EINDE]

        # Stap 3: aanvullen met PAD tot vaste lengte
        t = t + [PAD] * (maat_len - len(t))
        return t

    # Encodeer alle maten naar tokenreeksen van vaste lengte
    gecodeerd = [_pad_maat(codeer_maat(m, max_noten_per_maat)) for m in maten]

    # Bouw sliding-window paren (X, y)
    X_lst: list[list[int]] = []
    y_lst: list[list[int]] = []

    for i in range(len(gecodeerd) - venster_maten):
        # Encoder-invoer: aaneenplakken van venster_maten maten
        invoer: list[int] = []
        for j in range(venster_maten):
            invoer.extend(gecodeerd[i + j])
        X_lst.append(invoer)

        # Doel: de eerstvolgende maat na het venster
        y_lst.append(gecodeerd[i + venster_maten])

    X = np.array(X_lst, dtype=np.int64)  # int64 vereist door PyTorch embeddings
    y = np.array(y_lst, dtype=np.int64)

    print(
        f"Sequenties: {X.shape[0]} "
        f"(venster={venster_maten}, maat_len={maat_len}, "
        f"encoder_len={venster_maten * maat_len})"
    )
    return X, y, maat_len


# ══════════════════════════════════════════════════════════════════════════════
# Opslaan en laden van gecachede trainingsdata
# ══════════════════════════════════════════════════════════════════════════════

def sla_maat_data_op(
    X: np.ndarray,
    y: np.ndarray,
    maat_len: int,
    data_pad: str,
    meta_pad: str,
) -> None:
    """Sla trainingsarrays en configuratie op schijf op.

    De data worden als gecomprimeerde NumPy-arrays opgeslagen (.npz) zodat
    herverwerking van het corpus bij elke training niet nodig is.
    De metadata (maat_len, vocab_size) worden in een apart pickle-bestand
    opgeslagen, want .npz ondersteunt geen willekeurige Python-objecten.

    Parameters
    ----------
    X : np.ndarray
        Encoder-invoer, shape (N, venster_maten * maat_len).
    y : np.ndarray
        Doelmaten, shape (N, maat_len).
    maat_len : int
        Tokens per maat (max_noten_per_maat + 2).
    data_pad : str
        Pad voor het .npz-bestand, bijv. "Data/maat_data.npz".
    meta_pad : str
        Pad voor het .pkl-bestand, bijv. "Data/maat_meta.pkl".

    Opgeslagen metadata
    -------------------
    maat_len   : int  — benodigd om X correct te segmenteren bij laden
    vocab_size : int  — benodigd voor het bouwen van de Embedding-laag

    Opmerking over compressie
    --------------------------
    np.savez_compressed() reduceert de bestandsgrootte met ca. 60–80%
    vergeleken met np.save().  Inladen duurt iets langer maar is acceptabel
    voor eenmalig gebruik per training.
    """
    # Zorg dat de doelmap bestaat
    Path(data_pad).parent.mkdir(parents=True, exist_ok=True)

    # Sla arrays op als gecomprimeerd .npz archief
    np.savez_compressed(data_pad, X=X, y=y)

    # Sla metadata op als pickle (maat_len en vocab_size zijn geen arrays)
    with open(meta_pad, "wb") as f:
        pickle.dump({"maat_len": maat_len, "vocab_size": VOCAB_SIZE}, f)

    print(
        f"Maatdata opgeslagen: {data_pad} "
        f"({X.shape[0]} sequenties, maat_len={maat_len})"
    )


def laad_maat_data(
    data_pad: str,
    meta_pad: str,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Laad gecachede maattrainingsdata van schijf.

    Gebruik deze functie als het corpus al eerder verwerkt is en de cache
    op schijf staat.  Dit vermijdt herverwerking van het muziekanalyse-
    proces (corpus.parse is relatief traag: ca. 30–120 seconden voor 200 stukken).

    Parameters
    ----------
    data_pad : str
        Pad naar het .npz-bestand gemaakt door sla_maat_data_op().
    meta_pad : str
        Pad naar het .pkl-bestand met maat_len en vocab_size.

    Returns
    -------
    X : np.ndarray
        Encoder-invoer, shape (N, venster_maten * maat_len).
    y : np.ndarray
        Doelmaten, shape (N, maat_len).
    maat_len : int
        Tokens per maat — doorgeven aan bouw_maat_transformer().

    Foutafhandeling
    ----------------
    Als de bestanden niet bestaan, gooit NumPy/pickle een FileNotFoundError.
    Roep in dat geval eerst laad_bach_maten() + maak_maat_sequenties() +
    sla_maat_data_op() aan om de cache te maken.

    Voorbeeld
    ---------
    >>> X, y, maat_len = laad_maat_data("Data/maat_data.npz", "Data/maat_meta.pkl")
    Maatdata geladen: 18432 sequenties, vocab=1540, maat_len=18
    """
    # Laad gecomprimeerde arrays — keys "X" en "y" zoals opgeslagen
    data = np.load(data_pad)
    X, y = data["X"], data["y"]

    # Laad metadata
    with open(meta_pad, "rb") as f:
        meta = pickle.load(f)

    maat_len = meta["maat_len"]

    print(
        f"Maatdata geladen: {X.shape[0]} sequenties, "
        f"vocab={meta['vocab_size']}, maat_len={maat_len}"
    )
    return X, y, maat_len
