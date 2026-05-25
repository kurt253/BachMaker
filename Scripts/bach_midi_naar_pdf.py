"""Piano-roll PDF-generator voor MIDI-bestanden.

Overzicht
=========
Dit module zet MIDI-bestanden om naar piano-roll visualisaties in PDF-formaat.
Een piano-roll is de standaard grafische weergave van MIDI-muziek:

  • De horizontale as stelt de tijd voor (in maten).
  • De verticale as stelt de toonhoogte voor (MIDI-nootnummer, 0–127).
  • Elke noot is een gekleurde rechthoek:
      breedte = duur van de noot
      hoogte  = vaste grootte (~0.85 MIDI-eenheden voor leesbaarheid)
      kleur   = welke stem de noot hoort bij (uit de tab10 colormap)

Paginaverdeling
---------------
Een volledig stuk kan tientallen maten lang zijn.  In plaats van één
enorm onleesbaar figuur, verdeelt dit script de noten over meerdere
PDF-pagina's van elk BEATS_PER_PAGINA=64 beats (= 16 maten in 4/4).

Kleurschema (donker thema)
---------------------------
• Achtergrond : #1a1a2e (donkerblauw — vergelijkbaar met DAW-editors)
• Rasterlijnen: #2a2a4e (iets lichter blauw)
• Tekst       : #e0e0e0 (lichtgrijs)
• Noten       : tab10 colormap (10 onderscheidbare kleuren voor 10 stemmen)
• Maatgrens   : verticale lijn elke 4 beats
• Octaafgrens : gestippelde horizontale lijn op C-noten (MIDI 0, 12, 24, ...)

Gebruik
-------
    from bach_midi_naar_pdf import midi_naar_pdf

    # Eén stuk naar PDF
    pad = midi_naar_pdf("Uitvoer/stuk_voorspeld.mid", titel="BWV 772 – LSTM voorspelling")

    # Automatische bestandsnaam (zelfde als MIDI, maar .pdf)
    pad = midi_naar_pdf("Uitvoer/stuk.mid")
"""

import os

import matplotlib
# Gebruik de niet-interactieve Agg-backend zodat dit script ook zonder
# grafische omgeving (bijv. server, notebook headless) werkt.
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.backends.backend_pdf import PdfPages

from music21 import converter, note as m21note, chord as m21chord


# ══════════════════════════════════════════════════════════════════════════════
# Constanten
# ══════════════════════════════════════════════════════════════════════════════

# MIDI-nootnamen voor de Y-as labels.
# Index i correspondeert met MIDI-nootnummer % 12.
# Voorbeeld: MIDI 60 = C4 (60 % 12 = 0 → 'C', 60 // 12 - 1 = 4 → octaaf 4)
NOTE_NAMEN = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']

# Aantal beats (quarterLength eenheden) per PDF-pagina.
# 64 beats = 16 maten in 4/4, een goede balans tussen leesbaarheid en
# detail.  Verklein voor kortere stukken, vergroot voor panorama-overzicht.
BEATS_PER_PAGINA = 64


# ══════════════════════════════════════════════════════════════════════════════
# Hoofdfunctie
# ══════════════════════════════════════════════════════════════════════════════

def midi_naar_pdf(
    midi_pad: str,
    uitvoer_pad: str | None = None,
    titel: str | None = None,
) -> str:
    """Zet een MIDI-bestand om naar een piano-roll PDF (meerdere pagina's).

    Elke pagina toont BEATS_PER_PAGINA beats (standaard 64 beats = 16 maten
    in 4/4) van het stuk.  Alle stemmen worden in onderscheidende kleuren
    weergegeven.

    Parameters
    ----------
    midi_pad : str
        Pad naar het invoer-MIDI-bestand.  Ondersteunde formaten: .mid, .midi,
        .xml (MusicXML), en andere formaten die music21 accepteert.
    uitvoer_pad : str, optioneel
        Pad voor de uitvoer-PDF.  Als niet opgegeven, wordt dezelfde naam
        als het MIDI-bestand gebruikt maar met de extensie .pdf.
    titel : str, optioneel
        Titel bovenaan elke PDF-pagina.  Als niet opgegeven, wordt de
        bestandsnaam (zonder extensie) gebruikt.

    Returns
    -------
    str
        Pad naar de gegenereerde PDF.

    Raises
    ------
    ValueError
        Als het MIDI-bestand geen noten bevat.

    Implementatiedetails
    ---------------------
    1. Parseer MIDI → verzamel events: (start_beat, duur, midi_nr, stem_idx)
       Elke noot wordt opgeslagen als een 4-tuple.  Akkoorden worden
       uitgeplooid tot individuele noten (elk accordlid krijgt zijn eigen
       rechthoek in de piano-roll).

    2. Bereken globale grenzen:
       t_min, t_max  : vroegste en laatste tijdstip (in beats)
       n_min, n_max  : laagste en hoogste MIDI-nootnummer (+/- 1 marge)
       n_parts       : aantal stemmen in het MIDI-bestand

    3. Maak tab10-kleurpalet:
       matplotlib's tab10 colormap geeft 10 visueel onderscheidbare kleuren.
       Bij meer dan 10 stemmen worden kleuren hergebruikt (modulo 10).

    4. Genereer pagina's in een lus:
       Elke pagina beslaat [t_cursor, t_cursor + BEATS_PER_PAGINA].
       Noten die (gedeeltelijk) binnen dit bereik vallen worden getekend.
       Noten die een paginagrens overschrijden worden aan het pagina-einde
       afgeknipt (visueel, niet in de data).

    5. Aslabels:
       Y-as: nootnamen (bijv. "C4", "G#3") op elke MIDI-nootpositie
       X-as: maatnummer (beat / 4, afgerond, 1-geïndexeerd)

    Voorbeeld
    ---------
    >>> pad = midi_naar_pdf(
    ...     "Uitvoer/BWV_772_voorspeld.mid",
    ...     uitvoer_pad="Uitvoer/BWV_772_voorspeld.pdf",
    ...     titel="BWV 772 – LSTM Voorspelling"
    ... )
    PDF opgeslagen: Uitvoer/BWV_772_voorspeld.pdf  (4 pagina's)
    """
    # ── Standaardwaarden voor optionele parameters ────────────────────────────
    if uitvoer_pad is None:
        # Vervang de MIDI-extensie door .pdf in dezelfde map
        uitvoer_pad = os.path.splitext(midi_pad)[0] + ".pdf"
    if titel is None:
        titel = os.path.splitext(os.path.basename(midi_pad))[0]

    # ── Parseer het MIDI-bestand ──────────────────────────────────────────────
    stuk = converter.parse(midi_pad)

    # Verzamel alle notengebeurtenissen met hun tijdstip, duur, pitch en stem
    # Format: (start_beat, duur_beats, midi_nootnummer, stem_index)
    events: list[tuple[float, float, int, int]] = []

    for stem_idx, deel in enumerate(stuk.parts):
        for el in deel.flatten().notes:
            # el.offset = absolute positie in het stuk (quarterLength eenheden)
            # el.duration.quarterLength = duur van de noot
            start = float(el.offset)
            duur  = float(el.duration.quarterLength)

            if isinstance(el, m21note.Note):
                # Enkelvoudige noot
                events.append((start, duur, el.pitch.midi, stem_idx))

            elif isinstance(el, m21chord.Chord):
                # Akkoord: plooi elk lid uit tot een aparte event
                # (elk accordlid staat als eigen rechthoek in de piano-roll)
                for n in el.notes:
                    events.append((start, duur, n.pitch.midi, stem_idx))

    # Controleer of er daadwerkelijk noten zijn gevonden
    if not events:
        raise ValueError(f"Geen noten gevonden in '{midi_pad}'")

    # ── Bereken globale temporele en tonale grenzen ───────────────────────────
    t_max   = max(e[0] + e[1] for e in events)   # laatste noot eindtijdstip
    t_min   = min(e[0] for e in events)           # vroegste noot starttijdstip
    n_min   = min(e[2] for e in events) - 1       # laagste noot - 1 marge
    n_max   = max(e[2] for e in events) + 1       # hoogste noot + 1 marge
    n_parts = max(e[3] for e in events) + 1       # aantal unieke stemmen

    # ── Kleurenpalet per stem ─────────────────────────────────────────────────
    # tab10 geeft 10 kwalitatief onderscheidbare kleuren (Tableau palette).
    # Ideaal voor categoriëen zoals stemmen, want kleuren zijn niet geordend.
    kleur_map = plt.get_cmap("tab10")
    kleuren   = [kleur_map(i % 10) for i in range(n_parts)]

    # ── Kleurschema (donker thema) ─────────────────────────────────────────────
    achtergrond = "#1a1a2e"   # donkerblauw — vergelijkbaar met Ableton/FL Studio
    tekst       = "#e0e0e0"   # lichtgrijs — goede contrastratio op donker
    raster      = "#2a2a4e"   # subtiel raster voor maatgrenzen en octaven

    # Zorg dat de doelmap bestaat voordat we de PDF openen
    os.makedirs(os.path.dirname(os.path.abspath(uitvoer_pad)), exist_ok=True)

    # ── Pagina-lus: genereer één pagina per BEATS_PER_PAGINA beats ───────────
    pagina_nr = 0
    t_cursor  = t_min   # begin bij het eerste noot-tijdstip

    with PdfPages(uitvoer_pad) as pdf:
        while t_cursor < t_max:
            # Bepaal het tijdsbereik voor deze pagina
            t_einde = min(t_cursor + BEATS_PER_PAGINA, t_max)

            # Filter noten die (gedeeltelijk) op deze pagina vallen:
            # een noot valt op de pagina als:
            #   start < t_einde  (begint vóór het einde van de pagina)
            #   AND start + duur > t_cursor  (eindigt ná het begin van de pagina)
            pagina_events = [
                e for e in events
                if e[0] < t_einde and e[0] + e[1] > t_cursor
            ]

            # ── Maak het figuur ───────────────────────────────────────────────
            fig, as_ = plt.subplots(figsize=(16, 9))   # liggende A4/16:9
            fig.patch.set_facecolor(achtergrond)
            as_.set_facecolor(achtergrond)

            # ── Verticale rasterlijnen op maatgrenzen (elke 4 beats) ──────────
            for maat_start in range(int(t_cursor), int(t_einde) + 1, 4):
                as_.axvline(
                    maat_start,
                    color     = raster,
                    linewidth = 0.5,
                    zorder    = 1,   # zorder=1: achter de noot-rechthoeken
                )

            # ── Horizontale rasterlijnen op C-noten (octaafgrenzen) ───────────
            # MIDI 0=C-1, 12=C0, 24=C1, ..., 60=C4, 72=C5, ...
            for midi_nr in range(n_min, n_max + 1):
                if midi_nr % 12 == 0:   # alleen op C-noten
                    as_.axhline(
                        midi_nr,
                        color     = raster,
                        linewidth = 0.8,
                        linestyle = "--",   # gestippeld voor subtiele octaafmarkering
                        zorder    = 1,
                    )

            # ── Noot-rechthoeken ──────────────────────────────────────────────
            for start, duur, midi_nr, stem_idx in pagina_events:
                # Knip de rechthoek af aan de paginagrenzen
                # (een noot die een pagina overschrijdt wordt visueel afgeknipt)
                x       = max(start, t_cursor)          # begin niet vóór paginabegin
                breedte = min(start + duur, t_einde) - x  # eindig niet ná pagina-einde

                # Centreer de rechthoek verticaal op het MIDI-nootnummer.
                # Hoogte 0.85 (< 1.0) geeft een kleine spatie tussen aangrenzende
                # noten op halve-stap afstand — vergelijkbaar met pianotoetsen.
                rect = Rectangle(
                    (x, midi_nr - 0.45),   # (x, y) linksboven (licht naar beneden)
                    breedte, 0.85,          # (breedte, hoogte)
                    facecolor = kleuren[stem_idx],
                    edgecolor = "none",     # geen rand voor cleaner uiterlijk
                    alpha     = 0.9,        # lichte transparantie
                    zorder    = 2,          # vóór het raster
                )
                as_.add_patch(rect)

            # ── Y-as: nootnamen ───────────────────────────────────────────────
            # Formaat: nootnaam + octaafnummer (bijv. "C4", "G#3")
            # Octaafnummer = MIDI-nr // 12 - 1 (MIDI 60 = C4, octaaf 4)
            noten_bereik = range(n_min, n_max + 1)
            as_.set_yticks(list(noten_bereik))
            as_.set_yticklabels(
                [f"{NOTE_NAMEN[n % 12]}{n // 12 - 1}" for n in noten_bereik],
                fontsize = 7,
                color    = tekst,
            )

            # ── X-as: maatnummers ─────────────────────────────────────────────
            # Tick-posities op elke 4 beats; label = maatnummer (1-geïndexeerd)
            maatpunten = list(range(int(t_cursor), int(t_einde) + 1, 4))
            as_.set_xticks(maatpunten)
            as_.set_xticklabels(
                [str(int(m // 4) + 1) for m in maatpunten],
                color    = tekst,
                fontsize = 9,
            )

            # ── Grenswaarden en labels ────────────────────────────────────────
            as_.set_xlim(t_cursor, t_einde)
            as_.set_ylim(n_min - 0.5, n_max + 0.5)
            as_.set_xlabel("Maat", color=tekst, fontsize=10)

            # Kleur de randen van de as-box
            for spine in as_.spines.values():
                spine.set_edgecolor(tekst)
            as_.tick_params(colors=tekst)

            # Paginatitel (stukstitel + paginanummer)
            pagina_nr += 1
            as_.set_title(
                f"{titel}  –  Pagina {pagina_nr}",
                color     = tekst,
                fontsize  = 13,
                fontweight= "bold",
            )

            # ── Legenda bij meerdere stemmen ───────────────────────────────────
            # Toon alleen een legenda als er meer dan één stem is,
            # anders is het overbodig.
            if n_parts > 1:
                legenda_handles = [
                    plt.Rectangle((0, 0), 1, 1, color=kleuren[i])
                    for i in range(n_parts)
                ]
                as_.legend(
                    legenda_handles,
                    [f"Stem {i + 1}" for i in range(n_parts)],
                    facecolor  = achtergrond,
                    labelcolor = tekst,
                    loc        = "upper right",
                    fontsize   = 8,
                )

            # ── Sla pagina op in de PDF ───────────────────────────────────────
            plt.tight_layout()
            pdf.savefig(fig, facecolor=achtergrond)
            plt.close(fig)   # geheugen vrijgeven (elke pagina = apart figuur)

            # Ga naar het volgende tijdsbereik
            t_cursor = t_einde

    # Geef terug en rapporteer resultaat
    meervoud = "s" if pagina_nr != 1 else ""
    print(f"PDF opgeslagen: {uitvoer_pad}  ({pagina_nr} pagina{meervoud})")
    return uitvoer_pad
