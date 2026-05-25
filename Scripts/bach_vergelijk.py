"""
bach_vergelijk.py — MIDI-verwerking, melodiegeneratie en statistische vergelijking
===================================================================================

Dit module biedt alle functies voor:
  1. MIDI-bestanden inlezen en opsplitsen in seed en vervolg (op maatbasis).
  2. Melodievervolg genereren via een getraind PyTorch-model (temperature sampling).
  3. Gegenereerde melodieën exporteren naar MIDI-bestanden.
  4. Statistische vergelijking tussen origineel en AI-gegenereerde melodie.

Workflow-overzicht
------------------
  MIDI-bestand
      │
      ▼ lees_midi_met_maten()
  seed_events, rest_events      ← maatgebaseerde splitsing
      │
      ▼ voorspel()
  voorspeld: list[int]          ← nootindices via temperature sampling
      │
      ▼ exporteer_midi()
  seed.mid, voorspeld.mid, origineel.mid
      │
      ▼ vergelijk()
  statistieken + 5-paneelsgrafiek

Temperature Sampling
--------------------
Bij het genereren selecteert het model niet altijd de meest waarschijnlijke
volgende noot (dat geeft saaie herhalingen), maar samplet het uit een
kansverdelingen. De 'temperature' T bepaalt hoe willekeurig:

  p_i = exp(log(p_i) / T) / Σ exp(log(p_j) / T)

  T < 1.0 → scherper (meer conservatief, voorspelbaar)
  T = 1.0 → ongewijzigde modelkansen
  T > 1.0 → vlakker (meer willekeurig, experimenteel)
"""

import os
import numpy as np                  # efficiënte array-bewerkingen
import torch                        # deep learning framework

import matplotlib                   # plotbibliotheek
matplotlib.use("Agg")               # headless backend: geen GUI-venster
import matplotlib.pyplot as plt

from music21 import (
    converter,          # MIDI/MusicXML inlezen
    stream,             # muzikale streamobjecten (Score, Part)
    note  as m21note,   # Noot- en Akkoordklassen
    chord as m21chord,  # Akkoordklasse (apart in music21 v10+)
    tempo,              # MetronomeMark voor tempo-aanduiding
)

# Compound-token helpers (gedeeld schema met LSTM en MaatTransformer)
from bach_maat_data import noot_naar_token, token_naar_noot, VOCAB_SIZE


# ── PDF-bladmuziek genereren ──────────────────────────────────────────────────

def schrijf_pdf(s: "stream.Score", midi_pad: str) -> str | None:
    """
    Genereer een PDF-bladmuziek naast een MIDI-bestand.

    Probeert twee methoden in volgorde:

    **Methode 1 — Verovio + svglib + reportlab** (geen externe tools nodig):
      1. Score → tijdelijk MusicXML-bestand
      2. Verovio rendert MusicXML → SVG (één per pagina)
      3. svglib converteert elke SVG naar een ReportLab Drawing
      4. reportlab combineert de pagina's tot één PDF

    **Methode 2 — music21 + MuseScore / LilyPond** (als methode 1 faalt):
      Roept ``s.write('musicxml.pdf', ...)`` of ``s.write('lily.pdf', ...)``
      aan — vereist dat MuseScore of LilyPond geïnstalleerd is.

    Installatie (methode 1, eenmalig):
    -----------------------------------
    ``pip install verovio svglib reportlab``
    — geen GUI-programma nodig, werkt headless op Windows/Linux/Mac.

    Parameters
    ----------
    s : stream.Score
        Het opgebouwde music21 Score-object (identiek aan het MIDI-object).
    midi_pad : str
        Pad naar het bijbehorende MIDI-bestand.  De PDF krijgt dezelfde
        bestandsnaam met de extensie ``.pdf``.

    Returns
    -------
    str | None
        Pad naar de gegenereerde PDF, of ``None`` als beide methoden faalden.
    """
    import tempfile

    basis   = os.path.splitext(midi_pad)[0]
    pdf_pad = basis + ".pdf"

    # ── Methode 1: Verovio → SVG → PDF (puur Python, geen externe tools) ──────
    try:
        import verovio                          # MusicXML → SVG
        from svglib.svglib import svg2rlg       # SVG → ReportLab drawing
        from reportlab.pdfgen import canvas as rl_canvas
        from reportlab.lib.pagesizes import A4
        from reportlab.graphics import renderPDF

        # Schrijf Score naar een tijdelijk MusicXML-bestand
        with tempfile.NamedTemporaryFile(
            suffix=".xml", delete=False, mode="w", encoding="utf-8"
        ) as xml_f:
            xml_pad = xml_f.name

        try:
            s.write("musicxml", fp=xml_pad)

            # Verovio-instellingen: A4-formaat (eenheden = 0.1 mm)
            tk = verovio.toolkit()
            tk.setOptions({
                "pageWidth":  2100,   # 210 mm × 10
                "pageHeight": 2970,   # 297 mm × 10
                "scale":      35,     # 35% → goed leesbare noten op A4
                "footer":     "none",
                "header":     "none",
            })
            tk.loadFile(xml_pad)
            n_pag = tk.getPageCount()

            pag_b, pag_h = A4   # pagina-afmetingen in ReportLab-punten (72 dpi)

            c = rl_canvas.Canvas(pdf_pad, pagesize=A4)

            for pag_nr in range(1, n_pag + 1):
                svg_data = tk.renderToSVG(pag_nr)

                # Sla SVG tijdelijk op (svglib leest een bestandspad)
                with tempfile.NamedTemporaryFile(
                    suffix=".svg", delete=False, mode="w", encoding="utf-8"
                ) as svg_f:
                    svg_f.write(svg_data)
                    svg_tmp = svg_f.name

                try:
                    tekening = svg2rlg(svg_tmp)
                    if tekening and tekening.width > 0 and tekening.height > 0:
                        # Schaal zodat de tekening op A4 past (behoud aspect ratio)
                        schaal = min(pag_b / tekening.width, pag_h / tekening.height)
                        tekening.width   *= schaal
                        tekening.height  *= schaal
                        tekening.transform = (schaal, 0, 0, schaal, 0, 0)
                        # Teken links-boven op de pagina (RL-coördinaten: Y = 0 onderaan)
                        renderPDF.draw(tekening, c, x=0, y=pag_h - tekening.height)
                    c.showPage()
                finally:
                    try: os.unlink(svg_tmp)
                    except OSError: pass

            c.save()

        finally:
            try: os.unlink(xml_pad)
            except OSError: pass

        if os.path.exists(pdf_pad):
            print(f"  PDF:       {pdf_pad}")
            return pdf_pad

    except ImportError:
        pass   # verovio of svglib niet geïnstalleerd → probeer methode 2
    except Exception as e:
        print(f"  ⚠  PDF (verovio) mislukt: {e}")

    # ── Methode 2: music21 + MuseScore of LilyPond ────────────────────────────
    for fmt in ("musicxml.pdf", "lily.pdf"):
        try:
            resultaat = s.write(fmt, fp=basis)
            werkelijk = str(resultaat) if resultaat else pdf_pad
            if not os.path.exists(werkelijk) and os.path.exists(pdf_pad):
                werkelijk = pdf_pad
            if os.path.exists(werkelijk):
                print(f"  PDF:       {werkelijk}")
                return werkelijk
        except Exception:
            continue

    print(
        f"  ⚠  Geen PDF voor '{os.path.basename(midi_pad)}'. "
        "Zorg dat 'verovio' en 'svglib' beschikbaar zijn "
        "(pip install verovio svglib)."
    )
    return None


# ── MIDI inlezen ──────────────────────────────────────────────────────────────

def lees_midi_met_maten(
    midi_pad: str,
    aantal_seed_maten: int = 4,
    alle_stemmen: bool = False,
) -> tuple[list[int], list[int], list[int], list[tuple], list[tuple]]:
    """
    Lees een MIDI-bestand en splits het op maatbasis in seed en vervolg.

    De splitsing werkt als volgt:
      - Maten 1..N    → seed (geeft het AI-model als startcontext)
      - Maten N+1..eind → vervolg (vergelijkingspunt voor statistieken)

    Sopraanstem als seed
    --------------------
    Standaard (`alle_stemmen=False`) worden **alleen de sopraannoten** (stem 0)
    uit het MIDI-bestand als seed meegegeven.  Dit sluit aan op het trainen
    van het model uitsluitend op sopraandata: de seed en de trainingsdata
    zijn dan van dezelfde soort.

    Als `alle_stemmen=True` en het stuk meerdere stemmen (parts) heeft,
    worden de events van alle stemmen gecombineerd.
    De referentiestem (stem 0) bepaalt de maatgrenzen.

    Terugvalstrategie
    -----------------
    Als het MIDI-bestand geen maatnummers bevat, vallen we terug op een
    platte noten-reeks waarbij het eerste kwart als seed dient.

    Parameters
    ----------
    midi_pad : str
        Pad naar het MIDI-bestand.
    aantal_seed_maten : int
        Aantal maten dat als seed/startpunt dient (standaard 4).
    alle_stemmen : bool
        False: alleen sopraanstem (parts[0]) als seed.  **Standaard.**
        True:  alle stemmen gecombineerd (meerstemming).

    Returns
    -------
    seed_noten : list[int]
        MIDI-noten van stem 0 in de seed-sectie (voor LSTM/Transformer).
    rest_noten : list[int]
        MIDI-noten van stem 0 in het vervolggedeelte (vergelijking).
    alle_noten : list[int]
        seed_noten + rest_noten aaneengesloten.
    seed_events : list[tuple]
        (midi_nr, duur) of (midi_nr, duur, offset) voor de seed.
    rest_events : list[tuple]
        (midi_nr, duur) of (midi_nr, duur, offset) voor het vervolg.
    """
    # Laad het MIDI-bestand: music21 parseert automatisch het MIDI-formaat
    stuk = converter.parse(midi_pad)
    if not stuk.parts:
        raise ValueError(f"Geen stemmen (parts) gevonden in: {midi_pad}")

    # Stem 0 (Sopraan of melodiestem) bepaalt de maatstructuur
    ref_deel = stuk.parts[0]

    # Verzamel alle maten die daadwerkelijk noten bevatten
    # Maat 0 is de anacruse (opmaatmaat) — sla deze over
    ref_maten = [
        m for m in ref_deel.getElementsByClass("Measure")
        if m.number != 0 and len(list(m.notes)) > 0
    ]

    # ── Hulpfuncties ───────────────────────────────────────────────────────────

    def _events_enkelstem(maat_lijst: list) -> list[tuple[int, float]]:
        """Extraheer (midi_nr, duur) events uit een lijst van maten, één stem."""
        events = []
        for maat in maat_lijst:
            for el in maat.recurse().notes:
                if isinstance(el, m21note.Note):
                    events.append((el.pitch.midi, float(el.duration.quarterLength)))
                elif isinstance(el, m21chord.Chord):
                    # Akkoord → hoogste noot (melodiestem)
                    midi = max(n.pitch.midi for n in el.notes)
                    events.append((midi, float(el.duration.quarterLength)))
        return events

    def _events_meerstemmen(offset_start: float, offset_einde: float) -> list[tuple]:
        """
        Extraheer (midi_nr, duur, relatieve_offset) events uit alle stemmen
        binnen het opgegeven tijdbereik [offset_start, offset_einde).

        De relatieve offset is t.o.v. offset_start zodat seed-events
        altijd bij offset 0 beginnen.
        """
        tijdlijn: list[tuple[float, int, float]] = []   # (abs_offset, pitch, duur)

        for deel in stuk.parts:
            for el in deel.flatten().notes:
                el_offset = float(el.offset)
                # Alleen noten binnen het opgegeven bereik
                if offset_start <= el_offset < offset_einde:
                    if isinstance(el, m21note.Note):
                        tijdlijn.append((el_offset, el.pitch.midi,
                                         float(el.duration.quarterLength)))
                    elif isinstance(el, m21chord.Chord):
                        # Elke noot van het akkoord als apart event
                        for n in el.notes:
                            tijdlijn.append((el_offset, n.pitch.midi,
                                             float(el.duration.quarterLength)))

        # Sorteer op offset (tijdsvolgorde), dan op pitch aflopend (hogere noten eerst)
        tijdlijn.sort(key=lambda x: (x[0], -x[1]))

        # Maak offset relatief t.o.v. het begin van het bereik
        return [
            (pitch, dur, abs_off - offset_start)
            for abs_off, pitch, dur in tijdlijn
        ]

    # ── Hoofd-extractielogica ──────────────────────────────────────────────────

    if ref_maten:
        # Normaal geval: maatnummers aanwezig
        seed_ref = ref_maten[:aantal_seed_maten]    # eerste N maten
        rest_ref = ref_maten[aantal_seed_maten:]    # resterende maten

        if alle_stemmen and len(stuk.parts) > 1:
            # Meerstemmen: gebruik offset-bereiken van de referentiestem
            def _bereik(maat_lijst):
                """Geeft (start_offset, einde_offset) van een maatlijst."""
                if not maat_lijst:
                    return 0.0, 0.0
                start = float(maat_lijst[0].offset)
                einde = float(maat_lijst[-1].offset) + float(
                    maat_lijst[-1].barDuration.quarterLength
                )
                return start, einde

            s_start, s_einde = _bereik(seed_ref)
            r_start, r_einde = _bereik(rest_ref)

            seed_events = _events_meerstemmen(s_start, s_einde)
            rest_events = _events_meerstemmen(r_start, r_einde)

        else:
            # Enkelstem: eenvoudiger extractie uit stem 0
            seed_events = _events_enkelstem(seed_ref)
            rest_events = _events_enkelstem(rest_ref)

    else:
        # Terugval: geen maatnummers — platte noten-reeks
        alle_flat = []
        for el in ref_deel.flatten().notes:
            if isinstance(el, m21note.Note):
                alle_flat.append((el.pitch.midi, float(el.duration.quarterLength)))
            elif isinstance(el, m21chord.Chord):
                for n in el.notes:
                    alle_flat.append((n.pitch.midi, float(el.duration.quarterLength)))

        # Eerste kwart als seed
        grens = max(1, len(alle_flat) // 4)
        seed_events = alle_flat[:grens]
        rest_events = alle_flat[grens:]

    # Melodienoten (alleen MIDI-getallen) voor noot-niveau modellen (LSTM/Transformer)
    seed_noten = [e[0] for e in _events_enkelstem(
        ref_maten[:aantal_seed_maten] if ref_maten else []
    )]
    rest_noten = [e[0] for e in _events_enkelstem(
        ref_maten[aantal_seed_maten:] if ref_maten else []
    )]

    print(f"MIDI geladen: seed={len(seed_events)} events | vervolg={len(rest_events)} events")
    return seed_noten, rest_noten, seed_noten + rest_noten, seed_events, rest_events


# ── Melodiegeneratie ──────────────────────────────────────────────────────────

def voorspel(
    model,
    seed_events: list[tuple[int, float]],
    n2i=None,          # niet meer gebruikt; bewaard voor achterwaartse compatibiliteit
    i2n=None,          # niet meer gebruikt
    venster: int = 30,
    lengte: int | None = None,
    rest_noten=None,
    temperature: float = 0.8,
    top_k: int = 0,
) -> list[tuple[int, float]]:
    """
    Genereer een melodievervolg via autoregressive temperature sampling.

    Compound tokens
    ---------------
    Het model werkt met compound tokens die toonhoogte én duur coderen:

        token = NOTE_OFFSET + pitch * N_DUR + dur_idx

    De seed ``seed_events`` wordt als ``(pitch, duur)``-tuples meegegeven
    en intern omgezet naar compound tokens.  De gegenereerde tokens worden
    terug gedecodeerd naar ``(pitch, duur)``-tuples, zodat het ritme
    volledig door het model bepaald wordt — niet meer als nabewerking.

    Autoregressive generatie
    ------------------------
    token(V+1) wordt voorspeld op basis van tokens 1..V.
    Elke stap voegt het nieuwe token aan de context toe.

    Parameters
    ----------
    model
        Getraind PyTorch-model (BachLSTM of BachTransformer).
    seed_events : list[tuple[int, float]]
        Startnoten als ``(midi_pitch, quarterLength)``-tuples.
        Afkomstig van ``lees_midi_met_maten()`` (seed_events).
    n2i, i2n
        Niet meer gebruikt (compound tokens zijn deterministisch).
        Bewaard voor achterwaartse compatibiliteit.
    venster : int
        Contextlengte (aantal tokens achteruit).
    lengte : int, optional
        Aantal te genereren noten.  Standaard: ``len(rest_noten)``.
    rest_noten
        Origineel vervolg — bepaalt lengte als ``lengte`` niet opgegeven.
    temperature : float
        Samplingtemperatuur (0.1–2.0).
    top_k : int
        Top-K filtering (0 = uitgeschakeld).

    Returns
    -------
    list[tuple[int, float]]
        Gegenereerde noten als ``(midi_pitch, quarterLength)``-tuples.
        Zowel toonhoogte als duur worden door het model bepaald.
    """
    # Bepaal generatielengte
    if lengte is None:
        if rest_noten:
            # rest_noten kan list[int] of list[tuple] zijn
            lengte = len(rest_noten)
        else:
            lengte = 50

    # Converteer seed naar compound tokens
    # seed_events kan (pitch, dur) of (pitch, dur, offset) zijn
    huidig = [noot_naar_token(int(ev[0]), float(ev[1])) for ev in seed_events]

    # Vul aan tot vensterlengte door herhaling als de seed te kort is
    if not huidig:
        huidig = [noot_naar_token(60, 1.0)]   # middel-C kwartnoot als fallback
    while len(huidig) < venster:
        huidig = huidig + huidig
    huidig = huidig[-venster:]

    device = next(model.parameters()).device
    model.eval()

    gegenereerd: list[tuple[int, float]] = []

    for _ in range(lengte):
        invoer = torch.tensor([huidig[-venster:]], dtype=torch.long).to(device)

        with torch.no_grad():
            logits = model(invoer)   # (1, VOCAB_SIZE)

        prob = torch.softmax(logits[0], dim=-1).cpu().numpy().astype(np.float64)

        # ── Temperature scaling ────────────────────────────────────────────────
        log_p  = np.log(prob + 1e-10) / temperature
        log_p -= np.max(log_p)
        exp_p  = np.exp(log_p)
        prob_t = exp_p / exp_p.sum()

        # ── Top-K filtering ────────────────────────────────────────────────────
        if top_k > 0 and top_k < len(prob_t):
            idx_top = np.argsort(prob_t)[::-1]
            masker  = np.zeros_like(prob_t)
            masker[idx_top[:top_k]] = prob_t[idx_top[:top_k]]
            prob_t = masker / masker.sum()

        keuze = int(np.random.choice(len(prob_t), p=prob_t))

        # Decodeer compound token → (pitch, duur)
        pitch, duur = token_naar_noot(keuze)
        gegenereerd.append((pitch, duur))
        huidig.append(keuze)

    return gegenereerd


# ── MIDI exporteren ───────────────────────────────────────────────────────────

def exporteer_midi(
    seed_events: list[tuple],
    voorspeld_noten: list[int],
    origineel_noten: list[int],
    uitvoer_prefix: str,
    rest_events: list[tuple] | None = None,
) -> dict[str, str]:
    """
    Schrijf drie MIDI-bestanden: seed, voorspelling en origineel.

    De drie bestanden maken directe vergelijking mogelijk:
      - *_seed.mid:      Alleen de seed-sectie (identiek voor alle modellen).
      - *_voorspeld.mid: Seed + AI-generatie (wat het model toevoegde).
      - *_origineel.mid: Seed + origineel vervolg (de "facit").

    Ritmisch template
    -----------------
    Als `rest_events` opgegeven is, erven de voorspelde en originele noten
    hun duren van het origineel. Zonder template krijgen alle gegenereerde
    noten een standaard kwartnootduur (0.5 slagen).

    Multi-stem events
    -----------------
    Events met drie elementen (midi, duur, offset) worden op de juiste
    absolute tijdspositie in de stream geplaatst. Tweevoudige events
    (midi, duur) worden sequentieel toegevoegd.

    Parameters
    ----------
    seed_events : list[tuple]
        (midi, duur) of (midi, duur, offset) tuples van de seed.
    voorspeld_noten : list[int]
        Door het model gegenereerde MIDI-nootgetallen.
    origineel_noten : list[int]
        Originele vervolgnotengetallen voor vergelijking.
    uitvoer_prefix : str
        Bestandsprefix; er worden drie bestanden aangemaakt.
    rest_events : list[tuple], optional
        Originele events met duurinformatie als ritmisch template.

    Returns
    -------
    dict[str, str]
        {'seed': pad, 'voorspeld': pad, 'origineel': pad}
    """

    def _schrijf(events: list[tuple], pad: str) -> str:
        """Interne helper: schrijf een lijst events naar één MIDI-bestand.

        Geeft het daadwerkelijk gebruikte pad terug (kan afwijken van `pad`
        als het bestand vergrendeld was en een timestamp-suffix nodig was).
        """
        s    = stream.Score()
        deel = stream.Part()
        deel.insert(0, tempo.MetronomeMark(number=90))   # 90 BPM standaard

        # Controleer elk event afzonderlijk: 3-tuple heeft offset, 2-tuple niet.
        # Dit maakt de functie robuust voor gemengde lijsten (seed=3-tuple,
        # gegenereerd=2-tuple) die kunnen ontstaan bij multi-stem MIDI.
        for ev in events:
            if len(ev) >= 3:
                midi_nr, duur, offs = int(ev[0]), float(ev[1]), float(ev[2])
                n = m21note.Note()
                n.pitch.midi = midi_nr
                n.duration.quarterLength = duur
                deel.insert(offs, n)   # absolute tijdspositie
            else:
                midi_nr, duur = int(ev[0]), float(ev[1])
                n = m21note.Note()
                n.pitch.midi = midi_nr
                n.duration.quarterLength = duur
                deel.append(n)   # sequentieel na vorige noot

        s.append(deel)

        # Probeer te schrijven; als het bestand vergrendeld is (bijv. open in
        # een MIDI-speler), gebruik dan een alternatieve naam met tijdstempel.
        try:
            s.write("midi", fp=pad)
            gebruikt_pad = pad
        except PermissionError:
            from datetime import datetime
            stam  = os.path.splitext(pad)
            alt   = f"{stam[0]}_{datetime.now().strftime('%H%M%S')}{stam[1]}"
            s.write("midi", fp=alt)
            print(f"  ⚠ '{os.path.basename(pad)}' vergrendeld — opgeslagen als '{os.path.basename(alt)}'")
            gebruikt_pad = alt

        # Genereer ook bladmuziek als PDF
        schrijf_pdf(s, gebruikt_pad)
        return gebruikt_pad

    # Schrijf seed-bestand (alleen de seed-noten)
    seed_pad = _schrijf(seed_events, f"{uitvoer_prefix}_seed.mid")

    # Normaliseer voorspeld_noten: accepteer zowel list[int] als list[(pitch, duur)]
    # MaatTransformer geeft (pitch, duur) terug; LSTM geeft int terug.
    if voorspeld_noten and isinstance(voorspeld_noten[0], (list, tuple)):
        _vn_duren    = [float(e[1]) for e in voorspeld_noten]
        voorspeld_noten = [int(e[0]) for e in voorspeld_noten]
    else:
        _vn_duren = None

    # Normaliseer origineel_noten op dezelfde manier
    if origineel_noten and isinstance(origineel_noten[0], (list, tuple)):
        origineel_noten = [int(e[0]) for e in origineel_noten]

    # Bepaal of seed-events offset-informatie bevatten (3-tuples)
    # Als dat zo is, moeten voorspeld_events ook 3-tuples zijn zodat
    # _schrijf consistent kan werken (geen mix van 2- en 3-tuples).
    heeft_offset = bool(seed_events and len(seed_events[0]) >= 3)

    # Bepaal het startpunt (offset) voor de gegenereerde noten:
    # direct aansluitend op de seed (= max(offset + duur) van seed-events)
    if heeft_offset and seed_events:
        start_offs = max(float(e[2]) + float(e[1]) for e in seed_events)
    else:
        start_offs = 0.0

    # Bepaal ritmische duren voor de gegenereerde/originele noten
    # Strategie: neem de duur van de eerste (hoogste) noot per tijdstap
    if rest_events and len(rest_events[0]) >= 3:
        # Multi-stem events: groepeer op offset, neem duur van eerste event
        duren_per_offset: dict[float, float] = {}
        for ev in rest_events:
            offs = float(ev[2])
            if offs not in duren_per_offset:
                duren_per_offset[offs] = float(ev[1])
        duren = [duren_per_offset[o] for o in sorted(duren_per_offset)]
    elif rest_events:
        # Enkelstem events: neem de duur van elk event direct
        duren = [float(e[1]) for e in rest_events]
    else:
        duren = []   # geen template — gebruik standaard

    standaard_duur = 0.5   # fallback kwartnoot als er geen template is

    if heeft_offset:
        # Seed heeft offsets → genereer ook 3-tuples met sequentiële offsets
        def _maak_events_met_offset(noten, duren_lijst, start):
            events_uit = []
            o = start
            for i, n in enumerate(noten):
                d = duren_lijst[i % len(duren_lijst)] if duren_lijst else standaard_duur
                events_uit.append((int(n), d, o))
                o += d
            return events_uit

        voorspeld_events = _maak_events_met_offset(voorspeld_noten, _vn_duren or duren, start_offs)
        # Voor origineel: gebruik rest_events als beschikbaar, anders origineel_noten
        if rest_events:
            orig_pitches = [int(rest_events[i][0])
                            for i in range(min(len(origineel_noten), len(rest_events)))]
        else:
            orig_pitches = [int(n) for n in origineel_noten]
        origineel_events = _maak_events_met_offset(orig_pitches, duren, start_offs)
    elif _vn_duren or duren:
        # Enkelstem: 2-tuples; gebruik eigen durations als beschikbaar
        _d = _vn_duren or duren
        voorspeld_events = [
            (n, _d[i % len(_d)]) for i, n in enumerate(voorspeld_noten)
        ]
        if rest_events and duren:
            # Originele duren beschikbaar via rest_events
            origineel_events = [
                (int(rest_events[i][0]), duren[i % len(duren)])
                for i in range(min(len(origineel_noten), len(rest_events)))
            ]
        else:
            # rest_events ontbreekt of duren is leeg:
            # gebruik origineel_noten rechtstreeks met standaard duur als fallback
            _od = duren if duren else [standaard_duur]
            origineel_events = [
                (int(n[0]) if isinstance(n, (list, tuple)) else int(n),
                 _od[i % len(_od)])
                for i, n in enumerate(origineel_noten)
            ]
    else:
        voorspeld_events = [(n, standaard_duur) for n in voorspeld_noten]
        origineel_events = [(n, standaard_duur) for n in origineel_noten]

    # Schrijf het voorspelde MIDI: seed + AI-generatie
    voorspeld_pad = _schrijf(seed_events + voorspeld_events,
                             f"{uitvoer_prefix}_voorspeld.mid")

    # Schrijf het originele MIDI: seed + origineel vervolg
    origineel_pad = _schrijf(seed_events + origineel_events,
                             f"{uitvoer_prefix}_origineel.mid")

    print(f"MIDI-bestanden opgeslagen:")
    print(f"  Seed:      {seed_pad}")
    print(f"  AI:        {voorspeld_pad}")
    print(f"  Origineel: {origineel_pad}")

    return {"seed": seed_pad, "voorspeld": voorspeld_pad, "origineel": origineel_pad}


# ── Statistische vergelijking ─────────────────────────────────────────────────

def vergelijk(
    seed_noten: list[int],
    origineel: list[int],
    voorspeld: list[int],
    uitvoer_prefix: str,
) -> dict[str, float]:
    """
    Bereken statistische maatstaven en sla een vijfdelige vergelijkingsgrafiek op.

    Maatstaven
    ----------
    1. Exacte overeenkomst (%):
       Percentage noten waarbij AI en origineel exact dezelfde MIDI-noot hebben.
       Hoge waarde = het model reproduceert veel noten exact.

    2. Gemiddelde afwijking (halve tonen):
       Gemiddelde absolute afstand in semitonen. Kleiner = beter.
       < 2.0 halve tonen wordt als goed beschouwd.

    3. Binnen 1 halve toon (%):
       Noten waarbij AI en origineel maximaal 1 semitoon van elkaar liggen.

    4. Binnen 2 halve tonen (%):
       Noten binnen 2 semitonen (kleine terts).

    5. Interval-overeenkomst (%):
       Percentage noot-naar-noot intervalstappen die identiek zijn.
       Meet of het model dezelfde melodische beweging maakt.

    6. Richting-overeenkomst (%):
       Percentage stappen waarbij AI en origineel dezelfde richting bewegen
       (omhoog / gelijk / omlaag). Minder streng dan intervalovereenkomst.

    Parameters
    ----------
    seed_noten : list[int]
        Seednoten (voor de toonhoogtecontour in de grafiek).
    origineel : list[int]
        Originele vervolgnotengetallen.
    voorspeld : list[int]
        Gegenereerde notengetallen.
    uitvoer_prefix : str
        Bestandsprefix voor de PNG-grafiek.

    Returns
    -------
    dict[str, float]
        Woordenboek met alle zes maatstaven.
    """
    # Normaliseer: accepteer zowel list[int] als list[(pitch, duur)]
    if origineel and isinstance(origineel[0], (list, tuple)):
        origineel = [int(e[0]) for e in origineel]
    if voorspeld and isinstance(voorspeld[0], (list, tuple)):
        voorspeld = [int(e[0]) for e in voorspeld]

    # Kies het kortste vervolg als vergelijkingslengte
    # (model kan meer of minder noten genereren dan het origineel)
    n    = min(len(origineel), len(voorspeld))
    orig = np.array(origineel[:n])
    voor = np.array(voorspeld[:n])

    # ── Bereken alle maatstaven ────────────────────────────────────────────────

    afwijking = np.abs(orig - voor)

    exact      = float(np.mean(afwijking == 0) * 100)
    gem_afwijk = float(np.mean(afwijking))
    binnen_1   = float(np.mean(afwijking <= 1) * 100)
    binnen_2   = float(np.mean(afwijking <= 2) * 100)

    # Intervalvolgorde: verschil tussen opeenvolgende noten
    int_orig = np.diff(orig)
    int_voor = np.diff(voor)

    # Interval-overeenkomst: exact dezelfde sprong (bijv. allebei een grote terts omhoog)
    int_overeen   = float(np.mean(int_orig == int_voor) * 100) if len(int_orig) else 0.0

    # Richtingsovereenkomst: zelfde tekens (omhoog/gelijk/omlaag)
    richt_overeen = float(np.mean(np.sign(int_orig) == np.sign(int_voor)) * 100) if len(int_orig) else 0.0

    stats = {
        "exacte_overeenkomst":   exact,
        "gemiddelde_afwijking":  gem_afwijk,
        "binnen_1_halvetoon":    binnen_1,
        "binnen_2_halvetonen":   binnen_2,
        "interval_overeenkomst": int_overeen,
        "richting_overeenkomst": richt_overeen,
    }

    # Druk statistieken af
    print("\n=== Vergelijkingsstatistieken ===")
    print(f"  Exacte overeenkomst:       {exact:.1f}%")
    print(f"  Gemiddelde afwijking:      {gem_afwijk:.2f} halve tonen")
    print(f"  Binnen 1 halve toon:       {binnen_1:.1f}%")
    print(f"  Binnen 2 halve tonen:      {binnen_2:.1f}%")
    print(f"  Interval-overeenkomst:     {int_overeen:.1f}%")
    print(f"  Richting-overeenkomst:     {richt_overeen:.1f}%")

    # Maak de vijfdelige vergelijkingsgrafiek
    _maak_grafiek(seed_noten, orig, voor, afwijking, stats, uitvoer_prefix)
    return stats


def _maak_grafiek(
    seed_noten: list[int],
    orig: np.ndarray,
    voor: np.ndarray,
    afwijking: np.ndarray,
    stats: dict,
    uitvoer_prefix: str,
) -> None:
    """
    Sla een vijfdelige vergelijkingsgrafiek op als PNG.

    Panelen
    -------
    1. Toonhoogtecontour: seed (geel) + origineel (blauw) + AI (rood stippel)
       — toont visueel hoe dicht de melodieën bij elkaar liggen.
    2. Afwijking per noot: staafdiagram van |orig - AI| per tijdstap.
    3. Toonhoogteverdeling: histogram van gebruikte noten (origineel vs AI).
       — vergelijkt de algehele nootvoorkeur.
    4. Intervalverdeling: histogram van melodische sprongen.
       — vergelijkt de melodische beweeglijkheid.
    5. Scorekaart: horizontale balken per maatstaf, kleurgecodeerd.
       Groen (≥50%) — Oranje (≥25%) — Rood (<25%).

    Parameters
    ----------
    seed_noten : list[int]
        Seednoten voor paneel 1.
    orig : np.ndarray
        Originele vervolgnotengetallen.
    voor : np.ndarray
        Gegenereerde vervolgnotengetallen.
    afwijking : np.ndarray
        |orig - voor| per tijdstap.
    stats : dict
        Statistieken van vergelijk().
    uitvoer_prefix : str
        Bestandsprefix voor de PNG.
    """
    # Kleurenschema (donker thema)
    ach   = "#1a1a2e"   # achtergrond
    tekst = "#e0e0e0"   # tekst en assen
    geel  = "#ffd60a"   # seed
    blauw = "#4361ee"   # origineel
    rood  = "#f72585"   # AI-voorspelling

    fig, assen = plt.subplots(5, 1, figsize=(14, 20))
    fig.patch.set_facecolor(ach)

    # Stel donker thema in voor alle assen
    for ax in assen:
        ax.set_facecolor(ach)
        ax.tick_params(colors=tekst)
        for spine in ax.spines.values():
            spine.set_edgecolor(tekst)
        ax.xaxis.label.set_color(tekst)
        ax.yaxis.label.set_color(tekst)
        ax.title.set_color(tekst)

    # ── Paneel 1: Toonhoogtecontour ────────────────────────────────────────────
    x_seed = list(range(len(seed_noten)))
    x_orig = list(range(len(seed_noten), len(seed_noten) + len(orig)))
    assen[0].plot(x_seed, seed_noten, color=geel,  linewidth=2, label="Seed")
    assen[0].plot(x_orig, orig,       color=blauw, linewidth=2, label="Origineel")
    assen[0].plot(x_orig, voor,       color=rood,  linewidth=2, linestyle="--", label="AI")
    assen[0].set_title("Toonhoogtecontour (MIDI-nootnummer over de tijd)")
    assen[0].set_ylabel("MIDI-noot (60=C4)")
    assen[0].legend(facecolor=ach, labelcolor=tekst)

    # ── Paneel 2: Afwijking per noot ───────────────────────────────────────────
    assen[1].bar(range(len(afwijking)), afwijking, color=rood, alpha=0.8)
    assen[1].set_title("Absolute afwijking per noot (|origineel − AI| in halve tonen)")
    assen[1].set_ylabel("Halve tonen")
    assen[1].set_xlabel("Nootindex")

    # ── Paneel 3: Toonhoogteverdeling ─────────────────────────────────────────
    bins = range(40, 90)   # MIDI 40–89: E2 tot F6 (typisch Bach-bereik)
    assen[2].hist(orig, bins=bins, color=blauw, alpha=0.7, label="Origineel")
    assen[2].hist(voor, bins=bins, color=rood,  alpha=0.7, label="AI")
    assen[2].set_title("Toonhoogteverdeling (hoe vaak verschijnt elke noot?)")
    assen[2].set_xlabel("MIDI-nootnummer")
    assen[2].set_ylabel("Frequentie")
    assen[2].legend(facecolor=ach, labelcolor=tekst)

    # ── Paneel 4: Intervalverdeling ────────────────────────────────────────────
    bins_int = range(-12, 13)   # −12 (octaaf omlaag) tot +12 (octaaf omhoog)
    assen[3].hist(np.diff(orig), bins=bins_int, color=blauw, alpha=0.7, label="Origineel")
    assen[3].hist(np.diff(voor), bins=bins_int, color=rood,  alpha=0.7, label="AI")
    assen[3].set_title("Intervalverdeling (hoe groot zijn de melodische sprongen?)")
    assen[3].set_xlabel("Interval in halve tonen (negatief = omlaag, positief = omhoog)")
    assen[3].set_ylabel("Frequentie")
    assen[3].legend(facecolor=ach, labelcolor=tekst)

    # ── Paneel 5: Scorekaart ───────────────────────────────────────────────────
    labels  = [
        "Exacte overeenkomst (%)",
        "Binnen 1 halve toon (%)",
        "Binnen 2 halve tonen (%)",
        "Interval-overeenkomst (%)",
        "Richting-overeenkomst (%)",
    ]
    waarden = [
        stats["exacte_overeenkomst"],
        stats["binnen_1_halvetoon"],
        stats["binnen_2_halvetonen"],
        stats["interval_overeenkomst"],
        stats["richting_overeenkomst"],
    ]
    # Kleurcodeer op drempelwaarden: groen ≥50% / oranje ≥25% / rood <25%
    kleuren = [
        "#2dc653" if v >= 50 else "#ff9f1c" if v >= 25 else "#e63946"
        for v in waarden
    ]
    assen[4].barh(labels, waarden, color=kleuren)
    assen[4].set_xlim(0, 100)
    assen[4].set_title("Scorekaart (hoger = AI lijkt meer op origineel)")
    assen[4].set_xlabel("Score (%)")
    # Voeg procentuele labels toe aan de rechterrand van elke balk
    for i, v in enumerate(waarden):
        assen[4].text(v + 1, i, f"{v:.1f}%", va="center", color=tekst, fontsize=9)

    plt.tight_layout()

    grafiek_pad = f"{uitvoer_prefix}_grafiek.png"
    plt.savefig(grafiek_pad, dpi=150, facecolor=ach)
    plt.close()
    print(f"Vergelijkingsgrafiek opgeslagen: {grafiek_pad}")
