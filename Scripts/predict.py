#!/usr/bin/env python3
"""CLI voor maat-niveau Bach-melodiegeneratie met de MaatTransformer.

Overzicht
=========
Dit script is de command-line interface (CLI) voor het genereren van
Bach-stijl melodieën met de getrainde MaatTransformer.  Het is ontworpen
voor gebruik vanuit een terminal of vanuit het notebook, zonder dat een
grafische interface (Streamlit) nodig is.

Pipeline
--------
  MIDI-invoer
    ↓ (seed-maten extraheren)
  context-tokens
    ↓ (MaatTransformer generatie)
  gegenereerde noten
    ↓ (optioneel: vergelijken met origineel)
  statistieken + MIDI-uitvoer

Gebruik
-------
  Minimaal:
    python predict.py --input voorbeeld.mid

  Uitgebreid:
    python predict.py --input voorbeeld.mid \\
                      --seed-measures 4 \\
                      --generate-measures 8 \\
                      --temperature 0.7 \\
                      --top-k 10

  Beam search:
    python predict.py --input voorbeeld.mid --beam-search --beam-width 5

  Met vergelijking:
    python predict.py --input voorbeeld.mid --compare

  Volledig voorbeeld:
    conda activate Bach
    cd Scripts
    python predict.py --input ../data/midi/aanvulling/BWV_772.mid \\
                      --output ../data/uitvoer/BWV_772_ai.mid \\
                      --seed-measures 4 \\
                      --generate-measures 8 \\
                      --temperature 0.8 \\
                      --compare

Vereiste bestanden
------------------
  • Een getraind MaatTransformer checkpoint (standaard: data/model/maat_transformer.pt)
  • Een invoer MIDI-bestand (.mid of .midi)

Uitvoer
-------
  • <invoernaam>_ai.mid  — de gegenereerde aanvulling (seed + voorspelling)
  • (optioneel) statistieken op de terminal bij --compare

Interne module-afhankelijkheden
--------------------------------
  bach_maat_model.py  — laad_maat_model(), voorspel_meerdere_maten()
  bach_vergelijk.py   — lees_midi_met_maten()
  music21             — MIDI-export
"""

import argparse
import sys
from pathlib import Path

# Voeg de Scripts-map toe aan het Python-zoekpad zodat alle interne modules
# importeerbaar zijn, ook als dit script vanuit een andere map wordt opgeroepen.
sys.path.insert(0, str(Path(__file__).parent))

# ── Standaard bestandspaden (ten opzichte van de projectroot) ─────────────────
_SCRIPTS   = Path(__file__).parent          # map van dit script (Scripts/)
_ROOT      = _SCRIPTS.parent               # projectroot (Musicprediction/)
_MODEL_PAD = str(
    _ROOT / "data" / "model" / "maat_transformer.pt"
)   # standaardpad voor het MaatTransformer-checkpoint


# ══════════════════════════════════════════════════════════════════════════════
# Hulpfuncties (elk doet één stap in de pipeline)
# ══════════════════════════════════════════════════════════════════════════════

def _laad_model(model_pad: str):
    """Laad het MaatTransformer-model vanuit een checkpoint.

    Parameters
    ----------
    model_pad : str
        Pad naar het .pt-checkpoint bestand.

    Returns
    -------
    MaatTransformer
        Het geladen model in eval()-modus op het beste beschikbare toestel
        (XPU > CUDA > CPU).

    Rapporten
    ----------
    Drukt het aantal parameters en de architectuurafmetingen af op de
    terminal, zodat de gebruiker kan controleren of het juiste model geladen is.
    """
    from bach_maat_model import laad_maat_model

    print(f"[model] Laden: {model_pad}")
    model    = laad_maat_model(model_pad)
    n_params = sum(p.numel() for p in model.parameters())

    print(
        f"[model] {n_params:,} parameters  |  "
        f"seq_len={model.seq_len}  maat_len={model.maat_len}"
    )
    return model


def _laad_seed(midi_pad: str, n_seed_maten: int):
    """Laad een MIDI-bestand en splits in seed en origineel vervolg.

    Gebruikt lees_midi_met_maten() uit bach_vergelijk.py om:
      1. De eerste n_seed_maten als seed te extraheren.
      2. De resterende maten als "origineel vervolg" te bewaren
         (voor vergelijking via --compare).

    Parameters
    ----------
    midi_pad : str
        Pad naar het invoer-MIDI-bestand.
    n_seed_maten : int
        Aantal maten als seed voor het model.

    Returns
    -------
    seed_events : list[tuple[int, float]]
        Noten uit de seed-maten als (pitch, duur) tuples.
    rest_events : list[tuple[int, float]]
        Noten uit het originele vervolg als (pitch, duur) tuples.
        Lege lijst als het MIDI-bestand niet meer maten heeft dan de seed.
    """
    from bach_vergelijk import lees_midi_met_maten

    print(f"[data]  MIDI inlezen: {midi_pad}  ({n_seed_maten} seed-maten)")

    # lees_midi_met_maten() geeft 5 waarden terug:
    #   seed_noten   : [(pitch, duur), ...] — voor het model
    #   rest_noten   : [(pitch, duur), ...] — origineel vervolg
    #   alle_noten   : volledige melodie (seed + rest)
    #   seed_events  : [(pitch, duur, offset), ...] — met tijdstippen voor MIDI-export
    #   rest_events  : idem voor het vervolg
    seed_noten, rest_noten, _, seed_events, rest_events = \
        lees_midi_met_maten(midi_pad, n_seed_maten)

    print(
        f"[data]  Seed: {len(seed_events)} noten  |  "
        f"Origineel vervolg: {len(rest_events)} noten"
    )
    return seed_events, rest_events


def _genereer(
    model,
    seed_events: list,
    n_maten: int,
    temperature: float,
    top_k: int,
    gebruik_beam: bool,
    beam_width: int,
) -> list:
    """Genereer n_maten nieuwe maten met het MaatTransformer-model.

    Kies tussen twee inferentiemethoden:
    • Temperature sampling (gebruik_beam=False):
        Elke token wordt gesampled uit een temperatuurgeschaalde
        kansenverdeling.  Diverser en creatiever, maar minder voorspelbaar.
    • Beam search (gebruik_beam=True):
        Houdt beam_width hypothesen parallel bij en kiest de meest
        waarschijnlijke.  Muzikaal coherenter, maar minder afwisselend.

    Parameters
    ----------
    model : MaatTransformer
        Een geladen model.
    seed_events : list[tuple[int, float]]
        Seed-noten als context voor de encoder.
    n_maten : int
        Aantal te genereren maten.
    temperature : float
        Samplingtemperatuur (alleen bij gebruik_beam=False).
    top_k : int
        Top-K filtering (0 = geen; alleen bij gebruik_beam=False).
    gebruik_beam : bool
        True = beam search; False = temperature sampling.
    beam_width : int
        Breedte van de beam (alleen bij gebruik_beam=True).

    Returns
    -------
    list[tuple[int, float]]
        Platte lijst van gegenereerde noten als (pitch, duur) tuples.
    """
    from bach_maat_model import voorspel_meerdere_maten

    # Gebruiksvriendelijke omschrijving van de gekozen methode
    if gebruik_beam:
        methode = f"beam search (breedte={beam_width})"
    else:
        top_k_str = str(top_k) if top_k > 0 else "–"
        methode = f"temperature sampling (temp={temperature}, top_k={top_k_str})"

    print(f"[gen]   {n_maten} maten genereren via {methode} …")

    events = voorspel_meerdere_maten(
        model,
        seed_events,
        n_maten      = n_maten,
        temperature  = temperature,
        top_k        = top_k,
        gebruik_beam = gebruik_beam,
        beam_width   = beam_width,
    )
    print(f"[gen]   Gegenereerd: {len(events)} noten")
    return events


def _exporteer(
    seed_events: list,
    gegenereerde_events: list,
    uitvoer_pad: str,
    tempo: int = 90,
) -> None:
    """Schrijf seed + gegenereerde noten naar een MIDI-bestand.

    De seed-noten en de gegenereerde noten worden aaneengeplakt tot één
    doorlopende melodielijn.  Het MIDI-bestand bevat één stem (Part) met
    een vaste afspeelsnelheid (metronomemerk).

    Parameters
    ----------
    seed_events : list[tuple[int, float]]
        Seed-noten (worden eerst geplaatst in het MIDI-bestand).
    gegenereerde_events : list[tuple[int, float]]
        Door het model gegenereerde noten (na de seed).
    uitvoer_pad : str
        Pad voor het uitvoer-MIDI-bestand.
    tempo : int
        Afspeelsnelheid in BPM (beats per minute).  Standaard 90 BPM
        voor een rustig Bach-tempo.

    Opmerking
    ---------
    Alleen (pitch, duur) tuples zijn nodig — geen offsets.  music21 berekent
    de absolute tijdstippen zelf op basis van de duur-volgorde.
    Akkoordinformatie gaat verloren (het model genereert toch alleen melodie).
    """
    from music21 import note as m21note, stream, tempo as m21tempo

    s    = stream.Score()
    deel = stream.Part()

    # Metronomemerk instellen (afspeeltempo voor MIDI-spelers)
    deel.append(m21tempo.MetronomeMark(number=tempo))

    # Schrijf alle noten (seed + gegenereerd) in volgorde
    for midi_nr, duur in seed_events + gegenereerde_events:
        n = m21note.Note()
        n.pitch.midi             = int(midi_nr)
        n.duration.quarterLength = float(duur)
        deel.append(n)

    s.append(deel)
    s.write("midi", fp=uitvoer_pad)
    print(f"[out]   Opgeslagen: {uitvoer_pad}")


def _evalueer(
    origineel_events: list,
    gegenereerd_events: list,
) -> None:
    """Vergelijk de gegenereerde noten met het originele vervolg en druk statistieken af.

    Dit is een vereenvoudigde versie van de statistieken uit bach_vergelijk.py,
    bestemd voor snelle terminaaluitvoer zonder grafieken.

    Statistieken
    ------------
    • Exacte overeenkomst        : % noten met exact dezelfde MIDI-pitch
    • Gemiddelde afwijking       : gemiddeld absoluut verschil in halve tonen
    • Binnen 1 halve toon        : % noten met afwijking ≤ 1 (bijna correct)
    • Binnen 2 halve tonen       : % noten met afwijking ≤ 2
    • Interval-overeenkomst      : % opeenvolgende nootverschillen die gelijk zijn
    • Richting-overeenkomst      : % nootbewegingen (omhoog/gelijk/omlaag) die kloppen

    Parameters
    ----------
    origineel_events : list[tuple[int, float]]
        Originele vervolgnoten (het "antwoord").
    gegenereerd_events : list[tuple[int, float]]
        Door het model gegenereerde noten (de "voorspelling").

    Opmerking
    ---------
    Vergelijking is positie-voor-positie: noot i in de voorspelling wordt
    vergeleken met noot i in het origineel.  De kortste reeks bepaalt de
    vergelijkingslengte n.
    """
    import numpy as np

    n = min(len(origineel_events), len(gegenereerd_events))
    if n == 0:
        print("[eval]  Geen noten om te vergelijken.")
        return

    # Extraheer alleen de pitchwaarden (MIDI-nootnummers) voor vergelijking
    orig = np.array([e[0] for e in origineel_events[:n]])
    voor = np.array([e[0] for e in gegenereerd_events[:n]])

    # Absoluut verschil per noot (in halve tonen)
    af = np.abs(orig - voor)

    # Interval-overeenkomst: zijn de stappen (pitch[i+1] - pitch[i]) gelijk?
    int_overeen = 0.0
    if n > 1:
        int_overeen = float(np.mean(np.diff(orig) == np.diff(voor)) * 100)

    # Richting-overeenkomst: is de bewegingsrichting (omhoog/gelijk/omlaag) gelijk?
    richt_overeen = 0.0
    if n > 1:
        richt_orig    = np.sign(np.diff(orig))   # +1, 0, -1
        richt_voor    = np.sign(np.diff(voor))
        richt_overeen = float(np.mean(richt_orig == richt_voor) * 100)

    # Druk de statistieken op de terminal af
    print(f"\n{'=' * 45}")
    print(f"  Evaluatie (eerste {n} noten vergeleken)")
    print(f"{'=' * 45}")
    print(f"  Exacte overeenkomst        : {np.mean(af == 0) * 100:.1f}%")
    print(f"  Gemiddelde afwijking       : {np.mean(af):.2f} halve tonen")
    print(f"  Binnen 1 halve toon        : {np.mean(af <= 1) * 100:.1f}%")
    print(f"  Binnen 2 halve tonen       : {np.mean(af <= 2) * 100:.1f}%")
    print(f"  Interval-overeenkomst      : {int_overeen:.1f}%")
    print(f"  Richting-overeenkomst      : {richt_overeen:.1f}%")
    print(f"{'=' * 45}\n")


# ══════════════════════════════════════════════════════════════════════════════
# Argument-parser definitie
# ══════════════════════════════════════════════════════════════════════════════

def _bouw_parser() -> argparse.ArgumentParser:
    """Definieer alle CLI-argumenten en hun beschrijvingen.

    Returns
    -------
    argparse.ArgumentParser
        Geconfigureerde parser, klaar voor parse_args().

    Argumentengroepen
    -----------------
    1. Invoer/uitvoer  : --input, --output, --model
    2. Seed/generatie  : --seed-measures, --generate-measures
    3. Sampling        : --temperature, --top-k
    4. Beam search     : --beam-search, --beam-width
    5. Extra opties    : --compare, --tempo
    """
    p = argparse.ArgumentParser(
        prog        = "predict.py",
        description = "Maat-niveau Bach-melodiegeneratie met MaatTransformer",
        formatter_class = argparse.RawDescriptionHelpFormatter,
        epilog      = __doc__,   # de uitgebreide docstring bovenaan het bestand
    )

    # ── Invoer / uitvoer ─────────────────────────────────────────────────────
    p.add_argument(
        "--input", "-i",
        required = True,
        help     = "Pad naar het invoer MIDI-bestand (.mid of .midi)"
    )
    p.add_argument(
        "--output", "-o",
        default = None,
        help    = "Pad voor het uitvoer MIDI-bestand "
                  "(standaard: <invoernaam>_ai.mid in dezelfde map)"
    )
    p.add_argument(
        "--model", "-m",
        default = _MODEL_PAD,
        help    = f"Pad naar het MaatTransformer-checkpoint "
                  f"(standaard: {_MODEL_PAD})"
    )

    # ── Seed en generatie ────────────────────────────────────────────────────
    p.add_argument(
        "--seed-measures", "-s",
        type    = int,
        default = 4,
        metavar = "N",
        help    = "Aantal maten als context voor het model (standaard: 4).  "
                  "Meer maten = meer context, maar ook meer kans op herhaling."
    )
    p.add_argument(
        "--generate-measures", "-g",
        type    = int,
        default = 8,
        metavar = "N",
        help    = "Aantal te genereren maten na de seed (standaard: 8)"
    )

    # ── Temperature sampling ─────────────────────────────────────────────────
    p.add_argument(
        "--temperature", "-t",
        type    = float,
        default = 0.8,
        help    = "Samplingtemperatuur 0.01–3.0 (standaard: 0.8).  "
                  "Lager = conservatiever/Bach-achtig; "
                  "hoger = diverser/experimenteler."
    )
    p.add_argument(
        "--top-k", "-k",
        type    = int,
        default = 0,
        help    = "Top-K filtering: overweeg alleen de K meest waarschijnlijke tokens.  "
                  "0 = uitgeschakeld (standaard: 0)."
    )

    # ── Beam search ──────────────────────────────────────────────────────────
    p.add_argument(
        "--beam-search",
        action = "store_true",
        help   = "Gebruik beam search in plaats van temperature sampling.  "
                 "Levert muzikaal coherentere resultaten maar is trager."
    )
    p.add_argument(
        "--beam-width",
        type    = int,
        default = 5,
        help    = "Breedte van de beam (aantal hypothesen, standaard: 5).  "
                  "Hogere waarden = betere kwaliteit maar meer geheugen/tijd."
    )

    # ── Extra opties ─────────────────────────────────────────────────────────
    p.add_argument(
        "--compare", "-c",
        action = "store_true",
        help   = "Vergelijk de voorspelling met het originele vervolg en "
                 "druk statistieken af op de terminal."
    )
    p.add_argument(
        "--tempo",
        type    = int,
        default = 90,
        help    = "Afspeeltempo in BPM voor het uitvoer MIDI-bestand "
                  "(standaard: 90 BPM, een rustig Bach-tempo)."
    )

    return p


# ══════════════════════════════════════════════════════════════════════════════
# Hoofdfunctie
# ══════════════════════════════════════════════════════════════════════════════

def main(argv=None) -> int:
    """Verwerk CLI-argumenten en voer de generatiepipeline uit.

    Parameters
    ----------
    argv : list[str] of None
        Als None, worden sys.argv[1:] gebruikt (standaard CLI-gedrag).
        Geef een lijst mee bij aanroep vanuit Python/notebook:
            main(["--input", "voorbeeld.mid", "--compare"])

    Returns
    -------
    int
        Exitcode: 0 = succes, 1 = fout (via sys.exit in de aanroepende code).

    Pipeline
    --------
    1. Parseer en valideer argumenten
    2. Laad het MaatTransformer-model
    3. Laad de seed-maten uit het invoer MIDI-bestand
    4. Genereer nieuwe maten (beam search of temperature sampling)
    5. Exporteer het resultaat naar MIDI
    6. (Optioneel) Vergelijk met het origineel en toon statistieken
    """
    parser = _bouw_parser()
    args   = parser.parse_args(argv)

    # ── Validatie van ingevoerde parameters ───────────────────────────────────
    if not Path(args.input).exists():
        parser.error(f"Invoerbestand niet gevonden: '{args.input}'")

    if not Path(args.model).exists():
        parser.error(
            f"Modelcheckpoint niet gevonden: '{args.model}'\n"
            "Train eerst het model via de notebook (cel 'MaatTransformer trainen')."
        )

    if not 0.01 <= args.temperature <= 3.0:
        parser.error(
            f"--temperature moet tussen 0.01 en 3.0 liggen "
            f"(opgegeven: {args.temperature})."
        )

    if args.seed_measures < 1:
        parser.error("--seed-measures moet minimaal 1 zijn.")

    if args.generate_measures < 1:
        parser.error("--generate-measures moet minimaal 1 zijn.")

    # ── Bepaal uitvoerpad ─────────────────────────────────────────────────────
    if args.output is not None:
        uitvoer = args.output
    else:
        # Standaard: zelfde naam als invoer maar met _ai.mid suffix
        uitvoer = str(Path(args.input).with_suffix("")) + "_ai.mid"

    # ── Stap 1: Laad model ────────────────────────────────────────────────────
    model = _laad_model(args.model)

    # ── Stap 2: Laad seed ────────────────────────────────────────────────────
    seed_ev, rest_ev = _laad_seed(args.input, args.seed_measures)

    # ── Stap 3: Genereer nieuwe maten ────────────────────────────────────────
    gegenereerd = _genereer(
        model        = model,
        seed_events  = seed_ev,
        n_maten      = args.generate_measures,
        temperature  = args.temperature,
        top_k        = args.top_k,
        gebruik_beam = args.beam_search,
        beam_width   = args.beam_width,
    )

    # ── Stap 4: Exporteer naar MIDI ──────────────────────────────────────────
    _exporteer(seed_ev, gegenereerd, uitvoer, tempo=args.tempo)

    # ── Stap 5 (optioneel): Vergelijk met origineel ──────────────────────────
    if args.compare:
        if rest_ev:
            _evalueer(rest_ev, gegenereerd)
        else:
            print(
                "[eval]  Geen origineel vervolg beschikbaar voor vergelijking.\n"
                "        Het MIDI-bestand bevat minder maten dan de seed-lengte."
            )

    return 0


# ══════════════════════════════════════════════════════════════════════════════
# Ingangspunt
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    # sys.exit() converteert de int return-waarde naar een OS-exitcode.
    # Exitcode 0 = succes; andere waarden signaleren een fout aan de shell.
    sys.exit(main())
