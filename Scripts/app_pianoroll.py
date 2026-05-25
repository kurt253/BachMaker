"""
app_pianoroll.py — Piano-roll vergelijking per model
=====================================================
Leest MIDI-bestanden uit data/uitvoer/, groepeert ze per model-prefix
en toont voor elk model drie piano-rolls op **dezelfde tijdsas**:

    1. Origineel  (seed + origineel vervolg)
    2. Seed       (alleen de startmaten)
    3. AI         (seed + AI-gegenereerd vervolg)

Bestandsnaamconventie (aangemaakt door exporteer_midi):
    {model}_seed.mid  |  {model}_voorspeld.mid  |  {model}_origineel.mid

Starten:
    conda activate bach
    streamlit run Scripts/app_pianoroll.py
"""

from __future__ import annotations

import base64
import os
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import streamlit as st
import streamlit.components.v1 as components

from music21 import converter, note as m21note, chord as m21chord

# ── Paden ─────────────────────────────────────────────────────────────────────
SCRIPT_MAP  = Path(__file__).parent
UITVOER_MAP = SCRIPT_MAP.parent / "data" / "uitvoer"

# ── Kleurenschema ─────────────────────────────────────────────────────────────
ACHTERGROND = "#1a1a2e"
TEKST       = "#e0e0e0"
RASTER      = "#ffffff18"

KLEUR = {
    "origineel": "#4361ee",   # blauw
    "seed":      "#ffd60a",   # geel
    "voorspeld": "#f72585",   # rood/magenta
}
LABEL = {
    "origineel": "🎼 Origineel",
    "seed":      "🌱 Seed",
    "voorspeld": "🤖 AI-voorspelling",
}

# Volgorde van de drie rijen (zoals gevraagd: origineel → seed → voorspelling)
VOLGORDE = ("origineel", "seed", "voorspeld")

# Minimumduur van een noot op de plot (zodat korte noten zichtbaar blijven)
MIN_DUUR_PLOT = 0.08   # quarterLength


# ══════════════════════════════════════════════════════════════════════════════
# MIDI-parsing
# ══════════════════════════════════════════════════════════════════════════════

@st.cache_data(show_spinner=False)
def midi_naar_events(midi_pad: str) -> list[tuple[float, float, int]]:
    """
    Parseer een MIDI-bestand naar gesorteerde (offset, duur, pitch)-tuples.

    Eenheden: quarterLength (kwartmaten) — identiek voor alle bestanden
    want elk bestand wordt met tempo ♩=90 geschreven.

    Resultaat is gecachet: herladen alleen na 'Bestanden herladen'-knop
    of als het pad wijzigt.
    """
    try:
        stuk   = converter.parse(midi_pad)
        events = []
        for el in stuk.flatten().notes:
            offset = float(el.offset)
            duur   = max(float(el.duration.quarterLength), MIN_DUUR_PLOT)
            if isinstance(el, m21note.Note):
                events.append((offset, duur, el.pitch.midi))
            elif isinstance(el, m21chord.Chord):
                for n in el.notes:
                    events.append((offset, duur, n.pitch.midi))
        return sorted(events, key=lambda x: x[0])
    except Exception as exc:
        st.warning(f"Kon {Path(midi_pad).name} niet lezen: {exc}")
        return []


# ══════════════════════════════════════════════════════════════════════════════
# In-browser MIDI-speler
# ══════════════════════════════════════════════════════════════════════════════

# Soundfont-opties (online, geen installatie nodig):
#   sgm_plus       — General MIDI Plus, goede balans kwaliteit/laadtijd
#   salamander     — Steinway piano only (zeer hoge kwaliteit, enkel piano)
#   music_box      — eenvoudig muziekdoosje (klein, snel)
SOUNDFONT_URL = "https://storage.googleapis.com/magentadata/js/soundfonts/sgm_plus"

# html-midi-player versie (geladen van jsDelivr CDN, werkt offline niet)
_MIDI_PLAYER_CDN = (
    "https://cdn.jsdelivr.net/combine/"
    "npm/tone@14.7.77,"
    "npm/@magenta/music@1.23.1/es6/core.js,"
    "npm/html-midi-player@1.5.0"
)


def midi_speler_html(midi_pad: str, label: str = "", kleur: str = "#4361ee") -> str:
    """
    Genereer een zelfstandig HTML-fragment met een in-browser MIDI-speler.

    Werking
    -------
    De MIDI-bytes worden als base64 ingebed in een ``data:``-URI.
    De ``html-midi-player`` web component laadt de noten en speelt ze af
    via de Web Audio API met een online GM-soundfont (Google Magenta CDN).

    Er is **geen server-side synthesizer of soundfont-bestand** nodig.
    Vereist wel een internetverbinding voor het eerste laden van de
    soundfont (daarna gecacht in de browser).

    Parameters
    ----------
    midi_pad : str
        Pad naar het MIDI-bestand.
    label : str
        Optioneel label boven de speler (model- of typenaam).
    kleur : str
        Accentkleur van de voortgangsbalk (hex).

    Returns
    -------
    str
        Volledig HTML-document (voor gebruik in st.components.v1.html).
    """
    with open(midi_pad, "rb") as f:
        midi_b64 = base64.b64encode(f.read()).decode()

    return f"""<!DOCTYPE html>
<html>
<head>
  <meta charset="utf-8">
  <script src="{_MIDI_PLAYER_CDN}"></script>
  <style>
    body {{
      background: transparent;
      margin: 0;
      padding: 2px 0;
      font-family: sans-serif;
    }}
    .speler-label {{
      font-size: 11px;
      color: #aabbcc;
      margin-bottom: 3px;
      letter-spacing: 0.03em;
    }}
    midi-player {{
      width: 100%;
      display: block;
    }}
    midi-player::part(control-panel) {{
      background: #1a1a2e;
      border: 1px solid #334455;
      border-radius: 5px;
      padding: 2px 8px;
    }}
    midi-player::part(play-button) {{
      color: {kleur};
    }}
    midi-player::part(seek-bar) {{
      --seek-bar-fill: {kleur};
    }}
  </style>
</head>
<body>
  {"<div class='speler-label'>▶ " + label + "</div>" if label else ""}
  <midi-player
    src="data:audio/midi;base64,{midi_b64}"
    sound-font="{SOUNDFONT_URL}"
  ></midi-player>
</body>
</html>"""


# ══════════════════════════════════════════════════════════════════════════════
# Bestandsgroepering
# ══════════════════════════════════════════════════════════════════════════════

def groepeer_bestanden(uitvoer_map: Path) -> dict[str, dict[str, str]]:
    """
    Scan uitvoermap op .mid-bestanden en groepeer per model-prefix.

    Bestanden die eindigen op _seed / _voorspeld / _origineel worden
    samengebracht.  Losse bestanden (geen suffix) worden genegeerd.
    Groepen met alleen 'seed' en zonder vervolg worden overgeslagen.
    """
    groepen: dict[str, dict[str, str]] = defaultdict(dict)

    for pad in sorted(uitvoer_map.glob("*.mid")):
        stam = pad.stem                         # bestandsnaam zonder .mid
        for typ in ("seed", "voorspeld", "origineel"):
            if stam.endswith(f"_{typ}"):
                prefix = stam[: -(len(typ) + 1)]
                groepen[prefix][typ] = str(pad)
                break

    # Filter: minimaal seed + één van de andere twee aanwezig
    return {
        k: v for k, v in groepen.items()
        if "seed" in v and len(v) >= 2
    }


# ══════════════════════════════════════════════════════════════════════════════
# Piano-roll tekenen
# ══════════════════════════════════════════════════════════════════════════════

NOOT_NAMEN = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

def teken_pianoroll(
    events:    list[tuple[float, float, int]],
    titel:     str,
    kleur:     str,
    x_min:     float,
    x_max:     float,
    y_min:     int,
    y_max:     int,
    breedte:   float = 14.0,
    hoogte:    float = 2.4,
) -> plt.Figure:
    """
    Teken één piano-roll op de opgegeven gemeenschappelijke assen.

    Parameters
    ----------
    events           : (offset, duur, pitch)-tuples in quarterLength
    titel            : boven de plot
    kleur            : hex-kleur voor de notenrechthoeken
    x_min / x_max    : gemeenschappelijk tijdsbereik  ← zorgt voor uitlijning
    y_min / y_max    : gemeenschappelijk pitchbereik
    breedte / hoogte : figuurgrootte in inches
    """
    fig, ax = plt.subplots(figsize=(breedte, hoogte), facecolor=ACHTERGROND)
    ax.set_facecolor(ACHTERGROND)

    # ── Notenrechthoeken ──────────────────────────────────────────────────────
    for offset, duur, pitch in events:
        ax.add_patch(
            mpatches.FancyBboxPatch(
                (offset, pitch - 0.42), duur, 0.84,
                boxstyle   = "round,pad=0.02",
                linewidth  = 0.4,
                edgecolor  = "#00000055",
                facecolor  = kleur,
                alpha      = 0.90,
                zorder     = 2,
            )
        )

    # ── Rasterlijnen op elke kwartmaat ────────────────────────────────────────
    for x in np.arange(np.floor(x_min), np.ceil(x_max) + 1, 1.0):
        ax.axvline(x, color=RASTER, linewidth=0.5, zorder=1)

    # ── Assen ─────────────────────────────────────────────────────────────────
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min - 0.7, y_max + 0.7)

    # Y-as: alleen C en F labels om de ruimte niet te volproppen
    yticks  = [p for p in range(y_min, y_max + 1)
               if p % 12 == 0 or p % 12 == 5]
    ylabels = [f"{NOOT_NAMEN[p % 12]}{p // 12 - 1}" for p in yticks]
    ax.set_yticks(yticks)
    ax.set_yticklabels(ylabels, color=TEKST, fontsize=7)

    ax.tick_params(axis="x", colors=TEKST, labelsize=7)
    ax.set_xlabel("Kwartmaten (quarterLength)", color=TEKST, fontsize=8)
    ax.set_title(titel, color=TEKST, fontsize=10, loc="left", pad=4)

    for spine in ax.spines.values():
        spine.set_edgecolor("#334455")

    plt.tight_layout(pad=0.3)
    return fig


# ══════════════════════════════════════════════════════════════════════════════
# Streamlit-app
# ══════════════════════════════════════════════════════════════════════════════

st.set_page_config(
    page_title = "Bach — Piano-roll vergelijking",
    page_icon  = "🎹",
    layout     = "wide",
)

# Minimale donkere stijl
st.markdown(
    """
    <style>
        section[data-testid="stMain"] { background-color: #0f0f1a; }
        .stApp  { background-color: #0f0f1a; color: #e0e0e0; }
        h1, h2, h3 { color: #ffd60a !important; }
        .stExpander details summary p { font-size: 1.05rem; font-weight: 600; }
        .stDownloadButton button { font-size: 0.8rem; padding: 0.2rem 0.6rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Instellingen")

    uitvoer_invoer = st.text_input(
        "Uitvoermap",
        value=str(UITVOER_MAP),
        help="Map met de gegenereerde MIDI-bestanden",
    )

    if st.button("🔄 Bestanden herladen", use_container_width=True):
        st.cache_data.clear()
        st.rerun()

    st.markdown("---")
    st.markdown(
        "**Kleurlegende**\n\n"
        f"🔵&nbsp; Origineel  \n"
        f"🟡&nbsp; Seed  \n"
        f"🔴&nbsp; AI-voorspelling"
    )
    st.markdown("---")
    st.caption(
        "Piano-rolls hebben **dezelfde tijdsas** zodat de drie rijen "
        "direct boven/onder elkaar vergelijkbaar zijn."
    )

# ── Hoofdinhoud ───────────────────────────────────────────────────────────────
st.title("🎹 Bach melodiegenerator — piano-roll vergelijking")

uitvoer_map = Path(uitvoer_invoer)
if not uitvoer_map.exists():
    st.error(f"Map niet gevonden: `{uitvoer_map}`")
    st.stop()

groepen = groepeer_bestanden(uitvoer_map)

if not groepen:
    st.info(
        "Geen modelgroepen gevonden in de uitvoermap.  \n"
        "Verwachte naamstructuur: `{model}_seed.mid`, "
        "`{model}_voorspeld.mid`, `{model}_origineel.mid`"
    )
    st.stop()

st.caption(f"`{uitvoer_map}` — **{len(groepen)}** model(len) gevonden")
st.markdown("---")

# ── Een sectie per model ───────────────────────────────────────────────────────
for model_naam, bestanden in sorted(groepen.items()):

    with st.expander(f"📊  {model_naam}", expanded=True):

        # 1. MIDI's parsen
        ev: dict[str, list] = {}
        for typ in VOLGORDE:
            if typ in bestanden:
                with st.spinner(f"{typ} laden …"):
                    ev[typ] = midi_naar_events(bestanden[typ])
            else:
                ev[typ] = []

        # 2. Gemeenschappelijk bereik over ALLE beschikbare events
        alle_ev = [e for lst in ev.values() for e in lst]
        if not alle_ev:
            st.warning("Geen noten gevonden.")
            continue

        x_max = max(off + dur for off, dur, _p in alle_ev)
        x_min = 0.0

        pitches = [p for _o, _d, p in alle_ev]
        y_min   = max(0,   min(pitches) - 2)
        y_max   = min(127, max(pitches) + 2)

        # 3. Piano-rolls + spelers: origineel → seed → AI (gemeenschappelijke assen)
        for typ in VOLGORDE:
            if not ev[typ]:
                st.caption(f"_{LABEL.get(typ, typ)} — bestand niet beschikbaar_")
                continue

            # Piano-roll figuur
            fig = teken_pianoroll(
                events = ev[typ],
                titel  = f"{LABEL[typ]}  —  {model_naam}",
                kleur  = KLEUR[typ],
                x_min  = x_min,
                x_max  = x_max,
                y_min  = y_min,
                y_max  = y_max,
            )
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

            # In-browser MIDI-speler direct onder de piano-roll
            if typ in bestanden:
                components.html(
                    midi_speler_html(
                        midi_pad = bestanden[typ],
                        label    = f"{LABEL[typ]} — {model_naam}",
                        kleur    = KLEUR[typ],
                    ),
                    height = 58,   # hoogte van de spelerbalk in pixels
                    scrolling = False,
                )

        # 4. Download-knoppen
        st.markdown("**📥 Bestanden downloaden**")
        dl_cols = st.columns(len(bestanden))
        for col, (typ, pad) in zip(dl_cols, sorted(bestanden.items())):
            with open(pad, "rb") as f:
                col.download_button(
                    label     = f"⬇ {typ}.mid",
                    data      = f.read(),
                    file_name = Path(pad).name,
                    mime      = "audio/midi",
                    key       = f"dl_{model_naam}_{typ}",
                )

        # 5. Download PDF als die naast de MIDI staat
        pdf_bestanden = {
            typ: pad.replace(".mid", ".pdf")
            for typ, pad in bestanden.items()
            if os.path.exists(pad.replace(".mid", ".pdf"))
        }
        if pdf_bestanden:
            st.markdown("**🎼 Bladmuziek (PDF)**")
            pdf_cols = st.columns(len(pdf_bestanden))
            for col, (typ, pad) in zip(pdf_cols, sorted(pdf_bestanden.items())):
                with open(pad, "rb") as f:
                    col.download_button(
                        label     = f"⬇ {typ}.pdf",
                        data      = f.read(),
                        file_name = Path(pad).name,
                        mime      = "application/pdf",
                        key       = f"pdf_{model_naam}_{typ}",
                    )
