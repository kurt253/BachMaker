"""Meerstemmige Bach-compositiegenerator via geïnterleavde SATB-tokenreeksen.

Aanpak: interleaved tokens
===========================
De vier SATB-stemmen worden samengevoegd in één platte tokenreeks:

  tijdstap 0:  [S₀, A₀, T₀, B₀]
  tijdstap 1:  [S₁, A₁, T₁, B₁]
  ...
  Plat:        [S₀, A₀, T₀, B₀, S₁, A₁, T₁, B₁, ...]

Het BachLSTM-model ziet dit als één gewone tokenreeks en voorspelt telkens
het volgende token.  Dankzij de vaste interleaving leert het model impliciet
de harmonische samenhang: wanneer het A₀ voorspelt, staan S₀ en B₋₁ vlak vóór
in het venster.

Verschil met de enkelstemige aanpak
-------------------------------------
Alleen het vocabulaire is groter (130 i.p.v. ~70 pitches) en de trainingsdata
wordt per stuk als platte reeks toegevoegd.  Alle overige code — model bouwen,
trainen, opslaan/laden — is identiek aan de enkelstemige LSTM via bach_model.py.

Token-schema (vocabulaire = 130)
----------------------------------
  PAD         = 0   opvulling
  REST        = 1   rust in een stem op dit tijdstap
  NOTE_OFFSET = 2   noot-tokens starten hier

  noot_token = NOTE_OFFSET + midi_pitch  (pitch 0–127)
  VOCAB_SIZE = NOTE_OFFSET + 128 = 130

Tijdsrooster
-------------
Stapgrootte TIJDSTAP = 0.5 quarterLength (= achtste noot).
Eén 4/4-maat = 8 tijdstappen.
Noten die langer duren dan één tijdstap worden herhaald op opeenvolgende
posities; een rust geeft een REST-token.

Gebruik
--------
    from bach_meerstemmig import (
        laad_satb_grid, maak_satb_sequenties, sla_satb_data_op, laad_satb_data,
        bouw_satb_model, train_satb_model, sla_satb_model_op, laad_satb_model,
        genereer_satb, exporteer_satb_midi, midi_naar_satb_grid,
        VOCAB_SIZE, TIJDSTAP, N_STEMMEN, STEMMEN,
    )
"""

import os
import pickle

import numpy as np
import torch

from music21 import (
    converter,
    stream,
    note  as m21note,
    chord as m21chord,
    tempo,
)


# ══════════════════════════════════════════════════════════════════════════════
# Constanten
# ══════════════════════════════════════════════════════════════════════════════

PAD         = 0    # opvulling (niet gebruikt in de feitelijke reeks)
REST        = 1    # rust in een stem op een tijdstap
NOTE_OFFSET = 2    # noot-tokens beginnen hier: NOTE_OFFSET + midi_pitch

VOCAB_SIZE  = NOTE_OFFSET + 128   # = 130
N_STEMMEN   = 4
TIJDSTAP    = 0.5  # quarterLength per tijdstap (achtste noot)
STEMMEN     = ['sopraan', 'alt', 'tenor', 'bas']


# ══════════════════════════════════════════════════════════════════════════════
# Token-hulpfuncties
# ══════════════════════════════════════════════════════════════════════════════

def pitch_naar_token(midi_pitch: int) -> int:
    """Zet een MIDI-pitch om naar een SATB-token (2–129)."""
    return int(NOTE_OFFSET + int(np.clip(midi_pitch, 0, 127)))


def token_naar_pitch(token: int) -> int | None:
    """Zet een SATB-token terug naar een MIDI-pitch; None voor PAD/REST."""
    if token <= REST:
        return None
    return int(token - NOTE_OFFSET)


# ══════════════════════════════════════════════════════════════════════════════
# Corpus laden en rasteruitlijning
# ══════════════════════════════════════════════════════════════════════════════

def laad_satb_grid(
    max_stukken: int = 100,
    tijdstap: float = TIJDSTAP,
) -> list[np.ndarray]:
    """Laad Bach-koralen en lijn alle 4 stemmen uit op een tijdrooster.

    Elk geladen stuk levert een np.ndarray van shape (n_stappen, 4) op:
      kolom 0 = sopraan-tokens
      kolom 1 = alt-tokens
      kolom 2 = tenor-tokens
      kolom 3 = bas-tokens

    Noten korter dan tijdstap worden op één positie gezet.
    Noten langer dan tijdstap worden herhaald op opeenvolgende posities.
    Rust → REST-token.

    Parameters
    ----------
    max_stukken : int
        Maximaal aantal Bach-koralen om in te laden.
    tijdstap : float
        Rasterresolutie in quarterLength (standaard 0.5 = achtste noot).

    Returns
    -------
    list[np.ndarray]
        Lijst van (n_stappen × 4) integer-arrays met SATB-tokens.
    """
    from music21 import corpus as m21corpus

    alle_paden  = m21corpus.getComposer('bach')
    satb_grids  = []

    for pad in alle_paden[:max_stukken]:
        try:
            stuk = m21corpus.parse(pad)

            # Sla stukken over met minder dan 4 stemmen
            if len(stuk.parts) < N_STEMMEN:
                continue

            totale_duur = float(stuk.duration.quarterLength)
            if totale_duur < 4.0:
                continue

            n_stappen = int(totale_duur / tijdstap) + 1
            # Initialiseer alle posities als REST
            grid = np.full((n_stappen, N_STEMMEN), REST, dtype=np.int32)

            for stem_idx in range(N_STEMMEN):
                deel = stuk.parts[stem_idx]
                for el in deel.flatten().notes:
                    start = int(float(el.offset) / tijdstap)
                    einde = int(
                        (float(el.offset) + float(el.duration.quarterLength))
                        / tijdstap
                    )
                    # Bepaal pitch (akkoord → hoogste noot)
                    if isinstance(el, m21note.Note):
                        pitch = el.pitch.midi
                    elif isinstance(el, m21chord.Chord):
                        pitch = max(n.pitch.midi for n in el.notes)
                    else:
                        continue

                    tok = pitch_naar_token(pitch)
                    for t in range(start, min(einde, n_stappen)):
                        grid[t, stem_idx] = tok

            satb_grids.append(grid)

        except Exception:
            continue   # sla corrupte stukken stilzwijgend over

    print(f'{len(satb_grids)} SATB-stukken geladen.')
    return satb_grids


# ══════════════════════════════════════════════════════════════════════════════
# Trainingsdata voorbereiden
# ══════════════════════════════════════════════════════════════════════════════

def maak_satb_sequenties(
    satb_grids: list[np.ndarray],
    venster_stappen: int = 30,
) -> tuple[np.ndarray, np.ndarray]:
    """Bouw sliding-window trainingsdata van de platte SATB-tokenreeks.

    Alle grids worden per rij (= per tijdstap) geplatstampt tot één lange
    1D-reeks:  [S₀, A₀, T₀, B₀, S₁, A₁, T₁, B₁, ...].

    Vervolgens wordt er een standaard schuifvenster op toegepast:
      venster = venster_stappen × 4  tokens
      X[i] = reeks[i : i + venster]  →  y[i] = reeks[i + venster]

    Dit is identiek aan de enkelstemige LSTM-aanpak, maar met een vocabulaire
    van 130 tokens i.p.v. ~70 pitches.

    Parameters
    ----------
    satb_grids : list[np.ndarray]
        Lijst van (n_stappen × 4) SATB-rasters (uitvoer van laad_satb_grid).
    venster_stappen : int
        Aantal tijdstappen (à 4 tokens) als context.  Standaard 30
        (= 120 tokens = 15 seconden bij ♩=120 BPM).

    Returns
    -------
    X : np.ndarray, shape (N, venster_stappen × 4)
    y : np.ndarray, shape (N,)
        Het volgende token in de reeks (één integer).
    """
    venster      = venster_stappen * N_STEMMEN
    alle_tokens: list[int] = []

    for grid in satb_grids:
        # Rij voor rij platstampen: [S₀,A₀,T₀,B₀, S₁,A₁,T₁,B₁, ...]
        alle_tokens.extend(grid.flatten().tolist())

    X, y = [], []
    for i in range(len(alle_tokens) - venster):
        X.append(alle_tokens[i : i + venster])
        y.append(alle_tokens[i + venster])

    print(
        f'SATB-sequenties: {len(X):,} samples  '
        f'(venster={venster} tokens = {venster_stappen} tijdstappen)'
    )
    return np.array(X, dtype=np.int32), np.array(y, dtype=np.int32)


def sla_satb_data_op(X: np.ndarray, y: np.ndarray, data_pad: str) -> None:
    """Sla trainingsdata op als gecomprimeerde .npz."""
    os.makedirs(os.path.dirname(os.path.abspath(data_pad)), exist_ok=True)
    np.savez_compressed(data_pad, X=X, y=y)
    print(f'SATB-data opgeslagen: {data_pad}')


def laad_satb_data(data_pad: str) -> tuple[np.ndarray, np.ndarray]:
    """Laad gecachede SATB-trainingsdata."""
    data = np.load(data_pad)
    X, y = data['X'], data['y']
    print(f'SATB-data geladen: X={X.shape}, y={y.shape}')
    return X, y


# ══════════════════════════════════════════════════════════════════════════════
# Model bouwen, trainen, opslaan, laden
# ══════════════════════════════════════════════════════════════════════════════

def bouw_satb_model(venster_stappen: int = 30):
    """Bouw een BachLSTM-model voor SATB-generatie.

    Hergebruikt de bewezen BachLSTM-architectuur uit bach_model.py met
    n_vocab=130 en venster = venster_stappen × 4.

    Parameters
    ----------
    venster_stappen : int
        Aantal tijdstappen als context (standaard 30 → venster=120 tokens).

    Returns
    -------
    BachLSTM met VOCAB_SIZE=130 en venster=venster_stappen*4.
    """
    from bach_model import bouw_model
    venster = venster_stappen * N_STEMMEN
    model   = bouw_model(n_vocab=VOCAB_SIZE, venster=venster)
    n_p     = sum(p.numel() for p in model.parameters())
    print(f'SATB-model gebouwd: {n_p:,} parameters  (vocab={VOCAB_SIZE}, venster={venster})')
    return model


def train_satb_model(
    model,
    X: np.ndarray,
    y: np.ndarray,
    epochs: int = 50,
    batch_size: int = 256,
    model_pad: str = 'satb_lstm.pt',
    patience: int = 7,
    callback=None,
) -> dict:
    """Train het SATB-model via de standaard BachLSTM-trainingslus.

    Delegeert volledig naar train_model() uit bach_model.py — geen aangepaste
    trainingslus nodig.  De SATB-tokenreeks (X, y) is gewoon een standaard
    single-token classificatietaak.

    Parameters
    ----------
    model : BachLSTM
        Gebouwd via bouw_satb_model().
    X : np.ndarray shape (N, venster)
        Invoervensters.
    y : np.ndarray shape (N,)
        Doeltokens (één integer per sample).
    epochs, batch_size, model_pad, patience : zie train_model() in bach_model.py.

    Returns
    -------
    dict  met verlies/nauwkeurigheid per epoch (history).
    """
    from bach_model import train_model
    return train_model(
        model, X, y,
        epochs     = epochs,
        batch_size = batch_size,
        model_pad  = model_pad,
        patience   = patience,
        callback   = callback,
    )


def sla_satb_model_op(model, model_pad: str) -> None:
    """Sla SATB-model op met een triviaal vocab-bestand.

    Gebruikt torch.save() rechtstreeks zodat laad_satb_model() het kan
    herladen zonder afhankelijkheid van de enkelstemige vocab-structuur.
    """
    os.makedirs(os.path.dirname(os.path.abspath(model_pad)), exist_ok=True)

    # Bepaal venster uit de embedding-laag
    venster = model.embedding.weight.shape[0]   # fallback
    for name, module in model.named_modules():
        if 'embedding' in name.lower():
            break
    # Sla op als standaard bach_model checkpoint (compatibel met laad_model)
    n2i = {i: i for i in range(VOCAB_SIZE)}
    i2n = {i: i for i in range(VOCAB_SIZE)}

    torch.save(
        {
            'state_dict' : model.state_dict(),
            'n_vocab'    : VOCAB_SIZE,
            'venster'    : getattr(model, 'venster', model.lstm1.input_size - 0),
        },
        model_pad,
    )
    vocab_pad = model_pad.replace('.pt', '_vocab.pkl')
    with open(vocab_pad, 'wb') as f:
        pickle.dump({'noot_naar_idx': n2i, 'idx_naar_noot': i2n}, f)

    print(f'SATB-model opgeslagen: {model_pad}')


def laad_satb_model(model_pad: str):
    """Laad een eerder opgeslagen SATB-model.

    Probeert eerst het standaard bach_model.laad_model() formaat.
    Als het vocab-bestand ontbreekt, herbouwt het model vanuit de checkpoint.
    """
    vocab_pad = model_pad.replace('.pt', '_vocab.pkl')

    if os.path.exists(vocab_pad):
        from bach_model import laad_model
        model, _, _ = laad_model(model_pad, vocab_pad)
        return model

    # Herbouw vanuit ruwe checkpoint
    ck      = torch.load(model_pad, map_location='cpu')
    venster = ck.get('venster', 120)
    model   = bouw_satb_model(venster_stappen=venster // N_STEMMEN)
    model.load_state_dict(ck['state_dict'])
    model.eval()
    print(f'SATB-model herladen: {model_pad}')
    return model


# ══════════════════════════════════════════════════════════════════════════════
# Generatie
# ══════════════════════════════════════════════════════════════════════════════

def genereer_satb(
    model,
    seed_grid: np.ndarray,
    n_stappen: int = 64,
    temperature: float = 0.8,
    top_k: int = 0,
) -> np.ndarray:
    """Genereer meerstemmige SATB-muziek autoregressief.

    Het seed-raster wordt platgestampt tot een 1D context.  Daarna worden
    n_stappen × 4 tokens één voor één gegenereerd (temperature sampling).
    Het resultaat wordt terug omgevormd naar (n_stappen, 4).

    Parameters
    ----------
    model : BachLSTM
        Getraind via train_satb_model().
    seed_grid : np.ndarray shape (n_seed, 4)
        SATB-raster van de seed-maten (uitvoer van midi_naar_satb_grid).
    n_stappen : int
        Aantal te genereren tijdstappen.
    temperature : float
        Samplingtemperatuur (lager = conservatiever).
    top_k : int
        Als > 0: sample alleen uit de top-K meest waarschijnlijke tokens.

    Returns
    -------
    np.ndarray shape (n_stappen, 4)
        Gegenereerde SATB-tokens.
    """
    device = next(model.parameters()).device
    model.eval()

    # Bepaal venster uit de modelparameters
    # BachLSTM slaat venster op als attribuut of we leiden het af uit embedding
    try:
        venster = model.venster
    except AttributeError:
        venster = 120   # standaard: 30 tijdstappen × 4 stemmen

    # Flatten seed tot 1D context
    ctx = seed_grid.flatten().tolist()

    generated: list[int] = []
    n_tokens = n_stappen * N_STEMMEN   # totaal te genereren tokens

    with torch.no_grad():
        for _ in range(n_tokens):
            # Neem de laatste `venster` tokens als invoer
            inp = torch.tensor(
                [ctx[-venster:]], dtype=torch.long
            ).to(device)

            logit = model(inp)[0].cpu().numpy().astype(np.float64)  # (vocab,)

            # Temperature scaling + numerieke stabilisatie
            log_p  = logit / max(temperature, 1e-6)
            log_p -= log_p.max()
            prob   = np.exp(log_p)

            # Top-K masking
            if top_k > 0:
                topk_idx = np.argsort(prob)[-top_k:]
                mask              = np.zeros_like(prob)
                mask[topk_idx]    = prob[topk_idx]
                prob              = mask

            prob_sum = prob.sum()
            if prob_sum <= 0:
                prob = np.ones_like(prob) / len(prob)
            else:
                prob = prob / prob_sum

            token = int(np.random.choice(len(prob), p=prob))
            generated.append(token)
            ctx.append(token)

    return np.array(generated, dtype=np.int32).reshape(n_stappen, N_STEMMEN)


# ══════════════════════════════════════════════════════════════════════════════
# MIDI exporteren
# ══════════════════════════════════════════════════════════════════════════════

def exporteer_satb_midi(
    satb_tokens: np.ndarray,
    uitvoer_pad: str,
    tijdstap: float = TIJDSTAP,
    tempo_bpm: int = 90,
    seed_grid: np.ndarray | None = None,
) -> str:
    """Exporteer een SATB-tokenraster naar een meerstemmig MIDI-bestand.

    Opeenvolgende gelijke tokens worden samengevoegd tot langere noten.
    De seed-maten worden optioneel vóór de gegenereerde tokens geplaatst.

    Parameters
    ----------
    satb_tokens : np.ndarray shape (n_stappen, 4)
        Gegenereerde tokens (uitvoer van genereer_satb).
    uitvoer_pad : str
        Pad voor het MIDI-uitvoerbestand.
    tijdstap : float
        Rasterresolutie in quarterLength (moet overeenkomen met training).
    tempo_bpm : int
        Tempo in slagen per minuut.
    seed_grid : np.ndarray, optioneel
        Als opgegeven, wordt het seed-raster vóór satb_tokens geplakt.

    Returns
    -------
    str  Pad naar het gegenereerde MIDI-bestand.
    """
    os.makedirs(os.path.dirname(os.path.abspath(uitvoer_pad)), exist_ok=True)

    # Optioneel seed toevoegen
    if seed_grid is not None:
        alle_tokens = np.vstack([seed_grid, satb_tokens])
    else:
        alle_tokens = satb_tokens

    n_stappen, _ = alle_tokens.shape

    s = stream.Score()

    for stem_idx, stemnaam in enumerate(STEMMEN):
        deel = stream.Part()
        deel.id = stemnaam
        deel.insert(0, tempo.MetronomeMark(number=tempo_bpm))

        t = 0
        while t < n_stappen:
            token = int(alle_tokens[t, stem_idx])

            if token == PAD:
                t += 1
                continue

            # Tel opeenvolgende identieke tokens (= nootduur)
            duur_stappen = 1
            while (
                t + duur_stappen < n_stappen
                and int(alle_tokens[t + duur_stappen, stem_idx]) == token
            ):
                duur_stappen += 1

            duur_ql = duur_stappen * tijdstap
            offs_ql = t * tijdstap

            if token == REST:
                el = m21note.Rest()
                el.duration.quarterLength = duur_ql
            else:
                pitch = token_naar_pitch(token)
                if pitch is None:
                    t += duur_stappen
                    continue
                el = m21note.Note()
                el.pitch.midi             = pitch
                el.duration.quarterLength = duur_ql

            deel.insert(offs_ql, el)
            t += duur_stappen

        s.append(deel)

    s.write('midi', fp=uitvoer_pad)
    print(f'SATB MIDI opgeslagen: {uitvoer_pad}')
    return uitvoer_pad


# ══════════════════════════════════════════════════════════════════════════════
# Seed extraheren uit een MIDI-bestand
# ══════════════════════════════════════════════════════════════════════════════

def midi_naar_satb_grid(
    midi_pad: str,
    n_seed_maten: int = 4,
    tijdstap: float = TIJDSTAP,
) -> np.ndarray:
    """Extraheer de eerste n_seed_maten uit een MIDI-bestand als SATB-raster.

    Als het bestand minder dan 4 stemmen heeft, wordt de enige beschikbare
    stem gekopieerd naar alle 4 kolommen (zodat het model toch een zinvolle
    context krijgt).

    Parameters
    ----------
    midi_pad : str
        Pad naar het MIDI-bestand.
    n_seed_maten : int
        Aantal maten als seed.
    tijdstap : float
        Rasterresolutie (moet overeenkomen met de trainingsinstelling).

    Returns
    -------
    np.ndarray shape (n_seed_stappen, 4)
    """
    stuk = converter.parse(midi_pad)

    ref_deel = stuk.parts[0]
    maten    = [
        m for m in ref_deel.getElementsByClass('Measure')
        if m.number > 0 and len(list(m.notes)) > 0
    ]

    if maten:
        seed_maten = maten[:n_seed_maten]
        einde_offs = (
            float(seed_maten[-1].offset)
            + float(seed_maten[-1].barDuration.quarterLength)
        )
    else:
        # Geen maatnummers: neem eerste kwart van het stuk
        einde_offs = float(stuk.duration.quarterLength) / 4

    n_stappen = max(1, int(einde_offs / tijdstap))
    grid      = np.full((n_stappen, N_STEMMEN), REST, dtype=np.int32)

    n_beschikbaar = len(stuk.parts)

    for stem_idx in range(N_STEMMEN):
        # Als er minder dan 4 stemmen zijn: hergebruik stem 0 voor de rest
        deel = stuk.parts[min(stem_idx, n_beschikbaar - 1)]

        for el in deel.flatten().notes:
            if float(el.offset) >= einde_offs:
                continue

            start = int(float(el.offset) / tijdstap)
            einde = int(
                (float(el.offset) + float(el.duration.quarterLength))
                / tijdstap
            )

            if isinstance(el, m21note.Note):
                pitch = el.pitch.midi
            elif isinstance(el, m21chord.Chord):
                pitch = max(n.pitch.midi for n in el.notes)
            else:
                continue

            tok = pitch_naar_token(pitch)
            for t in range(start, min(einde, n_stappen)):
                grid[t, stem_idx] = tok

    return grid
