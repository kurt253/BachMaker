"""
bach_model.py — LSTM-gebaseerd melodiemodel voor Bach-stijl compositie
=======================================================================

Dit module implementeert een drielagig LSTM-netwerk dat getraind wordt op
Bach-koralen en vervolgens nieuwe melodieën genereert in zijn stijl.

Architectuuroverzicht
---------------------
De kern is een stacked LSTM (Long Short-Term Memory) netwerk:

  invoer (reeks van N noten als gehele getallen)
      │
      ▼
  Embedding-laag        — zet elk MIDI-getal om naar een 128-dim. vector
      │
      ▼
  LSTM 512 eenheden     — leert lange-afstandspatronen in de melodie
  Dropout 30%           — voorkomt overfitting door willekeurig neuronen uit te zetten
      │
      ▼
  LSTM 256 eenheden     — verdere abstractie van melodische structuur
  Dropout 30%
      │
      ▼
  LSTM 128 eenheden     — laagste representatie, rijkste features
  Dropout 20%
      │
      ▼
  Fully-connected 256   — ReLU-activatie, zet LSTM-output om naar vocabvector
      │
      ▼
  Fully-connected n_vocab — logits per noot in het vocabulaire

Waarom LSTM?
------------
Melodieën zijn temporele reeksen: elke noot hangt af van voorgaande noten.
Gewone neurale netwerken vergeten vroege context, maar LSTM-cellen bewaren
informatie via een "cel-staat" die selectief bijgewerkt wordt. Dit maakt
LSTM geschikt voor het leren van muzikale patronen zoals motief-herhaling
en kadansen.

Gebruik
-------
  from bach_model import laad_bach_corpus, maak_sequenties, bouw_model, train_model
  noten = laad_bach_corpus(max_stukken=200)
  X, y, n_vocab, n2i, i2n = maak_sequenties(noten, venster=30)
  model = bouw_model(n_vocab)
  history = train_model(model, X, y)
"""

import os       # bestandssysteem: mappen aanmaken, paden verwerken
import pickle   # serialisatie van Python-objecten (vocabulaire opslaan)
from glob import glob   # bestandsnamenpatronen zoeken (*.mid)

# Compound-token schema (gedeeld met MaatTransformer)
# token = NOTE_OFFSET + pitch * N_DUR + dur_idx  →  1540 unieke klassen
from bach_maat_data import noot_naar_token, token_naar_noot, VOCAB_SIZE

import numpy as np           # efficiënte array-bewerkingen
import matplotlib            # plotbibliotheek
matplotlib.use("Agg")        # 'Agg'-backend: geen GUI-venster nodig (headless)
import matplotlib.pyplot as plt

import torch                             # PyTorch deep learning framework
import torch.nn as nn                    # neurale netwerkbouwstenen
from torch.utils.data import (
    DataLoader,       # batches laden uit een dataset
    TensorDataset,    # dataset van PyTorch-tensoren
    random_split,     # willekeurig opsplitsen in train/validatie
)
from music21 import converter, note, chord  # muziekanalysebiblitoheek


# ── Apparaatkeuze ─────────────────────────────────────────────────────────────

def _get_device() -> torch.device:
    """
    Kies het snelste beschikbare rekenmachine (GPU of CPU).

    Volgorde van voorkeur:
      1. Intel Arc GPU via XPU (PyTorch 2.12+ met intel-sycl-rt)
      2. NVIDIA GPU via CUDA
      3. CPU als fallback (trager, maar altijd beschikbaar)

    Returns
    -------
    torch.device
        Het geselecteerde apparaat.
    """
    if torch.xpu.is_available():
        # Intel Arc GPU: vereist sycl8.dll in PATH (zie gpu_setup.md)
        return torch.device("xpu")
    elif torch.cuda.is_available():
        # NVIDIA GPU: standaard CUDA-ondersteuning
        return torch.device("cuda")
    # Geen GPU beschikbaar — training duurt langer op CPU
    return torch.device("cpu")


# ── Modelklasse ───────────────────────────────────────────────────────────────

class BachLSTM(nn.Module):
    """
    Drielagig gestapeld LSTM-netwerk voor melodiepredictie.

    Het model ontvangt een reeks van `venster` MIDI-indices en voorspelt
    de meest waarschijnlijke volgende noot als een verdeling over het vocabulaire.

    Parameters
    ----------
    n_vocab : int
        Grootte van het vocabulaire (aantal unieke noten in trainingsdata).
    venster : int
        Lengte van de invoerreeks (aantal vorige noten als context).

    Attributen
    ----------
    embedding : nn.Embedding
        Zet discrete MIDI-indices om naar continue 128-dimensionale vectoren.
        Voordeel boven one-hot: compactere representatie, geleerde gelijkenissen.
    lstm1/2/3 : nn.LSTM
        Drie gestapelde LSTM-lagen met afnemende breedte (512→256→128).
        'batch_first=True' betekent: invoervorm is (batch, tijd, features).
    drop1/2/3 : nn.Dropout
        Dropout regularisatie: zet willekeurig p fraction neuronen op nul
        tijdens training. Voorkomt dat het model memoriseert i.p.v. leert.
    fc1 : nn.Linear
        Vergroting van de LSTM-representatie naar 256 dimensies.
    relu : nn.ReLU
        Rectified Linear Unit: niet-lineariteit die negatieve waarden op 0 knipt.
    fc2 : nn.Linear
        Projectie naar n_vocab uitgangsklassen (één per noot in vocabulaire).
    """

    def __init__(self, n_vocab: int, venster: int = 30):
        super().__init__()

        # Sla hyperparameters op voor checkpoint-herstel
        self.n_vocab = n_vocab
        self.venster = venster

        # Embedding: elke MIDI-index → 128-dimensionale geleerde vector
        # Dit is efficiënter dan one-hot (n_vocab dimensies) en leert
        # muzikale gelijkenissen: C en E liggen dichter bij elkaar dan C en B♭
        self.embedding = nn.Embedding(n_vocab, 128)

        # Eerste LSTM-laag: breed (512 eenheden) om rijke features te leren
        # return_sequences is hier impliciet via PyTorch: LSTM geeft alle tijdstappen terug
        self.lstm1 = nn.LSTM(128, 512, batch_first=True)
        self.drop1 = nn.Dropout(0.3)   # 30% dropout na laag 1

        # Tweede LSTM-laag: smaller (256), abstraheert de features van laag 1
        self.lstm2 = nn.LSTM(512, 256, batch_first=True)
        self.drop2 = nn.Dropout(0.3)   # 30% dropout na laag 2

        # Derde LSTM-laag: smalst (128), meest gecomprimeerde representatie
        # Na deze laag nemen we alleen de laatste tijdstap (de "samenvatting")
        self.lstm3 = nn.LSTM(256, 128, batch_first=True)
        self.drop3 = nn.Dropout(0.2)   # 20% dropout (minder agressief in diepere lagen)

        # Classificatiekop: LSTM-output → vocabulaireklassen
        self.fc1  = nn.Linear(128, 256)  # uitbreiden naar grotere representatie
        self.relu = nn.ReLU()            # niet-lineariteit
        self.fc2  = nn.Linear(256, n_vocab)  # één logit per vocabulaireklasse

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Voorwaartse doorgang: van nootreeks naar nootlogits.

        Parameters
        ----------
        x : torch.Tensor
            Invoertensor van vorm (batch_size, venster) met MIDI-indices.

        Returns
        -------
        torch.Tensor
            Logits van vorm (batch_size, n_vocab). Geen softmax hier:
            CrossEntropyLoss verwacht ruwe logits.
        """
        # Stap 1: discrete indices → continue embeddings
        # Resultaat: (batch, venster, 128)
        x = self.embedding(x)

        # Stap 2: eerste LSTM-laag
        # LSTM geeft terug: (alle_tijdstappen, (h_n, c_n))
        # We houden alle tijdstappen voor de volgende LSTM-laag
        x, _ = self.lstm1(x)
        x = self.drop1(x)

        # Stap 3: tweede LSTM-laag
        x, _ = self.lstm2(x)
        x = self.drop2(x)

        # Stap 4: derde LSTM-laag
        x, _ = self.lstm3(x)

        # Neem alleen de LAATSTE tijdstap: dit is de "samenvatting" van de reeks
        # x[:, -1, :] selecteert voor elk voorbeeld in de batch de laatste stap
        # Resultaat: (batch, 128)
        x = x[:, -1, :]
        x = self.drop3(x)

        # Stap 5: classificatiekop
        x = self.relu(self.fc1(x))  # (batch, 256)
        return self.fc2(x)           # (batch, n_vocab) — ruwe logits


# ── Datacollectie ─────────────────────────────────────────────────────────────

def laad_bach_corpus(
    midi_map: str,
    max_stukken: int | None = None,
) -> list[tuple[int, float]]:
    """
    Laad sopraanstem-MIDI-bestanden en extraheer (pitch, duur)-events.

    Elke noot wordt teruggegeven als een tuple ``(midi_pitch, quarterLength)``.
    Zowel toonhoogte als nootlengte worden bewaard zodat het model beide
    kan leren via compound tokens in ``maak_sequenties()``.

    Parameters
    ----------
    midi_map : str
        Map met sopraanstem-MIDI-bestanden (``*.mid``), aangemaakt door
        ``bach_corpus_export.exporteer_corpus_midi()``.
    max_stukken : int, optional
        Maximum aantal MIDI-bestanden.  ``None`` = alle bestanden.

    Returns
    -------
    list[tuple[int, float]]
        Platte lijst van ``(midi_pitch, quarterLength)``-tuples.
        Pitch: 0–127.  Duur: in quarterLength-eenheden (1.0 = kwartnoot).
    """
    bestanden = sorted(glob(os.path.join(midi_map, "*.mid")))
    if max_stukken is not None:
        bestanden = bestanden[:max_stukken]

    if not bestanden:
        raise FileNotFoundError(
            f"Geen MIDI-bestanden gevonden in: {midi_map}\n"
            "Voer eerst 'exporteer_corpus_midi()' uit (notebook cel 3)."
        )

    alle_events: list[tuple[int, float]] = []

    for pad in bestanden:
        try:
            stuk = converter.parse(pad)
            deel = stuk.parts[0] if stuk.parts else stuk.flatten()

            for el in deel.recurse().notes:
                if isinstance(el, note.Note):
                    # Bewaar pitch én duur
                    alle_events.append(
                        (el.pitch.midi, float(el.duration.quarterLength))
                    )
                elif isinstance(el, chord.Chord):
                    # Akkoord → hoogste noot (melodie), duur van het akkoord
                    hoogste = max(n.pitch.midi for n in el.notes)
                    alle_events.append(
                        (hoogste, float(el.duration.quarterLength))
                    )

        except Exception:
            continue

    print(f"Corpus geladen: {len(alle_events)} events uit {len(bestanden)} MIDI-bestanden")
    return alle_events


# ── Sequentie-aanmaak ─────────────────────────────────────────────────────────

def maak_sequenties(
    events: list[tuple[int, float]],
    venster: int = 30,
) -> tuple[np.ndarray, np.ndarray, int, None, None]:
    """
    Zet (pitch, duur)-events om naar sliding-window trainingssequenties
    met behulp van compound tokens.

    Compound token schema
    ---------------------
    Elke noot wordt gecodeerd als één integer die zowel toonhoogte als duur
    bevat (gedeeld schema met de MaatTransformer):

        token = NOTE_OFFSET + pitch * N_DUR + dur_idx
              = 4 + pitch * 12 + dur_idx

    Hierdoor leert het model tegelijk de melodische lijn én het ritme.
    Vocabulairegrootte: VOCAB_SIZE = 4 + 128 × 12 = **1540 klassen**
    (t.o.v. ~70 bij een pitch-only aanpak).

    Sliding-window voorbeeld (venster=3, 3 events):
        events: [(60,1.0), (62,0.5), (64,0.5), (65,1.0), (67,0.5)]
        tokens: [731,     744,       756,       769,      781     ]
        X[0]=[731, 744, 756]  →  y[0]=769
        X[1]=[744, 756, 769]  →  y[1]=781

    Parameters
    ----------
    events : list[tuple[int, float]]
        Lijst van ``(midi_pitch, quarterLength)``-tuples, typisch afkomstig
        van ``laad_bach_corpus()``.
    venster : int
        Contextlengte: aantal vorige tokens voor de voorspelling.

    Returns
    -------
    X : np.ndarray, vorm (N, venster), dtype int64
    y : np.ndarray, vorm (N,), dtype int64
    n_vocab : int
        Altijd ``VOCAB_SIZE`` (1540) — vast door het compound-token schema.
    None, None
        n2i/i2n zijn niet meer nodig: gebruik ``noot_naar_token()`` en
        ``token_naar_noot()`` uit ``bach_maat_data`` rechtstreeks.
    """
    # Codeer elk (pitch, duur)-event als één compound token
    tokens = [noot_naar_token(p, d) for p, d in events]

    # Maak sliding-window paren (X, y)
    X_lst, y_lst = [], []
    for i in range(len(tokens) - venster):
        X_lst.append(tokens[i : i + venster])
        y_lst.append(tokens[i + venster])

    X = np.array(X_lst, dtype=np.int64)
    y = np.array(y_lst, dtype=np.int64)

    print(
        f"Sequenties aangemaakt: {len(X)} voorbeelden | "
        f"vocab: {VOCAB_SIZE} compound tokens (pitch × duur)"
    )
    return X, y, VOCAB_SIZE, None, None


# ── Data opslaan/laden ────────────────────────────────────────────────────────

def sla_trainingsdata_op(
    X: np.ndarray,
    y: np.ndarray,
    n2i,          # genegeerd (compound tokens zijn deterministisch)
    i2n,          # genegeerd
    data_pad: str = "trainingsdata.npz",
    vocab_pad: str = "bach_vocab.pkl",
) -> None:
    """
    Sla preprocessed trainingsdata op schijf op (cache).

    Met compound tokens zijn n2i en i2n niet meer nodig: toon-naar-index
    en index-naar-toon verlopen via ``noot_naar_token()`` /
    ``token_naar_noot()`` uit ``bach_maat_data``.  Het vocab-bestand
    bevat nu alleen de ``vocab_size`` als versiemarkering.

    Parameters
    ----------
    X : np.ndarray
        Invoersequenties, vorm (N, venster).
    y : np.ndarray
        Doelindices, vorm (N,).
    n2i, i2n
        Niet meer gebruikt; bewaard voor achterwaartse compatibiliteit.
    data_pad : str
        Bestandspad voor de NumPy-data (.npz compressie).
    vocab_pad : str
        Bestandspad voor de metadata (.pkl).
    """
    os.makedirs(os.path.dirname(os.path.abspath(data_pad)), exist_ok=True)

    np.savez_compressed(data_pad, X=X, y=y)

    # Sla alleen de vocab_size op als versiemarkering
    with open(vocab_pad, "wb") as f:
        pickle.dump({"vocab_size": VOCAB_SIZE}, f)

    print(f"Data opgeslagen: {data_pad}  ({X.shape[0]} sequenties)")
    print(f"Vocab-metadata:  {vocab_pad}  (compound tokens, vocab={VOCAB_SIZE})")


def laad_trainingsdata(
    data_pad: str = "trainingsdata.npz",
    vocab_pad: str = "bach_vocab.pkl",
) -> tuple[np.ndarray, np.ndarray, int, None, None]:
    """
    Laad gecachede trainingsdata van schijf.

    Versiedetectie
    --------------
    Als het vocab-bestand nog ``noot_naar_idx`` bevat (oud formaat zonder
    duurinformatie), wordt een ``ValueError`` gegooid zodat de cache
    automatisch opnieuw wordt aangemaakt.

    Returns
    -------
    tuple
        (X, y, VOCAB_SIZE, None, None) — n2i/i2n zijn niet meer nodig.
    """
    data = np.load(data_pad)
    X, y = data["X"], data["y"]

    with open(vocab_pad, "rb") as f:
        vocab = pickle.load(f)

    # Detecteer oud formaat (pitch-only, zonder duurinformatie)
    if "noot_naar_idx" in vocab:
        raise ValueError(
            "Cache is van het oude formaat (pitch-only, zonder duurinformatie).\n"
            f"Verwijder '{data_pad}' en '{vocab_pad}' en voer cel 4 opnieuw uit."
        )

    n_vocab = vocab.get("vocab_size", VOCAB_SIZE)
    print(f"Data geladen: {X.shape[0]} sequenties | vocab: {n_vocab} compound tokens")
    return X, y, n_vocab, None, None


# ── Modelbouw ─────────────────────────────────────────────────────────────────

def bouw_model(n_vocab: int, venster: int = 30) -> "BachLSTM":
    """
    Initialiseer een nieuw (ongetraind) BachLSTM-model.

    Parameters
    ----------
    n_vocab : int
        Vocabulairegrootte (aantal unieke noten).
    venster : int
        LSTM-invoerlengte.

    Returns
    -------
    BachLSTM
        Ongetraind model met willekeurige gewichten.
    """
    return BachLSTM(n_vocab, venster)


# ── Training ──────────────────────────────────────────────────────────────────

def train_model(
    model: "BachLSTM",
    X: np.ndarray,
    y: np.ndarray,
    epochs: int = 50,
    batch_size: int = 256,
    model_pad: str = "bach_model.pt",
    patience: int = 7,
    callback=None,
    label_smoothing: float = 0.0,
) -> dict:
    """
    Train het LSTM-model met early stopping en automatisch checkpointing.

    Trainingsproces
    ---------------
    1. Data wordt opgesplitst: 90% training, 10% validatie.
    2. Per epoch:
       a. Forward pass: bereken voorspellingen.
       b. Verlies berekenen (cross-entropy).
       c. Backward pass: bereken gradiënten.
       d. Optimiser-stap: pas gewichten aan.
    3. Na elke epoch: valideer op de heldout-set.
    4. Sla het model op als de validatieverliezen verbetert.
    5. Stop vroeg (early stopping) als er `patience` epochs geen verbetering is.

    Early Stopping
    --------------
    Voorkomt overfitting: zodra het model stopt met verbeteren op de
    validatieset maar nog wel verbetert op de trainingsset, is het aan
    het memoriseren. We herstellen dan het beste checkpoint.

    Parameters
    ----------
    model : BachLSTM
        Het te trainen model.
    X : np.ndarray
        Invoersequenties.
    y : np.ndarray
        Doelindices.
    epochs : int
        Maximum aantal trainingsronden.
    batch_size : int
        Aantal voorbeelden per gradient-stap. Groter = stabieler gradiënt,
        meer geheugen nodig.
    model_pad : str
        Pad voor het beste checkpoint.
    patience : int
        Epochs zonder verbetering voor vroeg stoppen.
    callback : callable, optional
        Functie (epoch, max_epoch, train_loss, val_loss, val_acc) → bool.
        Geeft True terug om training te stoppen (gebruikt door UI).
    label_smoothing : float
        Regularisatietechniek: trekt de doelverdeling iets gelijker.
        0.0 = geen smoothing (standaard voor LSTM).

    Returns
    -------
    dict
        Trainingsgeschiedenis: {'loss', 'val_loss', 'accuracy', 'val_accuracy'}
        Elke sleutel bevat een lijst van waarden per epoch.
    """
    # Zorg dat de map voor het checkpoint bestaat
    os.makedirs(os.path.dirname(os.path.abspath(model_pad)), exist_ok=True)

    # Verplaats model naar GPU/CPU
    device = _get_device()
    print(f"Training op: {device}")
    model = model.to(device)

    # Adam-optimiser: adaptieve leerstap per parameter (goede standaard voor RNN's)
    optimizer = torch.optim.Adam(model.parameters())

    # CrossEntropyLoss: geschikt voor multi-klasse classificatie
    # = log-softmax + negatieve log-kans van de correcte klasse
    criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)

    # Converteer NumPy-arrays naar PyTorch-tensoren
    X_t = torch.tensor(X, dtype=torch.long)
    y_t = torch.tensor(y, dtype=torch.long)
    dataset = TensorDataset(X_t, y_t)

    # Splits in training (90%) en validatie (10%)
    val_size   = max(1, int(0.1 * len(dataset)))
    train_size = len(dataset) - val_size
    train_ds, val_ds = random_split(dataset, [train_size, val_size])

    # DataLoaders: beheert het batch-gewijs ophalen van data
    # shuffle=True bij training: willekeurige volgorde voorkomt volgorde-bias
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size)

    # Bijhouden van de trainingsgeschiedenis voor later plotten
    history = {"loss": [], "val_loss": [], "accuracy": [], "val_accuracy": []}
    best_val_loss = float("inf")   # initieel "oneindig slecht"
    wait = 0                        # teller voor early stopping

    for epoch in range(epochs):
        # ── Trainingsfase ──────────────────────────────────────────────────────
        model.train()   # zet dropout en batch-norm aan (training-modus)
        tr_loss = tr_correct = tr_total = 0

        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)   # verplaats batch naar GPU

            optimizer.zero_grad()            # verwijder gradiënten van vorige stap
            logits = model(xb)               # forward pass: voorspellingen
            loss   = criterion(logits, yb)   # bereken verlies

            loss.backward()                  # bereken gradiënten (backpropagation)
            optimizer.step()                 # pas gewichten aan

            # Bijhouden van statistieken
            tr_loss    += loss.item() * len(xb)                     # gesommeerd verlies
            tr_correct += (logits.argmax(1) == yb).sum().item()     # correct voorspeld
            tr_total   += len(xb)                                    # totaal voorbeelden

        # ── Validatiefase ──────────────────────────────────────────────────────
        model.eval()   # zet dropout uit (evaluatie-modus)
        vl_loss = vl_correct = vl_total = 0

        with torch.no_grad():   # geen gradiëntberekening nodig bij validatie
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                logits = model(xb)
                loss   = criterion(logits, yb)
                vl_loss    += loss.item() * len(xb)
                vl_correct += (logits.argmax(1) == yb).sum().item()
                vl_total   += len(xb)

        # Gemiddeld verlies en nauwkeurigheid per epoch
        tl = tr_loss / tr_total;   ta = tr_correct / tr_total
        vl = vl_loss / vl_total;   va = vl_correct / vl_total

        history["loss"].append(tl);          history["val_loss"].append(vl)
        history["accuracy"].append(ta);      history["val_accuracy"].append(va)

        print(
            f"Epoch {epoch + 1:3d}/{epochs}  "
            f"loss={tl:.4f}  acc={ta:.4f}  "
            f"val_loss={vl:.4f}  val_acc={va:.4f}"
        )

        # ── Callback voor externe stop-signaal (bijv. UI) ──────────────────────
        if callback is not None and callback(epoch + 1, epochs, tl, vl, va):
            print("Training gestopt via callback.")
            break

        # ── Early stopping & checkpointing ─────────────────────────────────────
        if vl < best_val_loss:
            # Verbetering: sla het model op als nieuw beste checkpoint
            best_val_loss = vl
            wait = 0
            torch.save(
                {
                    "state_dict": model.state_dict(),   # gewichten
                    "n_vocab":    model.n_vocab,         # modelmetadata
                    "venster":    model.venster,
                },
                model_pad,
            )
        else:
            # Geen verbetering: tel op en controleer geduld
            wait += 1
            if wait >= patience:
                print(f"Early stopping na epoch {epoch + 1} (geen verbetering in {patience} epochs).")
                break

    # Herstel het beste checkpoint na de trainingsloop
    checkpoint = torch.load(model_pad, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["state_dict"])
    print(f"Beste model hersteld (val_loss={best_val_loss:.4f})")
    return history


# ── Model opslaan/laden ───────────────────────────────────────────────────────

def sla_model_op(
    model: "BachLSTM",
    n2i,          # niet meer gebruikt (compound tokens zijn deterministisch)
    i2n,          # niet meer gebruikt
    model_pad: str,
    vocab_pad: str,
) -> None:
    """
    Sla een getraind model op schijf op.

    n2i en i2n zijn niet meer nodig: het compound-token schema is deterministisch
    (noot_naar_token / token_naar_noot uit bach_maat_data).  Het vocab-bestand
    bevat alleen de vocab_size als versiemarkering.
    """
    os.makedirs(os.path.dirname(os.path.abspath(model_pad)), exist_ok=True)

    torch.save(
        {
            "state_dict": model.state_dict(),
            "n_vocab":    model.n_vocab,
            "venster":    model.venster,
        },
        model_pad,
    )

    with open(vocab_pad, "wb") as f:
        pickle.dump({"vocab_size": VOCAB_SIZE}, f)

    print(f"Model opgeslagen:    {model_pad}")
    print(f"Vocab-metadata:      {vocab_pad}  (compound tokens, vocab={VOCAB_SIZE})")


def laad_model(
    model_pad: str,
    vocab_pad: str,
) -> tuple["BachLSTM", dict, dict]:
    """
    Laad een eerder getraind model en vocabulaire van schijf.

    Parameters
    ----------
    model_pad : str
        Pad naar het .pt-checkpoint.
    vocab_pad : str
        Pad naar het .pkl-vocabulairebestand.

    Returns
    -------
    tuple
        (model, n2i, i2n) — model is in eval-modus op het beste apparaat.
    """
    # Laad checkpoint op CPU (modelonafhankelijk van trainingsapparaat)
    checkpoint = torch.load(model_pad, map_location="cpu", weights_only=True)

    # Herstel modelarchitectuur met de opgeslagen hyperparameters
    model = BachLSTM(checkpoint["n_vocab"], checkpoint["venster"])
    model.load_state_dict(checkpoint["state_dict"])

    # Verplaats naar het beste beschikbare apparaat voor inferentie
    device = _get_device()
    model  = model.to(device)
    model.eval()   # eval-modus: dropout uitgeschakeld

    print(f"Model geladen: {model_pad}  (vocab={checkpoint['n_vocab']} | venster={checkpoint['venster']})")
    # n2i en i2n zijn niet meer nodig — compound tokens via noot_naar_token/token_naar_noot
    return model, None, None


# ── Visualisatie ──────────────────────────────────────────────────────────────

def plot_training(
    history: dict,
    uitvoer: str = "training_verloop.png",
) -> None:
    """
    Sla een tweedelige trainingsverloopgrafiek op als PNG.

    Toont:
    - Links: trainings- en validatieverlies per epoch.
      Een dalend trainings- maar stijgend validatieverlies duidt op overfitting.
    - Rechts: trainings- en validatienauwkeurigheid per epoch.
      Stijgende nauwkeurigheid bevestigt dat het model leert.

    Parameters
    ----------
    history : dict
        Resultaat van train_model(). Sleutels: 'loss', 'val_loss',
        'accuracy', 'val_accuracy'.
    uitvoer : str
        Bestandspad voor de PNG-uitvoer.
    """
    # Kleurenschema: donkere achtergrond, contrasterende kleuren
    ach         = "#1a1a2e"   # achtergrond (donker marineblauw)
    tekst       = "#e0e0e0"   # tekst en assen (lichtgrijs)
    kleur_train = "#00b4d8"   # trainingsdata (cyaan)
    kleur_val   = "#f72585"   # validatiedata (roze-rood)

    fig, assen = plt.subplots(1, 2, figsize=(14, 5))
    fig.patch.set_facecolor(ach)

    for ax in assen:
        ax.set_facecolor(ach)
        ax.tick_params(colors=tekst)
        for spine in ax.spines.values():
            spine.set_edgecolor(tekst)

    # Linkerpaneel: verlies
    assen[0].plot(history["loss"],     color=kleur_train, label="Train")
    assen[0].plot(history["val_loss"], color=kleur_val,   label="Validatie")
    assen[0].set_title("Verlies per Epoch", color=tekst)
    assen[0].set_xlabel("Epoch", color=tekst)
    assen[0].set_ylabel("Verlies (cross-entropy)", color=tekst)
    assen[0].legend(facecolor=ach, labelcolor=tekst)

    # Rechterpaneel: nauwkeurigheid
    assen[1].plot(history.get("accuracy",     []), color=kleur_train, label="Train")
    assen[1].plot(history.get("val_accuracy", []), color=kleur_val,   label="Validatie")
    assen[1].set_title("Nauwkeurigheid per Epoch", color=tekst)
    assen[1].set_xlabel("Epoch", color=tekst)
    assen[1].set_ylabel("Nauwkeurigheid (fractie correct)", color=tekst)
    assen[1].legend(facecolor=ach, labelcolor=tekst)

    plt.tight_layout()
    plt.savefig(uitvoer, dpi=150, facecolor=ach)
    plt.close()
    print(f"Trainingsverloop opgeslagen: {uitvoer}")
