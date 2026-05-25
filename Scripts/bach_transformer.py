"""
bach_transformer.py — Transformer-gebaseerde melodiemodellen voor Bach-stijl
==============================================================================

Dit module implementeert twee Transformer-varianten als alternatief voor het
LSTM-model. Beide modellen werken op noot-niveau (zelfde interface als BachLSTM)
maar gebruiken een fundamenteel andere architectuur.

Waarom Transformer naast LSTM?
-------------------------------
LSTM's verwerken reeksen stap-voor-stap en kunnen soms moeite hebben met
het onthouden van verafstaande context. Transformers verwerken de volledige
invoerreeks parallel via 'self-attention': elke noot let op ALLE andere noten
tegelijk. Dit geeft potentieel betere lange-afstandsrelaties.

Nadeel: Transformers hebben typisch meer trainingsdata nodig en zijn
computationeel zwaarder dan LSTM's voor korte reeksen.

Self-Attention in muziek
------------------------
In muziek is self-attention bijzonder nuttig: de tweede noot van een motief
kan direct terugkijken naar de eerste noot, ook als er tientallen noten
tussenliggen. LSTM moet die informatie stap-voor-stap doorleiden.

Architecturen
-------------
1. BachTransformerBasic (4 lagen, 256 dim, geleerde positionele embedding):
   Compacter model, sneller te trainen, goed als beginpunt.

2. BachTransformerAugmented (6 lagen, 512 dim, sinusoïdaal PE, label smoothing):
   Grotere capaciteit, langzamer maar potentieel hogere kwaliteit.
   Gebruikt de originele sinusoïdale positie-encoding van Vaswani et al. (2017).

Positionele Encoding
--------------------
Transformers verwerken posities niet automatisch (in tegenstelling tot LSTM).
We moeten expliciet aangeven op welke positie elke token staat:
  - Geleerde PE: elke positie krijgt een geleerde embedding-vector.
  - Sinusoïdaal PE: vaste wiskundige functies (sin/cos op verschillende frequenties).
    Voordeel: werkt ook voor reeksen langer dan het trainingsvenster.
"""

import math    # wiskundige functies (sqrt, log)
import os      # bestandssysteembewerkingen
import pickle  # objectserialisatie

import numpy as np                   # efficiënte array-bewerkingen
import torch                         # PyTorch deep learning
import torch.nn as nn                # neurale netwerkbouwstenen
from torch.utils.data import (
    DataLoader,
    TensorDataset,
    random_split,
)


# ── Apparaatkeuze ─────────────────────────────────────────────────────────────

def _get_device() -> torch.device:
    """Selecteer het snelste beschikbare rekenmachine (XPU > CUDA > CPU)."""
    if torch.xpu.is_available():
        return torch.device("xpu")
    elif torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


# ── Sinusoïdale positie-encoding ──────────────────────────────────────────────

class SinPE(nn.Module):
    """
    Sinusoïdale positie-encoding (vast, niet geleerd) — Vaswani et al. 2017.

    Formule:
      PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))
      PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))

    Waarbij:
      pos   = positie in de reeks (0, 1, 2, ...)
      i     = dimensie-index (0, 1, ..., d_model/2)
      d_model = embeddingdimensie

    Intuïtie: elke dimensie 'oscilleert' op een andere frequentie.
    Hoge dimensies oscilleren langzaam (lange periode) → coderen globale positie.
    Lage dimensies oscilleren snel → coderen fijne positionele details.

    Parameters
    ----------
    d_model : int
        Embeddingdimensie.
    max_len : int
        Maximale reekslengte (veiligheidsmarge boven het trainingsvenster).
    dropout : float
        Dropout-ratio die op de som token_embedding + PE toegepast wordt.
    """

    def __init__(self, d_model: int, max_len: int = 512, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

        # Bereken de PE-matrix: vorm (max_len, d_model)
        pe  = torch.zeros(max_len, d_model)
        pos = torch.arange(max_len, dtype=torch.float).unsqueeze(1)  # (max_len, 1)

        # Delerterm: 10000^(2i/d_model) — logaritmisch voor numerieke stabiliteit
        div = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float)
            * (-math.log(10_000.0) / d_model)
        )

        pe[:, 0::2] = torch.sin(pos * div)   # even dimensies: sinus
        pe[:, 1::2] = torch.cos(pos * div)   # oneven dimensies: cosinus

        # Registreer als buffer (geen parameter, wél meegestuurd naar GPU)
        self.register_buffer("pe", pe.unsqueeze(0))   # (1, max_len, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Voeg positie-encoding toe aan de invoertensor.

        Parameters
        ----------
        x : torch.Tensor
            Token-embeddings van vorm (batch, seq_len, d_model).

        Returns
        -------
        torch.Tensor
            x + PE, met dropout. Zelfde vorm als invoer.
        """
        # Snijd de PE af op de werkelijke reekslengte
        return self.dropout(x + self.pe[:, : x.size(1)])


# ── BachTransformerBasic ──────────────────────────────────────────────────────

class BachTransformerBasic(nn.Module):
    """
    Vier-laags Transformer encoder met geleerde positionele embedding.

    Architectuur:
      Token-embedding (n_vocab → d_model=256)
    + Geleerde positie-embedding (positie → d_model)
      ↓ dropout
      TransformerEncoder (4 lagen, 4 koppen, feed-forward 512)
      ↓ LayerNorm op de laatste tijdstap
      Linear (d_model → n_vocab) = logits

    'Geleerde PE' vs 'Sinusoïdaal PE':
    Geleerde PE heeft een aparte embedding-tabel voor elke positie.
    Dit is flexibeler maar werkt alleen voor reekslengtes ≤ trainingsvenster.

    norm_first=True (Pre-LN):
    De LayerNorm staat vóór de aandachtslaag (i.p.v. erna).
    Dit stabiliseert de training bij diepe netwerken.

    Parameters
    ----------
    n_vocab : int
        Vocabulairegrootte (unieke noten).
    venster : int
        Reekslengte (contextvenster).
    d_model : int
        Embeddingdimensie (breedte van het netwerk).
    n_heads : int
        Aantal aandachtskoppen. Elke kop leert andere relaties.
        Vereiste: d_model deelbaar door n_heads.
    n_layers : int
        Aantal gestapelde Transformer-lagen.
    d_ff : int
        Feed-forward binnendimensie (typisch 2-4× d_model).
    dropout : float
        Dropout-ratio (regularisatie).
    """

    BESCHRIJVING = "4-laags Transformer encoder · geleerde PE · 256 dim"

    def __init__(
        self,
        n_vocab:  int,
        venster:  int   = 30,
        d_model:  int   = 256,
        n_heads:  int   = 4,
        n_layers: int   = 4,
        d_ff:     int   = 512,
        dropout:  float = 0.1,
    ):
        super().__init__()
        self.n_vocab = n_vocab
        self.venster = venster
        self.d_model = d_model

        # Token-embedding: MIDI-index → d_model-dim vector
        self.tok_emb = nn.Embedding(n_vocab, d_model)

        # Geleerde positie-embedding: positie-index → d_model-dim vector
        # +4 als veiligheidsmarge voor reeksen iets langer dan venster
        self.pos_emb = nn.Embedding(venster + 4, d_model)

        self.dropout = nn.Dropout(dropout)

        # Transformer-encoder: gestapelde self-attention + feed-forward lagen
        # norm_first=True: Pre-LN (stabielere training)
        # batch_first=True: invoervorm (batch, reeks, features) i.p.v. (reeks, batch, features)
        laag = nn.TransformerEncoderLayer(
            d_model,
            n_heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            batch_first=True,
            norm_first=True,   # Pre-LN voor stabiliteit
        )
        self.transformer = nn.TransformerEncoder(laag, n_layers)
        self.norm = nn.LayerNorm(d_model)           # final normalisatie
        self.fc   = nn.Linear(d_model, n_vocab)    # projectie naar vocabulaire

        self._init_weights()

    def _init_weights(self):
        """Initialiseer gewichten voor stabiele training."""
        # Kleine normale verdeling voor embeddings (vermijdt grote aanvankelijke logits)
        nn.init.normal_(self.tok_emb.weight, std=0.02)
        nn.init.normal_(self.pos_emb.weight, std=0.02)
        # Xavier-initialisatie voor de lineaire laag (balanceert gradiëntmagnitudes)
        nn.init.xavier_uniform_(self.fc.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Voorwaartse doorgang.

        Parameters
        ----------
        x : torch.Tensor
            Token-indices, vorm (batch, seq_len).

        Returns
        -------
        torch.Tensor
            Logits, vorm (batch, n_vocab).
        """
        B, T = x.shape  # batch-grootte en reekslengte

        # Maak positie-indices: [0, 1, 2, ..., T-1] voor elk voorbeeld in de batch
        pos = torch.arange(T, device=x.device).unsqueeze(0)   # (1, T)

        # Som token- en positie-embeddings (voeg positie-informatie toe)
        h = self.dropout(self.tok_emb(x) + self.pos_emb(pos))  # (B, T, d_model)

        # Verwerk de reeks door de Transformer-encoder
        h = self.transformer(h)   # (B, T, d_model)

        # Neem de laatste tijdstap als representatie van de gehele reeks
        h = self.norm(h[:, -1, :])   # (B, d_model)

        return self.fc(h)   # (B, n_vocab)


# ── BachTransformerAugmented ──────────────────────────────────────────────────

class BachTransformerAugmented(nn.Module):
    """
    Zes-laags Transformer encoder met sinusoïdaal PE en grotere capaciteit.

    Verschillen t.o.v. BachTransformerBasic:
    - d_model=512 (2× breder): meer expressieve representaties.
    - n_heads=8 (2× meer koppen): fijnere aandachtspatronen.
    - n_layers=6 (50% dieper): meer abstractieniveaus.
    - d_ff=2048 (4× d_model): grotere feed-forward laag.
    - Sinusoïdaal PE (vaste functies): geen extra parameters, generaliseert
      naar langere reeksen dan het trainingsvenster.
    - Label smoothing tijdens training: regularisatietechniek die de
      doelverdeling iets gladder maakt (minder zeker in de "correcte" noot).

    Schaling van token-embeddings:
    We vermenigvuldigen met √d_model (zoals in het originele Transformer-paper).
    Dit zorgt dat de embeddings in dezelfde ordegrootte zijn als de PE-waarden.

    Parameters
    ----------
    Zie BachTransformerBasic. Standaardwaarden zijn groter.
    """

    BESCHRIJVING = "6-laags Transformer encoder · sinusoïdaal PE · 512 dim · label smoothing"

    def __init__(
        self,
        n_vocab:  int,
        venster:  int   = 30,
        d_model:  int   = 512,
        n_heads:  int   = 8,
        n_layers: int   = 6,
        d_ff:     int   = 2048,
        dropout:  float = 0.1,
    ):
        super().__init__()
        self.n_vocab = n_vocab
        self.venster = venster
        self.d_model = d_model

        # Token-embedding (zonder positie-embedding: wordt door SinPE behandeld)
        self.tok_emb = nn.Embedding(n_vocab, d_model)

        # Sinusoïdale positie-encoding (vast, geen parameters)
        self.pos_enc = SinPE(d_model, max_len=venster + 8, dropout=dropout)

        laag = nn.TransformerEncoderLayer(
            d_model, n_heads, dim_feedforward=d_ff,
            dropout=dropout, batch_first=True, norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(laag, n_layers)
        self.norm = nn.LayerNorm(d_model)
        self.fc   = nn.Linear(d_model, n_vocab)

        self._init_weights()

    def _init_weights(self):
        nn.init.normal_(self.tok_emb.weight, std=0.02)
        nn.init.xavier_uniform_(self.fc.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Schaal embeddings met √d_model (Vaswani et al. 2017, §3.4)
        h = self.tok_emb(x) * math.sqrt(self.d_model)   # (B, T, d_model)
        h = self.pos_enc(h)                               # voeg sinusoïdaal PE toe
        h = self.transformer(h)                           # encoder-lagen
        h = self.norm(h[:, -1, :])                        # laatste tijdstap + norm
        return self.fc(h)                                  # logits


# ── Gedeelde trainings- en opslagfuncties ─────────────────────────────────────

def train_transformer(
    model: nn.Module,
    X: np.ndarray,
    y: np.ndarray,
    epochs: int = 50,
    batch_size: int = 256,
    model_pad: str = "transformer.pt",
    patience: int = 7,
    label_smoothing: float = 0.1,
    callback=None,
) -> dict:
    """
    Train een BachTransformer*-model (identieke interface aan bach_model.train_model).

    Label Smoothing
    ---------------
    Met label_smoothing=0.1 vervangt de trainingsdoelverdeling van
    [0, 0, ..., 1, ..., 0] (one-hot) door [ε/(K-1), ..., 1-ε, ..., ε/(K-1)].
    Het model wordt minder "zeker" van de correcte noot, wat generalisatie
    verbetert bij Transformer-modellen (die sneller overfitten).

    Parameters
    ----------
    model : nn.Module
        Ongetraind Transformer-model.
    X : np.ndarray
        Invoersequenties (int64).
    y : np.ndarray
        Doelindices (int64).
    epochs : int
        Maximum trainingsronden.
    batch_size : int
        Batchgrootte.
    model_pad : str
        Checkpoint-bestandspad.
    patience : int
        Early-stopping geduld in epochs.
    label_smoothing : float
        CrossEntropyLoss label-smoothing factor (0.0–0.2).
    callback : callable, optional
        Stopfunctie (epoch, max, tl, vl, va) → bool.

    Returns
    -------
    dict
        Trainingsgeschiedenis: {'loss', 'val_loss', 'accuracy', 'val_accuracy'}.
    """
    os.makedirs(os.path.dirname(os.path.abspath(model_pad)), exist_ok=True)

    device = _get_device()
    print(f"Training op: {device}")
    model = model.to(device)

    # AdamW: Adam met gewichtsvervalregularisatie (beter voor Transformers)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

    criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)

    X_t = torch.tensor(X, dtype=torch.long)
    y_t = torch.tensor(y, dtype=torch.long)
    dataset = TensorDataset(X_t, y_t)

    val_size   = max(1, int(0.1 * len(dataset)))
    train_size = len(dataset) - val_size
    train_ds, val_ds = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size)

    history = {"loss": [], "val_loss": [], "accuracy": [], "val_accuracy": []}
    best_val_loss = float("inf")
    wait = 0

    for epoch in range(epochs):
        # ── Trainingsfase ──────────────────────────────────────────────────────
        model.train()
        tr_loss = tr_correct = tr_total = 0

        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss   = criterion(logits, yb)
            loss.backward()

            # Gradient clipping: begrens de gradiëntnorm om exploderende
            # gradiënten te vermijden (belangrijk bij diepe Transformers)
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

            optimizer.step()
            tr_loss    += loss.item() * len(xb)
            tr_correct += (logits.argmax(1) == yb).sum().item()
            tr_total   += len(xb)

        # ── Validatiefase ──────────────────────────────────────────────────────
        model.eval()
        vl_loss = vl_correct = vl_total = 0

        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                logits = model(xb)
                loss   = criterion(logits, yb)
                vl_loss    += loss.item() * len(xb)
                vl_correct += (logits.argmax(1) == yb).sum().item()
                vl_total   += len(xb)

        tl = tr_loss / tr_total;   ta = tr_correct / tr_total
        vl = vl_loss / vl_total;   va = vl_correct / vl_total

        history["loss"].append(tl);          history["val_loss"].append(vl)
        history["accuracy"].append(ta);      history["val_accuracy"].append(va)

        print(
            f"Epoch {epoch + 1:3d}/{epochs}  "
            f"loss={tl:.4f}  acc={ta:.4f}  "
            f"val_loss={vl:.4f}  val_acc={va:.4f}"
        )

        if callback is not None and callback(epoch + 1, epochs, tl, vl, va):
            print("Training gestopt via callback.")
            break

        # Early stopping & checkpointing
        if vl < best_val_loss:
            best_val_loss = vl
            wait = 0
            n_params = sum(p.numel() for p in model.parameters())
            torch.save(
                {
                    "state_dict":     model.state_dict(),
                    "n_vocab":        model.n_vocab,
                    "venster":        model.venster,
                    "n_params":       n_params,
                    "beschrijving":   getattr(model, "BESCHRIJVING", ""),
                    "beste_val_acc":  va,
                },
                model_pad,
            )
        else:
            wait += 1
            if wait >= patience:
                print(f"Early stopping na epoch {epoch + 1}.")
                break

    # Herstel het beste checkpoint
    ck = torch.load(model_pad, map_location="cpu", weights_only=True)
    model.load_state_dict(ck["state_dict"])
    print(f"Beste model hersteld (val_loss={best_val_loss:.4f}  val_acc={ck.get('beste_val_acc',0):.4f})")
    return history


def sla_transformer_op(
    model: nn.Module,
    n2i,          # niet meer gebruikt (compound tokens zijn deterministisch)
    i2n,          # niet meer gebruikt
    model_pad: str,
    vocab_pad: str,
) -> None:
    """
    Sla een Transformer-model op schijf op.

    n2i en i2n zijn niet meer nodig: het compound-token schema is deterministisch.
    Het vocab-bestand bevat alleen de vocab_size als versiemarkering.
    """
    os.makedirs(os.path.dirname(os.path.abspath(model_pad)), exist_ok=True)
    n_params = sum(p.numel() for p in model.parameters())
    torch.save(
        {
            "state_dict":   model.state_dict(),
            "n_vocab":      model.n_vocab,
            "venster":      model.venster,
            "n_params":     n_params,
            "beschrijving": getattr(model, "BESCHRIJVING", ""),
        },
        model_pad,
    )
    with open(vocab_pad, "wb") as f:
        pickle.dump({"vocab_size": model.n_vocab}, f)
    print(f"Transformer opgeslagen: {model_pad}  ({n_params:,} parameters)")


def laad_transformer(model_pad: str, vocab_pad: str):
    """
    Laad een eerder getraind Transformer-model van schijf.

    Het model-type wordt automatisch herkend op basis van d_model:
      256 → BachTransformerBasic
      512 → BachTransformerAugmented

    Parameters
    ----------
    model_pad : str
        Pad naar het .pt-checkpoint.
    vocab_pad : str
        Pad naar het .pkl-vocabulairebestand.

    Returns
    -------
    tuple
        (model, n2i, i2n) — model op het beste apparaat in eval-modus.
    """
    ck = torch.load(model_pad, map_location="cpu", weights_only=True)

    n_vocab = ck["n_vocab"]
    venster = ck["venster"]

    # Kies de juiste klasse op basis van de state_dict-sleutels
    # BachTransformerAugmented heeft 'pos_enc.*' sleutels (SinPE buffer)
    # BachTransformerBasic heeft 'pos_emb.*' sleutels (Embedding)
    sleutels = set(ck["state_dict"].keys())
    if any("pos_enc" in s for s in sleutels):
        model = BachTransformerAugmented(n_vocab, venster)
    else:
        model = BachTransformerBasic(n_vocab, venster)

    model.load_state_dict(ck["state_dict"])

    device = _get_device()
    model  = model.to(device)
    model.eval()

    print(f"Transformer geladen: {model_pad}  (vocab={n_vocab} | venster={venster})")
    # n2i en i2n zijn niet meer nodig — compound tokens via noot_naar_token/token_naar_noot
    return model, None, None


def bouw_transformer_basic(n_vocab: int, venster: int = 30) -> BachTransformerBasic:
    """Initialiseer een ongetraind BachTransformerBasic-model."""
    return BachTransformerBasic(n_vocab, venster)


def bouw_transformer_augmented(n_vocab: int, venster: int = 30) -> BachTransformerAugmented:
    """Initialiseer een ongetraind BachTransformerAugmented-model."""
    return BachTransformerAugmented(n_vocab, venster)
