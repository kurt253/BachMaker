"""MaatTransformer: encoder-decoder Transformer voor maat-niveau melodiepredictie.

Architectuur en motivatie
==========================
De MaatTransformer is een **encoder-decoder Transformer** geïnspireerd op het
originele "Attention Is All You Need" (Vaswani et al., 2017), maar toegepast
op maat-niveau muziekgeneratie in plaats van taalmachine-vertaling.

Analogie met machinevertaling
------------------------------
Taalmachine-vertaling:
  Encoder lees brontaal-zin → Decoder genereert doeltaal-zin

MaatTransformer:
  Encoder leest N vorige maten (context) → Decoder genereert de volgende maat

Waarom encoder-decoder en niet alleen een decoder?
----------------------------------------------------
Een puur decoder-model (zoals GPT) voorspelt het volgende token op basis van
alle vorige tokens.  Dat werkt goed voor tekst, maar muziek heeft een
fenomeen dat wij "fraselijn" noemen: een frase van 4 of 8 maten vormt een
eenheid, en de volgende frase reageert erop.

Met een encoder-decoder:
  • De encoder "comprimeert" meerdere vorige maten tot een rijke context-
    representatie via multi-head attention over de hele contextsequentie.
  • De decoder genereert de nieuwe maat token-voor-token (autoregressief),
    terwijl hij via cross-attention terugkijkt naar de gecomprimeerde context.
  • Zo kan het model lange-afstandspatrones (herhaling, sequentie, contrast)
    leren, ook als die meerdere maten overspannen.

Sequentiestructuur
-------------------
Stel venster_maten=8, max_noten_per_maat=16 → maat_len=18:

  Encoder-invoer X : tokens van maat_i-8 t/m maat_i-1   (8×18 = 144 tokens)
  Decoder-doel   y : tokens van maat_i                    (18 tokens)

  Elke maat in X en y heeft de vorm:
    [MAAT_START] [tok1] [tok2] ... [tokN] [MAAT_EINDE] [PAD] ... [PAD]
         1         ≥4    ≥4          ≥4        2          0         0

Teacher forcing (tijdens training)
------------------------------------
De decoder-invoer is y[:-1] (de bekende tokens), het doel is y[1:]
(de volgende token).  Zo leert het model te voorspellen wat er na elk
token komt, conditioneel op de encoder-context.

  decoder_invoer:  [MAAT_START, tok1, tok2, ..., tokN-1, MAAT_EINDE]
  doel:            [tok1, tok2, ..., tokN-1, MAAT_EINDE, PAD       ]
                    ↑ voorspel elk token op basis van voorgaande

Causaal masker (causal mask)
------------------------------
De decoder mag nooit "in de toekomst kijken" tijdens training.  Het
bovendriehoeks-masker (upper triangular mask) zet alle aandachtsgewichten
van token i naar token j (j > i) op -∞, zodat de softmax ze op nul zet.

Pre-Layer Normalization (norm_first=True)
------------------------------------------
In tegenstelling tot het origineel (Post-LN), gebruiken we Pre-LN:
  x → LayerNorm(x) → sublayer → skip-verbinding → x

Pre-LN stabiliseert de gradiënten en maakt diepere netwerken mogelijk
zonder speciale learning-rate warm-up.

Inferentiemodi
---------------
• Greedy sampling : kies telkens het meest waarschijnlijke token (temperature→0)
• Temperature sampling : verdeel waarschijnlijkheden met T; T<1 = conservatief,
                         T>1 = diverser maar willekeuriger
• Top-K filtering : overweeg alleen de K meest waarschijnlijke tokens voor sampling
• Beam search : behoud de B beste hypothesen (sequenties) parallel en kies achteraf

Gebruik
-------
    model = bouw_maat_transformer(venster_maten=8, max_noten_per_maat=16)
    history = train_maat_model(model, X, y, epochs=50)
    noten = voorspel_meerdere_maten(model, seed_events, n_maten=8)
"""

import math
import os
import pickle
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset, random_split

from bach_maat_data import (
    DUUR_GRID, MAAT_EINDE, MAAT_START, PAD, VOCAB_SIZE,
    codeer_maat, decodeer_tokens, noot_naar_token,
)


# ══════════════════════════════════════════════════════════════════════════════
# Apparaatselectie
# ══════════════════════════════════════════════════════════════════════════════

def _get_device() -> torch.device:
    """Selecteer het beste beschikbare rekentoestel.

    Volgorde van voorkeur:
      1. XPU — Intel Arc GPU (bijv. Arc 140V op Windows 11 met PyTorch XPU)
      2. CUDA — NVIDIA GPU
      3. CPU  — altijd beschikbaar, maar traag voor grote Transformers

    Returns
    -------
    torch.device
        Het geselecteerde rekentoestel.
    """
    if torch.xpu.is_available():
        return torch.device("xpu")
    elif torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


# ══════════════════════════════════════════════════════════════════════════════
# Sinusoïdaal Positional Encoding
# ══════════════════════════════════════════════════════════════════════════════

class SinPE(nn.Module):
    """Sinusoïdaal Positional Encoding (Vaswani et al., 2017).

    Het Transformer-model heeft zelf geen begrip van volgorde: multi-head
    attention is permutatieïnvariant (de volgorde van tokens maakt voor
    de berekening niet uit).  Positional encoding voegt positie-informatie
    toe door een positieafhankelijk patroon bij de token-embeddings op te
    tellen.

    Wiskundige definitie
    --------------------
    Voor positie pos (0-geïndexeerd) en dimensie-index i:

      PE(pos, 2i)   = sin(pos / 10000^(2i / d_model))
      PE(pos, 2i+1) = cos(pos / 10000^(2i / d_model))

    • Elke dimensie correspondeert met een andere frequentie.
    • Lage dimensies (i klein) oscilleren snel (hoge frequentie).
    • Hoge dimensies oscilleren traag (lage frequentie).
    • Samen vormen ze een uniek "sideband-patroon" voor elke positie,
      vergelijkbaar met een binair getal maar in continue wiskundige ruimte.

    Voordelen van sinusoïdaal PE
    ----------------------------
    • Deterministisch (geen te leren parameters nodig)
    • Kan extrapoleren naar sequenties die langer zijn dan gezien tijdens training
    • Het model kan relatieve posities leren via lineaire combinaties van sin/cos

    Parameters
    ----------
    d_model : int
        Dimensie van de embeddings (bijv. 256 of 512).
    max_len : int
        Maximale sequentielengte waarvoor PE vooraf berekend wordt.
    dropout : float
        Dropout-kans na het optellen van PE (regularisatie).
    """

    def __init__(self, d_model: int, max_len: int = 1024, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

        # Bereken de PE-tabel van tevoren (max_len × d_model)
        pe  = torch.zeros(max_len, d_model)

        # Positievector: [0, 1, 2, ..., max_len-1], kolom-vector
        pos = torch.arange(max_len, dtype=torch.float).unsqueeze(1)

        # Delervector: 10000^(2i/d_model) per even dimensie-index 2i
        # Berekend als exp(2i * (-log(10000) / d_model)) voor numerieke stabiliteit
        div = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float)
            * (-math.log(10_000.0) / d_model)
        )

        pe[:, 0::2] = torch.sin(pos * div)   # even dimensies: sinus
        pe[:, 1::2] = torch.cos(pos * div)   # oneven dimensies: cosinus

        # register_buffer: opgeslagen als deel van het model maar GEEN parameter
        # (wordt niet bijgewerkt door de optimizer, maar wel meegestuurd naar GPU)
        self.register_buffer("pe", pe.unsqueeze(0))   # (1, max_len, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Voeg positional encoding toe aan token-embeddings.

        Parameters
        ----------
        x : torch.Tensor, shape (batch, seq_len, d_model)
            Token-embeddings VÓÓR het optellen van PE.

        Returns
        -------
        torch.Tensor, shape (batch, seq_len, d_model)
            Embeddings met PE opgeteld + dropout.
        """
        # self.pe[:, :x.size(1)] snijdt de PE tot de actuele sequentielengte
        return self.dropout(x + self.pe[:, : x.size(1)])


# ══════════════════════════════════════════════════════════════════════════════
# MaatTransformer model
# ══════════════════════════════════════════════════════════════════════════════

class MaatTransformer(nn.Module):
    """Encoder-decoder Transformer voor maat-niveau melodiepredictie.

    Het model bestaat uit vier hoofdcomponenten:

    1. Gedeelde token-embedding (tok_emb)
       Zowel encoder als decoder gebruiken dezelfde embeddingtabel (VOCAB_SIZE × d_model).
       Gedeelde embeddings zorgen ervoor dat hetzelfde token in encoder en decoder
       dezelfde representatie heeft — dit is consistent met de betekenis van de token.

    2. Sinusoïdaal Positional Encoding (pos_enc)
       Voegt positie-informatie toe aan zowel encoder- als decoder-embeddings.

    3. TransformerEncoder
       Stapel van n_layers EncodeLayer's, elk met:
         • Multi-head self-attention over de volledige contextsequentie
         • Feed-forward netwerk (Linear → ReLU → Linear)
         • Pre-LayerNorm + residual verbinding

    4. TransformerDecoder
       Stapel van n_layers DecoderLayer's, elk met:
         • Causale multi-head self-attention (alleen terugkijken)
         • Cross-attention naar het encoder-geheugen (memory)
         • Feed-forward netwerk
         • Pre-LayerNorm + residual verbinding

    Parameters
    ----------
    vocab_size : int
        Grootte van het tokenwoordenschat (standaard VOCAB_SIZE=1540).
    seq_len : int
        Encoder-invoerlengte in tokens = venster_maten × maat_len.
    maat_len : int
        Decoder-doellengte = max_noten_per_maat + 2 (incl. MAAT_START/EINDE).
    d_model : int
        Embedding-dimensie.  256 is een goede balans voor dit corpus.
    n_heads : int
        Aantal aandachtshoofden.  Moet d_model delen zonder rest.
    n_layers : int
        Aantal encoder- én decoderlagen (beide even diep).
    d_ff : int
        Dimensie van de verborgen laag in het feed-forward netwerk.
        Typisch 4× d_model (hier 1024 = 4×256).
    dropout : float
        Dropout-kans voor regularisatie.

    Attributen
    ----------
    BESCHRIJVING : str
        Korte tekstbeschrijving voor checkpoint-metadata.
    """

    BESCHRIJVING = "Encoder-decoder Transformer · maat-niveau · sinusoïdaal PE"

    def __init__(
        self,
        vocab_size: int,
        seq_len: int,
        maat_len: int,
        d_model: int = 256,
        n_heads: int = 4,
        n_layers: int = 4,
        d_ff: int = 1024,
        dropout: float = 0.1,
    ):
        super().__init__()

        # Sla dimensies op als attributen — nodig bij het laden van checkpoints
        self.vocab_size = vocab_size
        self.seq_len    = seq_len    # lengte encoder-invoer (venster_maten × maat_len)
        self.maat_len   = maat_len   # lengte decoder-doel
        self.d_model    = d_model

        # ── Gedeelde token-embedding ────────────────────────────────────────
        # padding_idx=PAD: de embedding-vector voor PAD wordt op nul gehouden
        # en ontvangt geen gradiëntupdates — PAD is semantisch leeg.
        self.tok_emb = nn.Embedding(vocab_size, d_model, padding_idx=PAD)

        # PE-tabel groot genoeg voor zowel encoder (seq_len) als decoder (maat_len)
        max_pe       = max(seq_len, maat_len) + 8   # +8 veiligheidsmarge
        self.pos_enc = SinPE(d_model, max_len=max_pe, dropout=dropout)

        # ── Encoder ────────────────────────────────────────────────────────
        # norm_first=True → Pre-LN (stabielere training dan Post-LN)
        enc_layer = nn.TransformerEncoderLayer(
            d_model          = d_model,
            nhead            = n_heads,
            dim_feedforward  = d_ff,
            dropout          = dropout,
            batch_first      = True,    # (batch, seq, d_model) i.p.v. (seq, batch, d_model)
            norm_first       = True,    # Pre-LayerNormalization
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=n_layers)

        # ── Decoder ────────────────────────────────────────────────────────
        # De decoder heeft zowel self-attention als cross-attention nodig.
        # PyTorch's TransformerDecoderLayer biedt dit kant-en-klaar.
        dec_layer = nn.TransformerDecoderLayer(
            d_model          = d_model,
            nhead            = n_heads,
            dim_feedforward  = d_ff,
            dropout          = dropout,
            batch_first      = True,
            norm_first       = True,
        )
        self.decoder = nn.TransformerDecoder(dec_layer, num_layers=n_layers)

        # Extra LayerNorm na de encoder/decoder stapel (Pre-LN vereist dit)
        self.enc_norm = nn.LayerNorm(d_model)
        self.dec_norm = nn.LayerNorm(d_model)

        # Uitvoerlaag: projecteer van d_model naar vocab_size voor elk token
        self.fc = nn.Linear(d_model, vocab_size)

        # Initialiseer gewichten voor stabiele start
        self._init_weights()

    def _init_weights(self) -> None:
        """Initialiseer gewichten voor stabiele begintraining.

        • Embedding-gewichten: normaal verdeeld met std=0.02
          (vergelijkbaar met GPT-2 initialisatie; voorkomt te grote initiële logits)
        • Lineaire laag: Xavier uniforme initialisatie
          (variantie geschaald op basis van fan-in en fan-out)
        """
        nn.init.normal_(self.tok_emb.weight, std=0.02)
        nn.init.xavier_uniform_(self.fc.weight)

    @staticmethod
    def _causal_mask(sz: int, device: torch.device) -> torch.Tensor:
        """Maak een causaal (bovendriehoeks) aandachtsmasker.

        Een bovendriehoeks-True-masker wordt door PyTorch's attention als
        -∞ geïnterpreteerd, zodat token i de tokens j > i niet kan zien.

        Voorbeeld voor sz=4:
          [[F, T, T, T],   ← token 0 ziet alleen zichzelf
           [F, F, T, T],   ← token 1 ziet token 0 en 1
           [F, F, F, T],   ← token 2 ziet 0, 1, 2
           [F, F, F, F]]   ← token 3 ziet alle voorgaande

        Parameters
        ----------
        sz : int
            Grootte van het masker (= decoder-sequentielengte).
        device : torch.device
            Toestel waarop het masker moet worden aangemaakt.

        Returns
        -------
        torch.Tensor, shape (sz, sz), dtype=bool
        """
        return torch.triu(torch.ones(sz, sz, device=device), diagonal=1).bool()

    def encode(self, context: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Encodeer de contextsequentie (N vorige maten) tot geheugen.

        Parameters
        ----------
        context : torch.Tensor, shape (batch, seq_len)
            Token-IDs van de vorige maten aaneengeplakt.

        Returns
        -------
        memory : torch.Tensor, shape (batch, seq_len, d_model)
            Gecontextualiseerde representaties — dit is het "geheugen" waaruit
            de decoder informatie haalt via cross-attention.
        pad_mask : torch.Tensor, shape (batch, seq_len), dtype=bool
            True waar de encoder-invoer PAD is — de decoder negeert deze posities
            in de cross-attention (memory_key_padding_mask).

        Implementatiedetail
        -------------------
        Schaling met √d_model stabiliseert de variantie van de embeddings:
        de embeddingtabel initialiseert met std≈0.02, maar de PE-waarden zijn
        O(1).  Door te schalen met √d_model (≈16 voor d_model=256) worden
        embeddings en PE vergelijkbaar van grootte.
        """
        # Schaal embeddings voor variantiebalans
        h        = self.tok_emb(context) * math.sqrt(self.d_model)
        h        = self.pos_enc(h)                  # voeg positie-informatie toe
        pad_mask = (context == PAD)                 # True = positie mag niet attended worden
        mem      = self.encoder(h, src_key_padding_mask=pad_mask)
        return self.enc_norm(mem), pad_mask          # extra norm na encoder-stapel

    def decode(
        self,
        target: torch.Tensor,
        memory: torch.Tensor,
        mem_pad_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Voer één decoder-stap uit en retourneer logits.

        Parameters
        ----------
        target : torch.Tensor, shape (batch, tgt_len)
            De tot nu toe gegenereerde decoder-tokens (teacher-forcing tijdens
            training, de actueel gegenereerde reeks tijdens inferentie).
        memory : torch.Tensor, shape (batch, seq_len, d_model)
            Encoder-geheugen, uitvoer van encode().
        mem_pad_mask : torch.Tensor, shape (batch, seq_len), dtype=bool
            PAD-masker voor encoder-geheugen (uit encode()).

        Returns
        -------
        logits : torch.Tensor, shape (batch, tgt_len, vocab_size)
            Ongenormeerde logscores voor elk token op elke positie.

        Maskers
        -------
        • tgt_mask (causaal):      decoder ziet alleen voorgaande tokens
        • tgt_pad_mask:            PAD-posities in het doel worden genegeerd
        • mem_pad_mask:            PAD-posities in de encoder-invoer worden genegeerd
        """
        tgt_len  = target.size(1)
        tgt_mask = self._causal_mask(tgt_len, target.device)   # causaal masker
        tgt_pad  = (target == PAD)                              # PAD-masker doel

        h = self.tok_emb(target) * math.sqrt(self.d_model)
        h = self.pos_enc(h)

        h = self.decoder(
            tgt                      = h,
            memory                   = memory,
            tgt_mask                 = tgt_mask,               # causaal: geen future leakage
            tgt_key_padding_mask     = tgt_pad,                # negeer PAD in doel
            memory_key_padding_mask  = mem_pad_mask,           # negeer PAD in encoder
        )
        h = self.dec_norm(h)       # normaliseer na decoder-stapel
        return self.fc(h)          # projecteer naar vocabulaire (ongenormeerd)

    def forward(
        self,
        context: torch.Tensor,   # (batch, seq_len) — de N vorige maten als tokens
        target:  torch.Tensor,   # (batch, tgt_len) — teacher-forcing decoder-invoer
    ) -> torch.Tensor:
        """Volledige encoder-decoder doorgang.

        Parameters
        ----------
        context : torch.Tensor, shape (batch, seq_len)
            Encoder-invoer: de vorige maten aaneengeplakt.
        target : torch.Tensor, shape (batch, tgt_len)
            Decoder-invoer bij teacher forcing: y[:, :-1]
            (alle doeltokens behalve de laatste).

        Returns
        -------
        logits : torch.Tensor, shape (batch, tgt_len, vocab_size)

        Gebruik tijdens training
        ------------------------
        logits = model(X_batch, y_batch[:, :-1])
        loss   = criterion(logits.reshape(-1, vocab_size), y_batch[:, 1:].reshape(-1))
        """
        mem, mem_pad = self.encode(context)
        return self.decode(target, mem, mem_pad)


# ══════════════════════════════════════════════════════════════════════════════
# Training
# ══════════════════════════════════════════════════════════════════════════════

def train_maat_model(
    model: MaatTransformer,
    X: np.ndarray,
    y: np.ndarray,
    epochs: int = 50,
    batch_size: int = 128,
    model_pad: str = "maat_transformer.pt",
    patience: int = 7,
    label_smoothing: float = 0.1,
    callback=None,
) -> dict:
    """Train het MaatTransformer-model met early stopping en checkpointing.

    Optimalisatiestrategie
    -----------------------
    • Optimizer : AdamW met weight_decay=1e-2
                  Adam + L2-regularisatie op de gewichten (voorkomt overfitting).
                  AdamW is de standaard voor Transformers.
    • LR schema : CosineAnnealingLR over het totale aantal epochs.
                  De learning rate volgt een cosinus-curve van lr_max → 0,
                  wat zachter afbouwen geeft dan abrupte stap-verlagingen.
    • Verlies   : CrossEntropyLoss met ignore_index=PAD + label_smoothing=0.1.
                  Label smoothing: i.p.v. harde doelverdeling [0,0,...,1,...,0]
                  gebruikt het [ε/(K-1), ..., 1-ε, ..., ε/(K-1)] met ε=0.1.
                  Dit maakt het model minder zeker van zijn voorspellingen
                  en helpt generalisatie.
    • Gradient clipping : max_norm=1.0.
                  Knipt de gradiëntennorm als die groter is dan 1.0.
                  Transformers zijn gevoelig voor exploderende gradiënten.

    Teacher forcing
    ---------------
    Decoder-invoer  : y[:, :-1]   (MAAT_START t/m voorlaatste token)
    Doel            : y[:, 1:]    (tweede token t/m MAAT_EINDE inclusief)

    Het model leert dus: "gegeven wat de encoder ziet + de voorgaande
    decoder-tokens, wat is het volgende token?"

    Early stopping
    ---------------
    Als de validatiefout `patience` epochs niet verbetert, stopt de training
    en wordt het beste model (laagste val_loss) hersteld vanuit de checkpoint.

    Parameters
    ----------
    model : MaatTransformer
        Een ongetraind of gedeeltelijk getraind model.
    X : np.ndarray, shape (N, seq_len)
        Encoder-invoer (vorige maten als tokens).
    y : np.ndarray, shape (N, maat_len)
        Doelmaten (incl. MAAT_START, tokens, MAAT_EINDE, PAD).
    epochs : int
        Maximum aantal trainingsiteraties.
    batch_size : int
        Aantal monsters per mini-batch.  128 is efficient voor 1540-vocab.
    model_pad : str
        Pad voor het beste-model-checkpoint.
    patience : int
        Aantal epochs zonder verbetering voor early stopping.
    label_smoothing : float
        Label-smoothingfactor (0.0 = geen; 0.1 = aanbevolen).
    callback : callable, optioneel
        Functie met handtekening callback(epoch, max_epoch, tl, vl, va) → bool.
        Geeft True terug om training vroegtijdig te stoppen (bijv. vanuit UI).

    Returns
    -------
    dict
        {'loss': [...], 'val_loss': [...], 'accuracy': [...], 'val_accuracy': [...]}
        Lijsten met één waarde per epoch.
    """
    Path(model_pad).parent.mkdir(parents=True, exist_ok=True)
    device = _get_device()
    print(f"Training op: {device}")
    model = model.to(device)

    # ── Optimizer en learning-rate schema ───────────────────────────────────
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr           = 1e-3,
        weight_decay = 1e-2,   # L2-regularisatie op gewichten (niet embeddings)
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs
    )

    # PAD-tokens tellen niet mee in het verlies; label smoothing regulariseert
    criterion = nn.CrossEntropyLoss(
        ignore_index    = PAD,
        label_smoothing = label_smoothing,
    )

    # ── Data splits ─────────────────────────────────────────────────────────
    X_t     = torch.tensor(X, dtype=torch.long)
    y_t     = torch.tensor(y, dtype=torch.long)
    dataset = TensorDataset(X_t, y_t)

    val_size  = max(1, int(0.1 * len(dataset)))   # 10% validatie
    train_ds, val_ds = random_split(
        dataset, [len(dataset) - val_size, val_size]
    )

    # num_workers=0: noodzakelijk op Windows om multiprocessing-problemen te vermijden
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, num_workers=0
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, num_workers=0
    )

    # ── Trainingsgeschiedenis en early-stopping variabelen ──────────────────
    history = {"loss": [], "val_loss": [], "accuracy": [], "val_accuracy": []}
    best_val_loss = float("inf")
    wait          = 0   # teller: hoeveel epochs zonder verbetering

    # ── Trainings-lus ────────────────────────────────────────────────────────
    for epoch in range(epochs):
        model.train()
        tr_loss = tr_correct = tr_total = 0

        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)

            # Teacher forcing: decoder ziet y[:-1], voorspelt y[1:]
            tgt_in  = yb[:, :-1]   # invoer decoder: alles behalve laatste token
            tgt_out = yb[:, 1:]    # verwachte uitvoer: alles behalve eerste token

            optimizer.zero_grad()
            logits = model(xb, tgt_in)                   # (batch, T-1, vocab)

            # Verliesberekening: reshape naar (batch*(T-1), vocab) vs (batch*(T-1),)
            loss = criterion(
                logits.reshape(-1, model.vocab_size),
                tgt_out.reshape(-1),
            )
            loss.backward()

            # Gradient clipping: voorkomt exploderende gradiënten in diepere lagen
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            # Nauwkeurigheid: alleen over niet-PAD posities
            mask        = tgt_out != PAD
            tr_loss    += loss.item() * len(xb)
            tr_correct += ((logits.argmax(-1) == tgt_out) & mask).sum().item()
            tr_total   += mask.sum().item()

        # ── Validatie ────────────────────────────────────────────────────────
        model.eval()
        vl_loss = vl_correct = vl_total = 0

        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                tgt_in  = yb[:, :-1]
                tgt_out = yb[:, 1:]
                logits  = model(xb, tgt_in)
                loss    = criterion(
                    logits.reshape(-1, model.vocab_size),
                    tgt_out.reshape(-1),
                )
                mask        = tgt_out != PAD
                vl_loss    += loss.item() * len(xb)
                vl_correct += ((logits.argmax(-1) == tgt_out) & mask).sum().item()
                vl_total   += mask.sum().item()

        scheduler.step()   # pas learning rate aan op cosinus-schema

        # ── Statistieken berekenen en opslaan ────────────────────────────────
        tl = tr_loss / max(1, len(train_ds))
        vl = vl_loss / max(1, len(val_ds))
        ta = tr_correct / max(1, tr_total)
        va = vl_correct / max(1, vl_total)

        history["loss"].append(tl)
        history["val_loss"].append(vl)
        history["accuracy"].append(ta)
        history["val_accuracy"].append(va)

        print(
            f"Epoch {epoch + 1}/{epochs}  "
            f"loss={tl:.4f}  acc={ta:.4f}  "
            f"val_loss={vl:.4f}  val_acc={va:.4f}"
        )

        # ── Callback voor externe sturing (bijv. notebook UI) ─────────────────
        if callback is not None and callback(epoch + 1, epochs, tl, vl, va):
            print("Training gestopt via callback.")
            break

        # ── Early stopping en checkpointing ───────────────────────────────────
        if vl < best_val_loss:
            best_val_loss = vl
            wait          = 0
            # Sla beste model op schijf op
            _sla_checkpoint_op(model, model_pad, va)
        else:
            wait += 1
            if wait >= patience:
                print(f"Early stopping na epoch {epoch + 1} (patience={patience}).")
                break

    # ── Herstel het beste model (laagste val_loss) ────────────────────────────
    ck = torch.load(model_pad, map_location="cpu", weights_only=True)
    model.load_state_dict(ck["state_dict"])
    print(f"Beste model hersteld vanuit {model_pad} (val_acc={ck['beste_val_acc']:.4f})")
    return history


# ══════════════════════════════════════════════════════════════════════════════
# Checkpoint opslaan en laden
# ══════════════════════════════════════════════════════════════════════════════

def _sla_checkpoint_op(
    model: MaatTransformer,
    model_pad: str,
    val_acc: float = 0.0,
) -> None:
    """Sla modelgewichten en metadata op als PyTorch checkpoint.

    De checkpoint bevat naast de state_dict alle parameters die nodig zijn
    om het model opnieuw te construeren zonder de originele bouwcode.
    Dit maakt laad_maat_model() mogelijk zonder handmatig maat_len, seq_len
    etc. bij te houden.

    Parameters
    ----------
    model : MaatTransformer
        Het te bewaren model.
    model_pad : str
        Bestandspad voor het checkpoint (bijv. "Models/maat_transformer.pt").
    val_acc : float
        Validatienauwkeurigheid bij dit checkpoint (voor informatiedoeleinden).
    """
    torch.save(
        {
            "state_dict":    model.state_dict(),   # alle gewichten
            "vocab_size":    model.vocab_size,     # voor Embedding-laag
            "seq_len":       model.seq_len,        # encoder-invoerlengte
            "maat_len":      model.maat_len,       # decoder-doellengte
            "d_model":       model.d_model,        # embedding-dimensie
            "model_type":    "maat_transformer",   # voor auto-detectie
            "n_params":      sum(p.numel() for p in model.parameters()),
            "beschrijving":  MaatTransformer.BESCHRIJVING,
            "beste_val_acc": float(val_acc),
        },
        model_pad,
    )


def sla_maat_model_op(model: MaatTransformer, model_pad: str) -> None:
    """Sla een (getraind) MaatTransformer-model op schijf op.

    Gebruik deze functie na het trainen om het model te bewaren voor
    later gebruik (inferentie, verdere training, vergelijking).

    Parameters
    ----------
    model : MaatTransformer
        Het te bewaren model (aanbevolen: in eval()-modus).
    model_pad : str
        Doelpad, bijv. "Models/maat_transformer.pt".
    """
    Path(model_pad).parent.mkdir(parents=True, exist_ok=True)
    _sla_checkpoint_op(model, model_pad)
    print(f"MaatTransformer opgeslagen: {model_pad}")


def laad_maat_model(model_pad: str) -> MaatTransformer:
    """Laad een MaatTransformer-checkpoint van schijf.

    Reconstrueert het model volledig vanuit de opgeslagen metadata —
    geen handmatige specificatie van architectuurparameters nodig.

    Parameters
    ----------
    model_pad : str
        Pad naar het .pt-checkpoint (gemaakt door sla_maat_model_op
        of train_maat_model).

    Returns
    -------
    MaatTransformer
        Het geladen model in eval()-modus op het beste beschikbare toestel.

    Opmerking
    ---------
    weights_only=True vermijdt het uitvoeren van willekeurige pickle-code
    tijdens het laden (veiligheidsmaategel van PyTorch ≥2.0).
    """
    ck = torch.load(model_pad, map_location="cpu", weights_only=True)

    # Reconstrueer model met dezelfde architectuurparameters
    model = MaatTransformer(
        vocab_size = ck["vocab_size"],
        seq_len    = ck["seq_len"],
        maat_len   = ck["maat_len"],
        d_model    = ck.get("d_model", 256),   # fallback voor oudere checkpoints
    )
    model.load_state_dict(ck["state_dict"])

    device = _get_device()
    model  = model.to(device)
    model.eval()
    print(
        f"MaatTransformer geladen: {model_pad} "
        f"(val_acc={ck.get('beste_val_acc', 0):.4f}, "
        f"params={ck.get('n_params', '?'):,})"
    )
    return model


# ══════════════════════════════════════════════════════════════════════════════
# Inferentie — hulpfunctie voor contextvoorbereiding
# ══════════════════════════════════════════════════════════════════════════════

def _context_tensor(
    context_tokens: list[int],
    seq_len: int,
    device: torch.device,
) -> torch.Tensor:
    """Maak een encoder-invoertensor van de juiste lengte.

    Als de contextreeks te kort is, wordt links aangevuld met PAD.
    Als ze te lang is, wordt alleen de laatste seq_len tokens bewaard
    (het model kent alleen de meest recente context).

    Parameters
    ----------
    context_tokens : list[int]
        Aaneengesloten tokens van vorige maten.
    seq_len : int
        Vereiste lengte (= model.seq_len).
    device : torch.device
        Doeltoestel voor de tensor.

    Returns
    -------
    torch.Tensor, shape (1, seq_len), dtype=long
    """
    if len(context_tokens) < seq_len:
        # Links aanvullen met PAD (meest recente context staat rechts)
        context_tokens = [PAD] * (seq_len - len(context_tokens)) + context_tokens
    else:
        # Bewaar alleen de meest recente seq_len tokens
        context_tokens = context_tokens[-seq_len:]

    return torch.tensor([context_tokens], dtype=torch.long).to(device)


# ══════════════════════════════════════════════════════════════════════════════
# Inferentie — temperature sampling
# ══════════════════════════════════════════════════════════════════════════════

def voorspel_volgende_maat(
    model: MaatTransformer,
    context_tokens: list[int],
    temperature: float = 0.8,
    top_k: int = 0,
    max_noten: int = 16,
) -> list[tuple[int, float]]:
    """Genereer de volgende maat via temperature sampling (autoregressief).

    Het model genereert token-voor-token, waarbij elk token op basis van
    de encoder-context + vorige decoder-tokens wordt gesampled.

    Algoritmisch proces
    --------------------
    Initialiseer decoder-reeks: [MAAT_START]

    Herhaal totdat MAAT_EINDE of max_noten bereikt is:
      1. Encodeer context → geheugen (eenmalig, gecached)
      2. Decodeer huidige reeks → logits voor alle posities
      3. Neem logits van de LAATSTE positie (het volgende token)
      4. Pas temperature toe: logits / T
      5. Optioneel Top-K: stel niet-top-K kansen op nul
      6. Normaliseer naar waarschijnlijkheidsverdeling (softmax)
      7. Sample één token

    Temperature-effect
    -------------------
    T = 1.0 → geen effect (standaard softmax)
    T < 1.0 → concentreert kansen → conservatiever, voorspelbaarder
    T > 1.0 → verspreid kansen → diverser, maar risico op incoherentie
    T → 0   → greedy (altijd de meest waarschijnlijke keuze)

    Top-K filtering
    ----------------
    Na temperatuurschaling behouden we alleen de K meest waarschijnlijke
    tokens en stellen we de rest op nul voordat we normaliseren.
    Dit vermijdt dat het model zeer onwaarschijnlijke tokens samples.

    Parameters
    ----------
    model : MaatTransformer
        Een geladen en naar eval() gezet model.
    context_tokens : list[int]
        Aaneengesloten tokens van de vorige maten (encoder-invoer).
    temperature : float
        Samplingtemperatuur (zie hierboven).
    top_k : int
        Grootte Top-K filtering (0 = geen filtering).
    max_noten : int
        Maximaal aantal te genereren noten in de maat.

    Returns
    -------
    list[tuple[int, float]]
        Gegenereerde maat als [(midi_pitch, duur), ...].
    """
    device = next(model.parameters()).device
    model.eval()

    # Bereid encoder-invoer voor
    ctx             = _context_tensor(context_tokens, model.seq_len, device)
    mem, mem_pad    = model.encode(ctx)   # eenmalig encoderen

    gegenereerd = [MAAT_START]   # decoder-reeks begint altijd met MAAT_START

    for _ in range(max_noten + 1):   # +1 voor MAAT_EINDE

        tgt = torch.tensor([gegenereerd], dtype=torch.long).to(device)

        with torch.no_grad():
            logits = model.decode(tgt, mem, mem_pad)   # (1, t, vocab)

        # Neem logits voor de LAATSTE positie (het VOLGENDE te genereren token)
        logit_last = logits[0, -1, :].cpu().numpy().astype(np.float64)

        # ── Temperature sampling ─────────────────────────────────────────────
        # Verdeel logits door T, trek maximum eraf voor numerieke stabiliteit
        log_p  = logit_last / temperature
        log_p -= log_p.max()                 # numerieke stabilisatie
        exp_p  = np.exp(log_p)
        prob   = exp_p / exp_p.sum()         # normaliseer naar kansenverdeling

        # ── Top-K filtering ──────────────────────────────────────────────────
        if top_k > 0 and top_k < len(prob):
            topk_idx = np.argsort(prob)[::-1]          # aflopend gesorteerd
            masker   = np.zeros_like(prob)
            masker[topk_idx[:top_k]] = prob[topk_idx[:top_k]]
            prob = masker / masker.sum()                # hernormaliseer

        # Sample één token volgens de kansenverdeling
        keuze = int(np.random.choice(len(prob), p=prob))

        # Stop bij MAAT_EINDE of PAD (beide zijn geldige stopkansen)
        if keuze in (MAAT_EINDE, PAD):
            break
        gegenereerd.append(keuze)

    # Converteer tokenreeks naar (pitch, duur) events (filtert speciale tokens)
    return decodeer_tokens(gegenereerd)


# ══════════════════════════════════════════════════════════════════════════════
# Inferentie — beam search
# ══════════════════════════════════════════════════════════════════════════════

def beam_search_maat(
    model: MaatTransformer,
    context_tokens: list[int],
    beam_width: int = 5,
    max_noten: int = 16,
    length_penalty: float = 1.0,
) -> list[tuple[int, float]]:
    """Genereer de volgende maat via beam search.

    Beam search is een gestructureerde zoekmethode die meerdere hypothesen
    (sequenties) tegelijk bijhoudt en de beste kiest op basis van
    gecumuleerde logwaarschijnlijkheid.

    Algoritme
    ---------
    Initialiseer beams = [(log_prob=0.0, tokens=[MAAT_START])]

    Herhaal:
      Voor elke beam:
        1. Decodeer huidige tokens → log_softmax over vocab
        2. Breid uit met de top-beam_width tokens
        3. Voeg toe aan kandidatenlijst
      Sorteer kandidaten op genormeerde score
      Houd beste beam_width kandidaten
      Verplaats voltooide hypothesen (eindigend op MAAT_EINDE) naar klaar-lijst

    Kies de beste voltooide (of onvoltooide) hypothese.

    Length Penalty
    --------------
    Zonder lengte-straf kiest beam search vaak korte sequenties (minder tokens
    om een fout te maken).  Length penalty deelt de score door:
        len(tokens)^length_penalty
    Hogere length_penalty beloont langere sequenties.

    Parameters
    ----------
    model : MaatTransformer
        Een geladen model in eval()-modus.
    context_tokens : list[int]
        Encoder-invoer (vorige maten als tokens).
    beam_width : int
        Aantal hypothesen in de beam.  5 is gebruikelijk; meer = langzamer.
    max_noten : int
        Maximale lengte van de gegenereerde maat.
    length_penalty : float
        Schaalfactor voor lengte-normalisatie (1.0 = lineair).

    Returns
    -------
    list[tuple[int, float]]
        Beste gegenereerde maat als [(midi_pitch, duur), ...].
    """
    device = next(model.parameters()).device
    model.eval()

    # Encodeer context eenmalig — hergebruik voor alle beam-stappen
    ctx          = _context_tensor(context_tokens, model.seq_len, device)
    mem, mem_pad = model.encode(ctx)

    # Elke beam is een (gecumuleerde_log_prob, token_reeks) tuple
    beams: list[tuple[float, list[int]]] = [(0.0, [MAAT_START])]
    klaar: list[tuple[float, list[int]]] = []   # voltooide hypothesen

    for _ in range(max_noten + 1):
        kandidaten: list[tuple[float, list[int]]] = []

        for log_p, tokens in beams:
            tgt = torch.tensor([tokens], dtype=torch.long).to(device)
            with torch.no_grad():
                logits = model.decode(tgt, mem, mem_pad)

            # Log-softmax voor gecumuleerde logwaarschijnlijkheden
            log_probs = torch.log_softmax(logits[0, -1], dim=-1).cpu().numpy()

            # Breid uit met beam_width beste opties
            for tok in np.argsort(log_probs)[::-1][:beam_width]:
                tok       = int(tok)
                nieuwe_lp = log_p + float(log_probs[tok])
                nieuwe_t  = tokens + [tok]

                if tok in (MAAT_EINDE, PAD):
                    # Hypothese is voltooid
                    klaar.append((nieuwe_lp, nieuwe_t))
                else:
                    kandidaten.append((nieuwe_lp, nieuwe_t))

        # Sorteer kandidaten op lengte-genormeerde score (aflopend)
        kandidaten.sort(
            key=lambda x: x[0] / max(1, len(x[1])) ** length_penalty,
            reverse=True,
        )
        beams = kandidaten[:beam_width]   # bewaar alleen beste beam_width

        if not beams:
            break   # alle paden zijn voltooid of er zijn geen kandidaten meer

    # Kies beste hypothese uit voltooide + onvoltooide beams
    alle = klaar + beams
    if not alle:
        return []

    beste = max(
        alle,
        key=lambda x: x[0] / max(1, len(x[1])) ** length_penalty
    )
    return decodeer_tokens(beste[1])


# ══════════════════════════════════════════════════════════════════════════════
# Inferentie — meerdere maten genereren
# ══════════════════════════════════════════════════════════════════════════════

def voorspel_meerdere_maten(
    model: MaatTransformer,
    seed_events: list[tuple[int, float]],
    n_maten: int = 8,
    temperature: float = 0.8,
    top_k: int = 0,
    gebruik_beam: bool = False,
    beam_width: int = 5,
    max_noten_per_maat: int = 16,
) -> list[tuple[int, float]]:
    """Genereer n_maten nieuwe maten na een seed-melodie.

    De seed wordt per maat (blokken van max_noten_per_maat events) gecodeerd
    als initiële context voor het model.  Elke gegenereerde maat wordt
    toegevoegd aan de context voor de volgende iteratie.

    Autoregressief generatieproces
    --------------------------------
    1. Codeer seed in maat-blokken → context_tokens
    2. Genereer maat 1 (gebruik beam search of temperature sampling)
    3. Voeg maat 1 toe aan context_tokens
    4. Genereer maat 2 conditioneel op context_tokens
    5. ... herhaal n_maten keer

    Parameters
    ----------
    model : MaatTransformer
        Een geladen model.
    seed_events : list[tuple[int, float]]
        Seed-noten als (midi_pitch, duur) — typisch 4–8 maten uit een MIDI-bestand.
    n_maten : int
        Aantal te genereren maten.
    temperature : float
        Samplingtemperatuur (genegeerd bij gebruik_beam=True).
    top_k : int
        Top-K filtering (genegeerd bij gebruik_beam=True).
    gebruik_beam : bool
        True = beam search (deterministischer, muzikaal coherenter);
        False = temperature sampling (diverser).
    beam_width : int
        Breedte van beam search (alleen bij gebruik_beam=True).
    max_noten_per_maat : int
        Maximale noten per maat (moet overeenkomen met trainingstijd instelling).

    Returns
    -------
    list[tuple[int, float]]
        Platte lijst van alle gegenereerde noten over alle maten.

    Opmerking
    ---------
    Als de context groter is dan model.seq_len, gebruikt _context_tensor()
    automatisch alleen de meest recente seq_len tokens.
    """
    # Bereken maat_len: moet gelijk zijn aan trainingstijd (max_noten + 2)
    maat_len = max_noten_per_maat + 2

    # ── Codeer de seed als initiële context ──────────────────────────────────
    context_tokens: list[int] = []
    for i in range(0, len(seed_events), max_noten_per_maat):
        # Verwerk de seed in blokken van max_noten_per_maat events
        chunk = seed_events[i : i + max_noten_per_maat]
        if chunk:
            context_tokens.extend(codeer_maat(chunk, max_noten_per_maat))

    # ── Genereer n_maten nieuwe maten ────────────────────────────────────────
    gegenereerd: list[tuple[int, float]] = []

    for maat_nr in range(n_maten):
        # Gebruik de meest recente context (max model.seq_len tokens)
        ctx = context_tokens[-model.seq_len:]

        if gebruik_beam:
            maat_ev = beam_search_maat(model, ctx, beam_width, max_noten_per_maat)
        else:
            maat_ev = voorspel_volgende_maat(
                model, ctx, temperature, top_k, max_noten_per_maat
            )

        if not maat_ev:
            # Het model heeft geen noten gegenereerd (ongebruikelijk) — stop
            print(f"Waarschuwing: maat {maat_nr + 1} leverde geen noten op.")
            break

        gegenereerd.extend(maat_ev)

        # Voeg de gegenereerde maat toe als context voor de volgende iteratie
        context_tokens.extend(codeer_maat(maat_ev, max_noten_per_maat))

    return gegenereerd


# ══════════════════════════════════════════════════════════════════════════════
# Bouw een nieuw (ongetraind) model
# ══════════════════════════════════════════════════════════════════════════════

def bouw_maat_transformer(
    vocab_size: int = VOCAB_SIZE,
    venster_maten: int = 8,
    max_noten_per_maat: int = 16,
    d_model: int = 256,
    n_heads: int = 4,
    n_layers: int = 4,
    d_ff: int = 1024,
    dropout: float = 0.1,
) -> MaatTransformer:
    """Construeer een nieuw, ongetraind MaatTransformer-model.

    Dit is de aanbevolen manier om een model te bouwen: alle benodigde
    afmetingen (seq_len, maat_len) worden automatisch berekend.

    Parameters
    ----------
    vocab_size : int
        Tokenwoordenschat.  Standaard VOCAB_SIZE=1540 uit bach_maat_data.
    venster_maten : int
        Aantal vorige maten als encoder-context (moet overeenkomen met
        de waarde gebruikt in maak_maat_sequenties()).
    max_noten_per_maat : int
        Maximale noten per maat (idem).
    d_model : int
        Embedding-dimensie.  256 is geschikt voor het Bach-corpus.
        Verhoog naar 512 voor grotere datasets of diepere modellen.
    n_heads : int
        Aandachtshoofden.  Moet d_model delen (256 / 4 = 64 per hoofd).
    n_layers : int
        Aantal encoder- én decoder-lagen.
    d_ff : int
        Feed-forward dimensie.  Typisch 4× d_model.
    dropout : float
        Dropout-kans (0.1 standaard voor Transformers).

    Returns
    -------
    MaatTransformer
        Ongetraind model, klaar voor train_maat_model().

    Voorbeeld
    ---------
    >>> model = bouw_maat_transformer(venster_maten=8)
    >>> sum(p.numel() for p in model.parameters())
    # ca. 12–15 miljoen parameters voor standaardinstellingen
    """
    maat_len = max_noten_per_maat + 2          # tokens per maat (incl. grenzen)
    seq_len  = venster_maten * maat_len        # totale encoder-invoerlengte

    return MaatTransformer(
        vocab_size = vocab_size,
        seq_len    = seq_len,
        maat_len   = maat_len,
        d_model    = d_model,
        n_heads    = n_heads,
        n_layers   = n_layers,
        d_ff       = d_ff,
        dropout    = dropout,
    )
