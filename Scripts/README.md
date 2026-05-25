# Bach AI – Melodiegenerator

Een LSTM-neuraal netwerk dat traint op Bach-koralen, de eerste N maten van een
MIDI-bestand als startpunt neemt, het stuk verder schrijft in de stijl van Bach,
en de voorspelling vergelijkt met het origineel via statistieken en een grafiek.

## Bestandsstructuur

```
Scripts/
├── bach_model.py        # Module 1: AI-model (laden, trainen, opslaan, data cachen)
├── bach_vergelijk.py    # Module 2: MIDI-verwerking en vergelijking
├── bach_midi_invoer.py  # Module 3: Interactieve MIDI-invoer en aanvulling
├── bach_notebook.ipynb  # Volledige interactieve workflow
├── requirements.txt     # Python-afhankelijkheden
└── README.md            # Dit bestand

data/
├── training/            # Gecachede trainingsdata
│   ├── trainingsdata.npz
│   └── bach_vocab.pkl
├── model/               # Modelcheckpoint
│   └── bach_model.pt
├── midi/
│   └── aanvulling/      # 4 Bach MIDI-bestanden voor aanvulling
├── uitvoer/             # Gegenereerde MIDI + vergelijkingsgrafieken
└── grafieken/           # Trainingsverloopgrafiek
```

## Installatie

```bash
pip install -r requirements.txt
```

## Gebruik

Open `bach_notebook.ipynb` in Jupyter en voer de cellen uit in volgorde.

### Instellingen (cel 1)

| Variabele | Standaard | Betekenis |
|-----------|-----------|-----------|
| `MIDI_PAD` | `../data/midi/aanvulling/bach_aanvulling_01.mid` | MIDI-bestand om te analyseren |
| `SEED_MATEN` | `4` | Aantal maten als startpunt voor de AI |
| `MAX_STUKKEN` | `200` | Aantal Bach-stukken voor training |
| `VENSTER` | `30` | Aantal noten dat het LSTM-model ziet |
| `EPOCHS` | `50` | Maximum aantal trainingsepoches |
| `TEMPERATURE` | `0.8` | Creativiteit (lager = conservatiever) |
| `HERGEBRUIK_MODEL` | `False` | `True` om bestaand model te laden |
| `MODEL_PAD` | `../data/model/bach_model.pt` | Pad voor het modelcheckpoint |
| `DATA_PAD` | `../data/training/trainingsdata.npz` | Pad voor gecachede trainingsdata |

## Modules

### `bach_model.py`

- `laad_bach_corpus(max_stukken)` – laad Bach-koralen als MIDI-integers
- `maak_sequenties(noten, venster)` – sliding-window trainingsdata
- `sla_trainingsdata_op(X, y, n2i, i2n, data_pad, vocab_pad)` – sla trainingsdata op schijf op
- `laad_trainingsdata(data_pad, vocab_pad)` – laad gecachede trainingsdata
- `bouw_model(n_vocab, venster)` – LSTM-architectuur (Embedding + 3x LSTM + Dense)
- `train_model(...)` – training met early stopping en checkpointing
- `sla_model_op(...)` / `laad_model(...)` – opslaan en laden
- `plot_training(history)` – trainingsverloopgrafiek (donker thema)

### `bach_vergelijk.py`

- `lees_midi_met_maten(midi_pad, seed_maten)` – MIDI inlezen, seed en vervolg splitsen
- `voorspel(model, seed, ...)` – melodiegeneratie via temperature sampling
- `exporteer_midi(...)` – drie MIDI-bestanden: seed, voorspeld, origineel
- `vergelijk(...)` – statistieken + 5-panelen vergelijkingsgrafiek

### `bach_midi_invoer.py`

- `bereid_midi_voor(midi_pad, n_maten, uitvoer_map)` – extraheer seed, sla op als MIDI
- `vervolledige_midi(midi_pad, n_maten, model, ...)` – volledige aanvulworkflow voor een nieuw bestand

## Uitvoer

Na het draaien van het notebook:

| Bestand | Map | Inhoud |
|---------|-----|--------|
| `bach_model.pt` | `data/model/` | Getraind PyTorch-model |
| `bach_vocab.pkl` | `data/training/` | Noot-vocabulaire |
| `trainingsdata.npz` | `data/training/` | Gecachede trainingssequenties |
| `training_verloop.png` | `data/grafieken/` | Loss- en nauwkeurigheidsgrafiek |
| `bach_aanvulling_0*.mid` | `data/midi/aanvulling/` | 4 Bach MIDI-bestanden |
| `bach_output_seed.mid` | `data/uitvoer/` | Eerste N maten (seed) |
| `bach_output_voorspeld.mid` | `data/uitvoer/` | Seed + AI-voortzetting |
| `bach_output_origineel.mid` | `data/uitvoer/` | Seed + origineel vervolg |
| `bach_output_grafiek.png` | `data/uitvoer/` | Vergelijkingsgrafiek (5 panelen) |
