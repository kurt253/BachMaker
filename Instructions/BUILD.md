# Bach AI – Bouwopdracht voor Claude Code

## Wat moet je bouwen?

Een Python-project dat een LSTM-neuraal netwerk traint op Bach-koralen,
de eerste 4 maten van een opgegeven MIDI-bestand als startpunt neemt,
het stuk verder schrijft in de stijl van Bach, en de voorspelling
vergelijkt met het origineel via statistieken en een grafiek.

---

## Bestandsstructuur

Maak exact deze bestanden aan:

de root is Documents/Musicprediction

```
root/Scripts
├── bach_model.py        # Module 1: AI-model
├── bach_vergelijk.py    # Module 2: MIDI-verwerking & vergelijking
├── bach_notebook.ipynb  # Jupyter notebook: volledige workflow
├── requirements.txt     # Afhankelijkheden
└── README.md            # Documentatie
```

---

## Module 1 – `bach_model.py`

Bevat uitsluitend herbruikbare functies, geen hoofdprogramma.

### `laad_bach_corpus(max_stukken=200) -> list[int]`
- Laad Bach-koralen via `music21.corpus.getComposer('bach')`
- Gebruik `stuk.recurse().notes` (niet `.flat.notes`, dat werkt niet in music21 v10+)
- `note.Note` → `el.pitch.midi`
- `chord.Chord` → `max(n.pitch.midi for n in el.notes)` (hoogste noot)
- Geef lijst van MIDI-integers terug

### `maak_sequenties(noten, venster=30) -> (X, y, n_vocab, n2i, i2n)`
- Sliding window: elke reeks van `venster` noten → volgende noot
- `n2i` = `{midi_nr: index}`, `i2n` = `{index: midi_nr}`
- `y` als one-hot via `tf.keras.utils.to_categorical`

### `bouw_model(n_vocab, venster=30) -> tf.keras.Model`
Architectuur (in volgorde):
```
Embedding(n_vocab, 128, input_length=venster)
LSTM(512, return_sequences=True) → Dropout(0.3)
LSTM(256, return_sequences=True) → Dropout(0.3)
LSTM(128)                        → Dropout(0.2)
Dense(256, activation='relu')
Dense(n_vocab, activation='softmax')
```
Compile met `loss='categorical_crossentropy'`, `optimizer='adam'`.

### `train_model(model, X, y, epochs=50, batch_size=256, model_pad='bach_model.keras', patience=7) -> History`
- `ModelCheckpoint` met `save_best_only=True`
- `EarlyStopping` met `restore_best_weights=True`
- `validation_split=0.1`

### `sla_model_op(model, n2i, i2n, model_pad, vocab_pad)`
- Sla het Keras-model op via `model.save()`
- Sla `{'noot_naar_idx': n2i, 'idx_naar_noot': i2n}` op via pickle

### `laad_model(model_pad, vocab_pad) -> (model, n2i, i2n)`
- Laad model via `keras.models.load_model()`
- Laad vocabulary via pickle

### `plot_training(history, uitvoer='training_verloop.png')`
- Matplotlib-grafiek met twee panelen: loss en accuracy
- Zowel train als validatie per epoch
- Donker kleurschema (`#1a1a2e` achtergrond)
- Sla op als PNG

---

## Module 2 – `bach_vergelijk.py`

### `lees_midi_met_maten(midi_pad, aantal_seed_maten=4) -> (seed_noten, rest_noten, alle_noten, seed_events, rest_events)`
- Parse via `music21.converter.parse()`
- Neem `stuk.parts[0]`, haal maten op via `.getElementsByClass('Measure')`
- Filter lege maten: `len(list(maat.notes)) > 0`
- Sla anacruse over als `maat.number == 0`
- `seed_events` en `rest_events` zijn lijsten van `(midi_nr, duur)` tuples
- Fallback als geen maten gevonden: platte noten inlezen, eerste kwart = seed

### `voorspel(model, seed_midi, n2i, i2n, venster=30, lengte=None, rest_noten=None, temperature=0.8) -> list[int]`
- `lengte = len(rest_noten)` als niet opgegeven
- Onbekende noten → `min(bekende, key=lambda k: abs(k - midi))` (dichtstbijzijnde)
- Herhaal seed als korter dan venster
- Temperature sampling: `p = exp(log(p)/T) / sum(exp(log(p)/T))`

### `exporteer_midi(seed_events, voorspeld_noten, origineel_noten, uitvoer_prefix) -> dict`
Schrijf drie MIDI-bestanden:
- `{prefix}_seed.mid` – alleen seed, originele nootduren bewaren
- `{prefix}_voorspeld.mid` – seed + voorspelling (duur 0.5 per noot)
- `{prefix}_origineel.mid` – seed + origineel (duur 0.5 per noot)
Geef `{'seed': pad, 'voorspeld': pad, 'origineel': pad}` terug.

### `vergelijk(seed_noten, origineel, voorspeld, uitvoer_prefix) -> dict`
Bereken en print deze statistieken:
- Exacte overeenkomst (%)
- Gemiddelde afwijking in halve tonen
- % noten binnen 1 halve toon
- % noten binnen 2 halve tonen
- Interval-overeenkomst (%)
- Richting-overeenkomst (%)

Grafiek met 5 panelen (donker thema, `#1a1a2e`):
1. Toonhoogtecontour – seed (geel), origineel (blauw), AI (rood stippellijn)
2. Afwijking per noot als staafdiagram
3. Toonhoogte-verdeling als histogram (origineel vs voorspeld)
4. Intervalverdeling als histogram
5. Scorekaart met horizontale balken (groen ≥50%, oranje ≥25%, rood <25%)

Sla grafiek op als `{uitvoer_prefix}_grafiek.png`.

---

## Notebook – `bach_notebook.ipynb`

Zeven cellen in volgorde:

1. **Markdown** – titel en uitleg
2. **Code** – imports + instellingen (MIDI_PAD, SEED_MATEN, MAX_STUKKEN, VENSTER, EPOCHS, BATCH_SIZE, TEMPERATURE, HERGEBRUIK_MODEL, MODEL_PAD, VOCAB_PAD, UITVOER_PREFIX)
3. **Code** – model bouwen of laden (if/else op HERGEBRUIK_MODEL), toon `training_verloop.png` via `IPython.display.Image`
4. **Code** – MIDI inlezen via `lees_midi_met_maten`, print seed en vervolg
5. **Code** – voorspellen via `voorspel`
6. **Code** – MIDI exporteren via `exporteer_midi`, print bestandspaden
7. **Code** – vergelijken via `vergelijk`, toon grafiek via `IPython.display.Image`
8. **Code** – experimenteerlus: test temperatures 0.5, 0.8, 1.2 en print richting-overeenkomst per run

---

## `requirements.txt`

```
music21>=9.0
tensorflow>=2.15
numpy>=1.24
matplotlib>=3.7
jupyter>=1.0
```

---

## Belangrijke technische voetnoten

- Gebruik altijd `stuk.recurse().notes` — `stuk.flat.notes` werkt niet in music21 v10+
- `os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"` bovenaan elk bestand om TF-ruis te onderdrukken
- Alle functies hebben docstrings met Parameters, Returns en een Voorbeeld
- Geen `if __name__ == '__main__'` blokken — alles via functies
- Matplotlib backend op `'Agg'` zetten (`matplotlib.use('Agg')`) voor headless gebruik
