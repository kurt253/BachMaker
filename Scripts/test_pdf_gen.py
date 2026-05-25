"""Tijdelijk testscript voor schrijf_pdf()."""
import sys, os, traceback
sys.path.insert(0, os.path.dirname(__file__))
os.chdir(os.path.dirname(__file__))

from music21 import stream, note as m21note, tempo as m21tempo

# Bouw een eenvoudige test-score (C-majeur toonladder)
s = stream.Score()
d = stream.Part()
d.insert(0, m21tempo.MetronomeMark(number=90))
for midi_nr in [60, 62, 64, 65, 67, 69, 71, 72]:
    n = m21note.Note()
    n.pitch.midi = midi_nr
    n.duration.quarterLength = 1.0
    d.append(n)
s.append(d)

uitvoer_map = os.path.join(os.path.dirname(__file__), '..', 'data', 'uitvoer')
os.makedirs(uitvoer_map, exist_ok=True)
midi_pad = os.path.join(uitvoer_map, 'test_pdf.mid')
s.write('midi', fp=midi_pad)
print(f'MIDI geschreven: {midi_pad}')

try:
    from bach_vergelijk import schrijf_pdf
    resultaat = schrijf_pdf(s, midi_pad)
    print(f'PDF resultaat: {resultaat}')
except Exception:
    traceback.print_exc()
