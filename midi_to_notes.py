import json
import sys

import pretty_midi


def midi_to_notes(path):
    midi = pretty_midi.PrettyMIDI(path)
    notes = [n for instrument in midi.instruments for n in instrument.notes]
    notes.sort(key=lambda n: n.start)
    return [[n.pitch, round(n.start, 3), round(n.end - n.start, 3), n.velocity] for n in notes]


if __name__ == "__main__":
    print(json.dumps(midi_to_notes(sys.argv[1])))