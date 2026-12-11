# synthesizer_matching_instance_N

A proposed task for Agents' Last Exam task family in music production. The agent hears a recording of one to three layered synthesiser sounds made with Dexed, Vital or Surge XT. It must work out how many layers there are, which synth made each layer, and recreate each patch, then export one preset per layer. The presets are scored by rendering them and comparing the audio with the reference.

## Tasks

Two difficulty dimensions: the number of layered synths (1, 2, 3) and the patch tier.

- **Light:** starts from the synth's initial patch, with at most three parameters changed.
- **Heavy:** more than ten parameters changed from the initial patch.

| Task | Layers | Patch tier | Synths |
|---|---|---|---|
| `synthesizer_matching_instance_1` | 1 | Light | Vital |
| `synthesizer_matching_instance_2` | 1 | Heavy | Dexed |
| `synthesizer_matching_instance_3` | 2 | Light | Surge XT + Dexed |
| `synthesizer_matching_instance_4` | 2 | Heavy | Vital + Surge XT |
| `synthesizer_matching_instance_5` | 3 | Light | Vital + Dexed + Surge XT |
| `synthesizer_matching_instance_6` | 3 | Heavy | Dexed + Surge XT + Vital |

## Task files

```
verifier.py
requirements.txt
README.md
build_tasks.py                     authoring tool, not needed for scoring
midi_to_notes.py                   authoring tool, not needed for scoring
tasks/synthesizer_matching_instance_N/
├── input/
│   └── reference_audio.wav        what the agent receives
└── reference/                     used only for scoring
    ├── layers.json
    ├── calibration.json
    └── presets/<synth>/           reference presets, one per layer
```

## What the agent submits

One preset per layer, in the synth's native format:

| Synth | Path | Format |
|---|---|---|
| Vital | `output/presets/vital/<name>.vital` | Vital preset |
| Surge XT | `output/presets/surge/<name>.fxp` | Surge patch |
| Dexed | `output/presets/dexed/<name>.syx` | 32-voice cartridge sysex (4104 bytes), patch in slot 1 |

Melody, MIDI and audio exports are not needed. A preset that does not load in its synth is ignored.

## Running the verifier

```bash
pip install -r requirements.txt
export SURGE_VST3="/path/to/Surge XT.vst3"
export DEXED_VST3="/path/to/Dexed.vst3"
python verifier.py score tasks/synthesizer_matching_instance_1/reference <output_dir>
```

`<output_dir>` is the folder that contains `presets/<synth>/...`. The command prints a JSON report with the score, its components and the layer matching.

Requirements:
- Python packages in `requirements.txt` (`vita` provides Vital rendering, and `pretty_midi` is only used by the task-building scripts).
- Surge XT VST3 (version: FILL IN) and Dexed VST3 (version: FILL IN), loaded through `pedalboard`.
- Vital (version: FILL IN), installed so that `vita` can render its presets.

Other commands: `python verifier.py check <vital|surge|dexed> <preset>` renders one note to confirm a synth loads, and `python verifier.py calibrate <reference_dir> <random_presets_dir>` regenerates `calibration.json`.

## Scoring

| Component | Weight | Definition |
|---|---|---|
| Layer count | 0.10 | `1 − \|submitted − reference\| / reference`, floored at 0 |
| Synth identification | 0.20 | Fraction of reference layers whose matched preset is for the correct synth |
| Patch similarity | 0.50 | Probe-render similarity between matched presets |
| End-to-end similarity | 0.20 | Similarity of both presets playing the reference notes |

If no submitted preset loads, the score is 0. The last three components are multiplied by `min(1, reference layers / submitted presets)`, so extra presets are penalised.

**Matching.** Submitted presets are matched one-to-one to reference layers by minimising the spectral distance between their probe renders (Hungarian assignment).

**Probe renders.** Each preset plays the same fixed notes: five pitches at two velocities, sustained and then released. This compares patches independently of any melody.

**End-to-end renders.** Each submitted preset plays the notes of the reference layer it is matched to, and the result is compared with the reference stem. Surge XT and Dexed render the notes as one sequence in a single pass. Vital renders each note separately and sums them.

**Distances.** Audio is loudness-normalised before comparison. Two distances are computed: a multi-resolution STFT log-magnitude distance and an MFCC cosine distance.

**Calibration.** Each distance is scaled per layer between two reference points stored in `calibration.json`:
- *Floor* (score 1): the distance between renders of the reference preset itself, averaged over three fresh loads. This absorbs plugin randomness such as random phase.
- *Random* (score 0): the mean distance between the reference and ten installed factory presets of the same synth.

The score for a layer is the average of the two distances' scaled values, clipped to [0, 1].

## JSON files

### `layers.json`

```json
{
  "layers": [
    {
      "synth": "vital",
      "preset": "presets/vital/layer_1.vital",
      "gain": 1.0,
      "notes": [[36, 0.0, 0.5, 100], [43, 0.5, 0.5, 90]]
    }
  ]
}
```

| Field | Meaning |
|---|---|
| `synth` | `vital`, `surge` or `dexed` |
| `preset` | Reference preset path, relative to `reference/` |
| `gain` | Level in the mixdown |
| `notes` | List of `[pitch, start_seconds, duration_seconds, velocity]`. Pitch is a MIDI number and velocity is 0 to 127 |

### `calibration.json`

One entry per layer with the two reference points for the probe renders and the stem render, for both distances (`stft`, `mfcc`):

```json
{
  "layers": [
    {
      "floor":  {"probe": {"stft": 0.0, "mfcc": 0.0}, "stem": {"stft": 0.0, "mfcc": 0.0}},
      "random": {"probe": {"stft": 0.0, "mfcc": 0.0}, "stem": {"stft": 0.0, "mfcc": 0.0}}
    }
  ]
}
```

## Creating your own tasks

Two helper scripts turn authored presets and MIDI files into complete task folders. They are not needed for scoring.

| Script | Purpose |
|---|---|
| `midi_to_notes.py` | Converts a MIDI file to the `notes` list used in `layers.json`. |
| `build_tasks.py` | Builds every task folder in one go: `layers.json`, `reference_audio.wav` and `calibration.json`. |

### Folder layout before building

```
random_presets/<synth>/                           about ten factory presets per synth
tasks/synthesizer_matching_instance_N/reference/
├── midi/layer_1.mid                              one MIDI file per layer
└── presets/<synth>/layer_1.<ext>                 reference preset, named like its MIDI file
```

### Steps

1. Author one preset per layer in the synth (`.vital`, `.fxp`, or a Dexed cartridge `.syx` with the patch in slot 1) and save it in `reference/presets/<synth>/`.
2. Write one MIDI file per layer, with a distinct register and rhythm so the layers are easy to tell apart, and save it in `reference/midi/` with the same base name as its preset (`layer_1.vital` with `layer_1.mid`).
3. Put about ten installed factory presets per synth in `random_presets/<synth>/`. Do not put your own reference presets there.
4. Install the requirements, set `SURGE_VST3` and `DEXED_VST3`, and run:

```bash
python build_tasks.py
```

For every `tasks/synthesizer_matching_instance_N/` folder the build:
- pairs each preset with the MIDI file of the same name,
- writes `reference/layers.json` (a `gain` you edited by hand is kept),
- renders `reference/reference_audio.wav` and copies it to `input/reference_audio.wav`,
- creates an empty `output/` folder,
- writes `reference/calibration.json` from `random_presets/`.

Options:

| Option | Effect |
|---|---|
| `--only 1 3` | Build only those tasks |
| `--skip-calibration` | Skip the calibration step |
| `--tasks-dir`, `--random-dir` | Use other folders than `tasks` and `random_presets` |

A task stops with a message instead of building when a MIDI file has no preset (or the reverse), a MIDI file has no notes, a folder under `presets/` is not `vital`, `surge` or `dexed`, or `random_presets/<synth>` has no usable preset. The summary at the end lists every task that failed. Task folders must be named `synthesizer_matching_instance_N`.

### Converting a single MIDI file

```bash
python midi_to_notes.py layer_1.mid
```

This prints the `notes` list as JSON, ready to paste into `layers.json` if you write that file by hand. All tracks in the file are merged, so export one layer per file. Controllers such as sustain pedal and pitch bend are ignored.

### Tips

- Dexed reference patches should have LFO key sync on and avoid random (sample-and-hold) LFO waves. A free-running LFO makes two renders of the same patch differ, which raises the noise floor in `calibration.json`.
- Calibration takes a while, because every layer is rendered against each random preset. Use `--only` to rebuild just the tasks you changed.

## Presets and licensing

All reference presets were authored by the task creator, so no third-party preset content is distributed. The factory presets used for the *random* baseline are not included in the submission. Scoring the existing tasks does not need them. Only building new tasks or regenerating `calibration.json` does. Anyone building their own tasks supplies their own, as described above.