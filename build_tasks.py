import argparse
import json
import shutil
import sys
from pathlib import Path

import verifier
from midi_to_notes import midi_to_notes

PREFIX = "synthesizer_matching_instance_"


def task_number(path):
    return int(path.name[len(PREFIX):])


def find_midi(midi_dir, stem):
    for suffix in (".mid", ".midi"):
        path = midi_dir / f"{stem}{suffix}"
        if path.exists():
            return path
    raise FileNotFoundError(f"no MIDI file named {stem}.mid in {midi_dir}")


def existing_gains(reference_dir):
    path = reference_dir / "layers.json"
    if not path.exists():
        return {}
    try:
        return {layer["preset"]: layer.get("gain", 1.0) for layer in json.loads(path.read_text())["layers"]}
    except (ValueError, KeyError, TypeError):
        return {}


def collect_layers(reference_dir):
    presets_dir = reference_dir / "presets"
    midi_dir = reference_dir / "midi"
    if not presets_dir.is_dir():
        raise FileNotFoundError(f"missing folder {presets_dir}")
    gains = existing_gains(reference_dir)
    layers, stems = [], set()
    for synth_dir in sorted(presets_dir.iterdir()):
        if synth_dir.name.startswith("."):
            continue
        if not synth_dir.is_dir() or synth_dir.name not in verifier.RENDERERS:
            raise ValueError(f"unexpected item in presets/: {synth_dir.name} (use vital, surge or dexed)")
        for preset in sorted(synth_dir.iterdir()):
            if preset.name.startswith("."):
                continue
            if preset.stem in stems:
                raise ValueError(f"two presets share the name {preset.stem}")
            stems.add(preset.stem)
            notes = midi_to_notes(str(find_midi(midi_dir, preset.stem)))
            if not notes:
                raise ValueError(f"{preset.stem}: the MIDI file has no notes")
            relative = f"presets/{synth_dir.name}/{preset.name}"
            layers.append(
                {"synth": synth_dir.name, "preset": relative, "gain": gains.get(relative, 1.0), "notes": notes}
            )
    if not layers:
        raise ValueError("no presets found")
    midi_stems = {p.stem for p in midi_dir.iterdir() if not p.name.startswith(".")}
    unmatched = sorted(midi_stems - stems)
    if unmatched:
        raise ValueError(f"MIDI files without a preset: {', '.join(unmatched)}")
    layers.sort(key=lambda layer: Path(layer["preset"]).stem)
    return layers


def build_task(task_dir, random_dir, calibrate):
    reference_dir = task_dir / "reference"
    layers = collect_layers(reference_dir)
    (reference_dir / "layers.json").write_text(json.dumps({"layers": layers}, indent=2))
    print("  rendering reference audio", flush=True)
    verifier.render_reference_audio(reference_dir)
    (task_dir / "input").mkdir(exist_ok=True)
    (task_dir / "output").mkdir(exist_ok=True)
    shutil.copy(reference_dir / "reference_audio.wav", task_dir / "input" / "reference_audio.wav")
    if calibrate:
        verifier.calibrate(reference_dir, random_dir)
    return len(layers)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks-dir", default="tasks")
    parser.add_argument("--random-dir", default="random_presets")
    parser.add_argument("--skip-calibration", action="store_true")
    parser.add_argument("--only", type=int, nargs="*")
    args = parser.parse_args()

    tasks = sorted(Path(args.tasks_dir).glob(f"{PREFIX}*"), key=task_number)
    if args.only:
        tasks = [task for task in tasks if task_number(task) in args.only]
    failures = []
    for number, task in enumerate(tasks, 1):
        print(f"[{number}/{len(tasks)}] {task.name}", flush=True)
        try:
            n_layers = build_task(task, Path(args.random_dir), not args.skip_calibration)
            print(f"  ok ({n_layers} layers)")
        except Exception as error:
            failures.append((task.name, error))
            print(f"  FAILED: {error}")
    print(f"\n{len(tasks) - len(failures)} of {len(tasks)} tasks built")
    for name, error in failures:
        print(f"  {name}: {error}")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()