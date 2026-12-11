import argparse
import contextlib
import functools
import json
import os
import re
import struct
import sys
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
from scipy.optimize import linear_sum_assignment
from scipy.signal import stft

SR = 44100
PROBE_PITCHES = (36, 48, 60, 72, 84)
PROBE_VELOCITIES = (50, 110)
PROBE_NOTE_DUR = 1.0
PROBE_TOTAL_DUR = 2.0
RELEASE_TAIL = 4.0
NOTE_DELAY = 0.3
FLOOR_REPEATS = 3
FXP_HEADER_SIZE = 60
DEXED_SYSEX_HEADER = bytes.fromhex("f04300092000")
DEXED_SYSEX_SIZE = 4104
VOICE_SIZE = 128
OPERATOR_FIELDS = (
    "egRate1", "egRate2", "egRate3", "egRate4", "egLevel1", "egLevel2", "egLevel3", "egLevel4",
    "breakpoint", "lScaleDepth", "rScaleDepth",
)
JUCE_ALPHABET = ".ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+"
METRICS = ("stft", "mfcc")
WEIGHTS = {"layer_count": 0.10, "synth_id": 0.20, "patch": 0.50, "end_to_end": 0.20}


@contextlib.contextmanager
def silenced():
    if os.environ.get("VERIFIER_VERBOSE"):
        yield
        return
    sys.stdout.flush()
    sys.stderr.flush()
    saved = [os.dup(1), os.dup(2)]
    null = os.open(os.devnull, os.O_WRONLY)
    os.dup2(null, 1)
    os.dup2(null, 2)
    try:
        yield
    finally:
        os.dup2(saved[0], 1)
        os.dup2(saved[1], 2)
        for fd in (*saved, null):
            os.close(fd)


def quiet(method):
    @functools.wraps(method)
    def wrapper(*args, **kwargs):
        with silenced():
            return method(*args, **kwargs)

    return wrapper


def juce_base64(data):
    bits = np.unpackbits(np.frombuffer(data, dtype=np.uint8), bitorder="little")
    bits = np.pad(bits, (0, -len(bits) % 6))
    values = bits.reshape(-1, 6) @ (1 << np.arange(6))
    return f"{len(data)}." + "".join(JUCE_ALPHABET[v] for v in values)


def juce_unbase64(text):
    size, encoded = text.split(".", 1)
    values = np.array([JUCE_ALPHABET.index(char) for char in encoded])
    bits = ((values[:, None] >> np.arange(6)) & 1).ravel()
    return np.packbits(bits[: int(size) * 8], bitorder="little").tobytes()


def juce_component(state):
    xml = state[8:].rstrip(b"\x00").decode()
    return juce_unbase64(re.search(r"<IComponent>(.*?)</IComponent>", xml, re.S).group(1))


def unpack_voice(packed):
    voice = {}
    for index in range(6):
        op = 6 - index
        block = packed[index * 17 : (index + 1) * 17]
        for name, value in zip(OPERATOR_FIELDS, block[:11]):
            voice[f"op{op}{name}"] = value
        voice[f"op{op}rKeyScale"] = block[11] >> 2
        voice[f"op{op}lKeyScale"] = block[11] & 3
        voice[f"op{op}detune"] = (block[12] >> 3) - 7
        voice[f"op{op}rateScaling"] = block[12] & 7
        voice[f"op{op}keyVelocity"] = block[13] >> 2
        voice[f"op{op}ampModeSens"] = block[13] & 3
        voice[f"op{op}outputLevel"] = block[14]
        voice[f"op{op}frequencyCoarse"] = block[15] >> 1
        voice[f"op{op}mode"] = block[15] & 1
        voice[f"op{op}frequencyFine"] = block[16]
    for number in range(4):
        voice[f"pitchEgRate{number + 1}"] = packed[102 + number]
        voice[f"pitchEgLevel{number + 1}"] = packed[106 + number]
    voice["algorithm"] = packed[110] + 1
    voice["oscKeySync"] = packed[111] >> 3
    voice["feedback"] = packed[111] & 7
    voice["lfoRate"] = packed[112]
    voice["lfoDelay"] = packed[113]
    voice["lfoPmDepth"] = packed[114]
    voice["lfoAmpDepth"] = packed[115]
    voice["pitchModSens"] = packed[116] >> 4
    voice["lfoWaveform"] = (packed[116] >> 1) & 7
    voice["lfoKeySync"] = packed[116] & 1
    voice["transpose"] = packed[117] - 24
    return voice


def dexed_state(default_state, voice):
    xml = juce_component(default_state)[8:].rstrip(b"\x00").decode()

    def replace(match):
        return f'<PARAM id="{match.group(1)}" value="{float(voice.get(match.group(1), match.group(2)))}"/>'

    xml = re.sub(r'<PARAM id="([^"]+)" value="([^"]+)"/>', replace, xml)
    body = xml.encode() + b"\x00"
    return juce_state(b"VC2!" + struct.pack("<I", len(body) - 1) + body)


def juce_state(component):
    xml = (
        '<?xml version="1.0" encoding="UTF-8"?> <VST3PluginState><IComponent>'
        + juce_base64(component)
        + "</IComponent></VST3PluginState>"
    ).encode() + b"\x00"
    return b"VC2!" + struct.pack("<I", len(xml) - 1) + xml

class VitalRenderer:
    @quiet
    def load(self, path):
        self.path = path

    @quiet
    def render_note(self, pitch, velocity, note_dur, total_dur):
        import vita

        synth = vita.Synth()
        if not synth.load_preset(self.path):
            raise ValueError(self.path)
        return synth.render(pitch, velocity / 127.0, note_dur, total_dur)
    
class SurgeRenderer:
    @quiet
    def load(self, path):
        from pedalboard import load_plugin

        data = Path(path).read_bytes()
        if data[:4] != b"CcnK" or data[FXP_HEADER_SIZE : FXP_HEADER_SIZE + 4] != b"sub3":
            raise ValueError(path)
        self.plugin = load_plugin(os.environ["SURGE_VST3"])
        self.plugin.raw_state = juce_state(data[FXP_HEADER_SIZE:])

    @quiet
    def render_note(self, pitch, velocity, note_dur, total_dur):
        import mido

        messages = [
            mido.Message("note_on", note=pitch, velocity=velocity, time=NOTE_DELAY),
            mido.Message("note_off", note=pitch, velocity=0, time=NOTE_DELAY + note_dur),
        ]
        audio = self.plugin(messages, duration=NOTE_DELAY + total_dur, sample_rate=SR, num_channels=2)
        return audio[:, int(NOTE_DELAY * SR) :]

    @quiet
    def render_sequence(self, notes, total_dur):
        import mido

        events = []
        for pitch, start, dur, velocity in notes:
            events.append((NOTE_DELAY + start, 1, pitch, velocity))
            events.append((NOTE_DELAY + start + dur, 0, pitch, 0))
        events.sort(key=lambda e: (e[0], e[1]))  # note_off (0) before note_on (1) on ties

        messages = [
            mido.Message("note_on" if is_on else "note_off", note=p, velocity=v, time=t)
            for t, is_on, p, v in events
        ]
        audio = self.plugin(messages, duration=NOTE_DELAY + total_dur, sample_rate=SR, num_channels=2)
        return audio[:, int(NOTE_DELAY * SR) :]


class DexedRenderer:
    @quiet
    def load(self, path):
        from pedalboard import load_plugin

        data = Path(path).read_bytes()
        if len(data) != DEXED_SYSEX_SIZE or data[:6] != DEXED_SYSEX_HEADER or data[-1] != 0xF7:
            raise ValueError(path)
        self.plugin = load_plugin(os.environ["DEXED_VST3"])
        voice = unpack_voice(data[6 : 6 + VOICE_SIZE])
        self.plugin.raw_state = dexed_state(self.plugin.raw_state, voice)

    @quiet
    def render_note(self, pitch, velocity, note_dur, total_dur):
        import mido

        messages = [
            mido.Message("note_on", note=pitch, velocity=velocity, time=NOTE_DELAY),
            mido.Message("note_off", note=pitch, velocity=0, time=NOTE_DELAY + note_dur),
        ]
        audio = self.plugin(messages, duration=NOTE_DELAY + total_dur, sample_rate=SR, num_channels=2)
        return audio[:, int(NOTE_DELAY * SR) :]

    @quiet
    def render_sequence(self, notes, total_dur):
        import mido

        events = []
        for pitch, start, dur, velocity in notes:
            events.append((NOTE_DELAY + start, 1, pitch, velocity))
            events.append((NOTE_DELAY + start + dur, 0, pitch, 0))
        events.sort(key=lambda e: (e[0], e[1]))  # note_off (0) before note_on (1) on ties

        messages = [
            mido.Message("note_on" if is_on else "note_off", note=p, velocity=v, time=t)
            for t, is_on, p, v in events
        ]
        audio = self.plugin(messages, duration=NOTE_DELAY + total_dur, sample_rate=SR, num_channels=2)
        return audio[:, int(NOTE_DELAY * SR) :]


RENDERERS = {"vital": VitalRenderer, "surge": SurgeRenderer, "dexed": DexedRenderer}


def to_mono(audio):
    audio = np.asarray(audio, dtype=np.float64)
    if audio.ndim == 2:
        audio = audio.mean(axis=0)
    return audio


def fit_length(audio, length):
    fitted = np.zeros(length)
    used = min(length, len(audio))
    fitted[:used] = audio[:used]
    return fitted


def normalize(audio):
    rms = np.sqrt(np.mean(audio**2))
    return audio / max(rms, 1e-9)


def stft_distance(a, b):
    total = 0.0
    for n_fft in (512, 1024, 2048):
        _, _, za = stft(a, nperseg=n_fft, noverlap=n_fft * 3 // 4)
        _, _, zb = stft(b, nperseg=n_fft, noverlap=n_fft * 3 // 4)
        total += np.mean(np.abs(np.log(np.abs(za) + 1e-4) - np.log(np.abs(zb) + 1e-4)))
    return total / 3


def mfcc_distance(a, b):
    ma = librosa.feature.mfcc(y=a.astype(np.float32), sr=SR, n_mfcc=20)[1:].ravel()
    mb = librosa.feature.mfcc(y=b.astype(np.float32), sr=SR, n_mfcc=20)[1:].ravel()
    cosine = ma @ mb / max(np.linalg.norm(ma) * np.linalg.norm(mb), 1e-9)
    return 1.0 - cosine


def compare(a, b):
    a, b = normalize(a), normalize(b)
    return {"stft": float(stft_distance(a, b)), "mfcc": float(mfcc_distance(a, b))}


def mean_distances(list_of_distances):
    return {name: float(np.mean([d[name] for d in list_of_distances])) for name in METRICS}


def normalized_score(distances, floor, random):
    scores = []
    for name in METRICS:
        span = max(random[name] - floor[name], 1e-9)
        scores.append(np.clip((random[name] - distances[name]) / span, 0.0, 1.0))
    return float(np.mean(scores))


def load_renderer(synth, preset_path):
    renderer = RENDERERS[synth]()
    renderer.load(str(preset_path))
    return renderer


def render_probes(renderer):
    length = int(PROBE_TOTAL_DUR * SR)
    return [
        fit_length(to_mono(renderer.render_note(pitch, velocity, PROBE_NOTE_DUR, PROBE_TOTAL_DUR)), length)
        for pitch in PROBE_PITCHES
        for velocity in PROBE_VELOCITIES
    ]


def probe_distance(probes_a, probes_b):
    return mean_distances([compare(a, b) for a, b in zip(probes_a, probes_b)])


def layer_duration(notes):
    return max(start + dur for _, start, dur, _ in notes) + RELEASE_TAIL

def fade_out(audio, fade_sec=0.02):
    n = min(int(fade_sec * SR), len(audio))
    if n > 0:
        audio = audio.copy()
        audio[-n:] *= np.linspace(1.0, 0.0, n)
    return audio

def render_notes(renderer, notes):
    total_dur = layer_duration(notes)
    length = int(total_dur * SR)
    if hasattr(renderer, "render_sequence"):
        return fit_length(to_mono(renderer.render_sequence(notes, total_dur)), length)

    out = np.zeros(length)
    for pitch, start, dur, velocity in notes:
        note = fade_out(to_mono(renderer.render_note(pitch, velocity, dur, dur + RELEASE_TAIL)))
        begin = int(start * SR)
        end = min(length, begin + len(note))
        if end > begin:
            out[begin:end] += note[: end - begin]
    return out


def load_instance(instance_dir):
    root = Path(instance_dir)
    layers = json.loads((root / "layers.json").read_text())["layers"]
    return root, layers


def reference_renderer(root, layer):
    return load_renderer(layer["synth"], root / layer["preset"])


def calibrate(instance_dir, random_dir):
    root, layers = load_instance(instance_dir)
    calibration = []
    for number, layer in enumerate(layers, 1):
        print(f"  calibrating layer {number}/{len(layers)} ({layer['synth']})", flush=True)
        notes = layer["notes"]
        reference = reference_renderer(root, layer)
        ref_probes = render_probes(reference)
        ref_stem = render_notes(reference, notes)
        repeats = [reference_renderer(root, layer) for _ in range(FLOOR_REPEATS)]
        floor = {
            "probe": mean_distances([probe_distance(ref_probes, render_probes(again)) for again in repeats]),
            "stem": mean_distances([compare(ref_stem, render_notes(again, notes)) for again in repeats]),
        }
        probe_runs, stem_runs = [], []
        reference_bytes = (root / layer["preset"]).read_bytes()
        pool = Path(random_dir) / layer["synth"]
        if not pool.is_dir():
            raise FileNotFoundError(f"missing folder {pool}")
        for path in sorted(pool.iterdir()):
            if path.is_file() and path.read_bytes() == reference_bytes:
                continue
            try:
                renderer = load_renderer(layer["synth"], path)
                probe_runs.append(probe_distance(ref_probes, render_probes(renderer)))
                stem_runs.append(compare(ref_stem, render_notes(renderer, notes)))
            except Exception:
                continue
        if not probe_runs:
            raise ValueError(f"no usable random presets for {layer['synth']} in {pool}")
        random = {"probe": mean_distances(probe_runs), "stem": mean_distances(stem_runs)}
        calibration.append({"floor": floor, "random": random})
    (root / "calibration.json").write_text(json.dumps({"layers": calibration}, indent=2))
    return calibration


def load_submission(submission_dir):
    submitted = []
    for path in sorted(Path(submission_dir, "presets").glob("*/*")):
        synth = path.parent.name
        if synth not in RENDERERS or not path.is_file():
            continue
        try:
            renderer = load_renderer(synth, path)
            probes = render_probes(renderer)
        except Exception:
            continue
        submitted.append({"synth": synth, "file": path.name, "renderer": renderer, "probes": probes})
    return submitted


def score_submission(instance_dir, submission_dir):
    root, layers = load_instance(instance_dir)
    calibration = json.loads((root / "calibration.json").read_text())["layers"]
    submitted = load_submission(submission_dir)
    n_ref = len(layers)
    if not submitted:
        return {"score": 0.0, "gate": "no loadable preset submitted"}

    ref_probes = [render_probes(reference_renderer(root, layer)) for layer in layers]
    cost = np.array(
        [[probe_distance(ref, s["probes"])["stft"] for ref in ref_probes] for s in submitted]
    )
    rows, cols = linear_sum_assignment(cost)

    details, synth_hits, patch_scores, stem_scores = [], 0, [], []
    for row, col in zip(rows, cols):
        agent, layer, cal = submitted[row], layers[col], calibration[col]
        synth_ok = agent["synth"] == layer["synth"]
        patch = normalized_score(
            probe_distance(ref_probes[col], agent["probes"]), cal["floor"]["probe"], cal["random"]["probe"]
        )
        ref_stem = render_notes(reference_renderer(root, layer), layer["notes"])
        agent_stem = render_notes(agent["renderer"], layer["notes"])
        stem = normalized_score(compare(ref_stem, agent_stem), cal["floor"]["stem"], cal["random"]["stem"])
        synth_hits += synth_ok
        patch_scores.append(patch)
        stem_scores.append(stem)
        details.append(
            {
                "reference_layer": int(col),
                "agent_file": f"{agent['synth']}/{agent['file']}",
                "synth_correct": bool(synth_ok),
                "patch_similarity": round(patch, 4),
                "end_to_end": round(stem, 4),
            }
        )

    components = {
        "layer_count": max(0.0, 1.0 - abs(len(submitted) - n_ref) / n_ref),
        "synth_id": synth_hits / n_ref,
        "patch": sum(patch_scores) / n_ref,
        "end_to_end": sum(stem_scores) / n_ref,
    }
    extra_layers_factor = min(1.0, n_ref / len(submitted))
    quality = sum(WEIGHTS[name] * components[name] for name in ("synth_id", "patch", "end_to_end"))
    score = WEIGHTS["layer_count"] * components["layer_count"] + extra_layers_factor * quality
    return {
        "score": round(score, 4),
        "extra_layers_factor": round(extra_layers_factor, 4),
        "components": {name: round(value, 4) for name, value in components.items()},
        "matches": details,
    }


def render_reference_audio(instance_dir):
    root, layers = load_instance(instance_dir)
    stems = [render_notes(reference_renderer(root, layer), layer["notes"]) * layer.get("gain", 1.0) for layer in layers]
    mix = np.zeros(max(len(stem) for stem in stems))
    for stem in stems:
        mix[: len(stem)] += stem
    mix /= max(1.0, np.abs(mix).max() / 0.95)
    sf.write(root / "reference_audio.wav", mix, SR)


def check_renderer(synth, preset):
    audio = to_mono(load_renderer(synth, preset).render_note(60, 100, 1.0, 2.0))
    print({"samples": len(audio), "rms": float(np.sqrt(np.mean(audio**2))), "peak": float(np.abs(audio).max())})


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    cal = sub.add_parser("calibrate")
    cal.add_argument("instance_dir")
    cal.add_argument("random_dir")
    score = sub.add_parser("score")
    score.add_argument("instance_dir")
    score.add_argument("submission_dir")
    ref = sub.add_parser("reference")
    ref.add_argument("instance_dir")
    check = sub.add_parser("check")
    check.add_argument("synth")
    check.add_argument("preset")
    args = parser.parse_args()

    if args.command == "calibrate":
        calibrate(args.instance_dir, args.random_dir)
    elif args.command == "score":
        print(json.dumps(score_submission(args.instance_dir, args.submission_dir), indent=2))
    elif args.command == "reference":
        render_reference_audio(args.instance_dir)
    else:
        check_renderer(args.synth, args.preset)


if __name__ == "__main__":
    main()