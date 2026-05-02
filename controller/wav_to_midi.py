"""Offline audio -> MIDI file converter.

Takes a `.wav` (e.g. ``last_take.wav``) and writes a `.mid` you can drag
straight into any DAW. No Ableton / OSC involved.

Two transcription engines are supported:

* ``--engine basic-pitch`` (default) — Spotify's neural transcriber.
  More forgiving of breath, vibrato, and consonants than pYIN, and
  generally much more accurate for hummed/sung input.
* ``--engine pyin`` — the existing `librosa.pyin` pipeline from
  :mod:`controller.audio_to_midi`. Faster, lighter, but less accurate.

Optionally records a fresh take from the default mic before transcribing
(``--record SECONDS``). Useful for quickly re-doing ``last_take.wav``
without spinning up Live.

Examples
--------
    python -m controller.wav_to_midi last_take.wav
    python -m controller.wav_to_midi last_take.wav --record 8
    python -m controller.wav_to_midi last_take.wav -o melody.mid --bpm 120
    python -m controller.wav_to_midi last_take.wav --engine pyin --bpm 120
"""

from __future__ import annotations

import argparse
import logging
import sys
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import numpy as np


log = logging.getLogger("voyo.wav_to_midi")


_NOTE_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")


def _midi_to_name(pitch: int) -> str:
    return "{}{}".format(_NOTE_NAMES[pitch % 12], (pitch // 12) - 1)


@dataclass(frozen=True)
class TimedNote:
    """Note in absolute seconds — the lingua franca for both engines."""
    pitch: int
    start_s: float
    end_s: float
    velocity: int


# ---------------------------------------------------------------------------
# Engine: basic-pitch (Spotify, neural)
# ---------------------------------------------------------------------------

def _transcribe_basic_pitch(
    wav_path: Path,
    onset_threshold: float = 0.5,
    frame_threshold: float = 0.3,
    minimum_note_length_ms: float = 80.0,
    minimum_frequency: float = 110.0,
    maximum_frequency: float = 800.0,
) -> List[TimedNote]:
    # Lazy imports so a `pyin`-only run doesn't pay basic-pitch's load cost.
    from basic_pitch.inference import predict
    from basic_pitch import build_icassp_2022_model_path, FilenameSuffix

    model_path = build_icassp_2022_model_path(FilenameSuffix.onnx)
    log.info("Running basic-pitch on %s ...", wav_path)
    _model_output, _midi_data, note_events = predict(
        str(wav_path),
        model_path,
        onset_threshold=onset_threshold,
        frame_threshold=frame_threshold,
        minimum_note_length=minimum_note_length_ms,
        minimum_frequency=minimum_frequency,
        maximum_frequency=maximum_frequency,
        melodia_trick=True,
        multiple_pitch_bends=False,
    )

    # note_events: list of (start_s, end_s, pitch_midi, amplitude, pitch_bends)
    out: List[TimedNote] = []
    for ev in note_events:
        start_s, end_s, pitch, amp = ev[0], ev[1], int(ev[2]), float(ev[3])
        velocity = int(round(max(0.0, min(1.0, amp)) * 127))
        velocity = max(1, velocity)
        out.append(TimedNote(pitch=pitch, start_s=float(start_s),
                             end_s=float(end_s), velocity=velocity))
    out.sort(key=lambda n: n.start_s)
    return out


# ---------------------------------------------------------------------------
# Engine: pyin (existing pipeline)
# ---------------------------------------------------------------------------

def _transcribe_pyin(
    wav_path: Path,
    bpm: float,
    fmin: float,
    fmax: float,
    rms_gate: float,
    min_note_ms: float,
    quantize_grid_beats: float,
    correct_octaves: bool,
) -> List[TimedNote]:
    from .audio_to_midi import SAMPLE_RATE, transcribe

    audio, sr = _read_wav(wav_path)
    if sr != SAMPLE_RATE:
        # pyin pipeline assumes 22050; resample with librosa if needed.
        import librosa
        audio = librosa.resample(audio, orig_sr=sr, target_sr=SAMPLE_RATE)

    notes = transcribe(
        audio,
        bpm=bpm,
        quantize_grid_beats=quantize_grid_beats,
        fmin_hz=fmin,
        fmax_hz=fmax,
        rms_gate=rms_gate,
        min_note_duration_ms=min_note_ms,
        correct_octaves=correct_octaves,
    )

    seconds_per_beat = 60.0 / float(bpm)
    out: List[TimedNote] = []
    for n in notes:
        start_s = n.start_beat * seconds_per_beat
        end_s = (n.start_beat + n.duration_beat) * seconds_per_beat
        velocity = max(1, min(127, int(round(n.velocity))))
        out.append(TimedNote(pitch=n.pitch, start_s=start_s, end_s=end_s,
                             velocity=velocity))
    return out


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _monoify(notes: List[TimedNote], min_remaining_s: float = 0.03) -> List[TimedNote]:
    """Enforce monophony: at any instant only the loudest note survives.

    Walks notes in start order. When a new note begins while the previously
    committed note is still sounding:

    * If the new note is *louder*, the previous note's end is trimmed back
      to the new note's start (and dropped entirely if the trim leaves it
      shorter than ``min_remaining_s``). The new note is kept.
    * If the previous note is louder or equal, the new note is dropped.
      This is the case that kills basic-pitch's ghost harmonics — they
      always overlap a louder, longer fundamental.

    Doesn't try to handle 3-way overlaps; for typical hummed input the
    "previous note" is the only one still sounding at any new onset.
    """
    if not notes:
        return notes

    sorted_notes = sorted(notes, key=lambda n: (n.start_s, -n.velocity))
    out: List[TimedNote] = []
    for n in sorted_notes:
        if out and out[-1].end_s > n.start_s:
            prev = out[-1]
            if n.velocity > prev.velocity:
                trimmed = TimedNote(
                    pitch=prev.pitch,
                    start_s=prev.start_s,
                    end_s=n.start_s,
                    velocity=prev.velocity,
                )
                if trimmed.end_s - trimmed.start_s >= min_remaining_s:
                    out[-1] = trimmed
                else:
                    out.pop()
                out.append(n)
            # else: ghost / softer overlap — drop
            continue
        out.append(n)
    return out


def _read_wav(path: Path) -> Tuple[np.ndarray, int]:
    """Mono float32 read. Stereo is downmixed to mono."""
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        n_ch = wf.getnchannels()
        frames = wf.readframes(wf.getnframes())
    pcm = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    if n_ch > 1:
        pcm = pcm.reshape(-1, n_ch).mean(axis=1)
    return pcm, sr


def _write_wav(audio: np.ndarray, path: Path, sample_rate: int) -> None:
    """Mono float32 -> 16-bit PCM .wav."""
    pcm = np.clip(audio, -1.0, 1.0)
    pcm = (pcm * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())


def _record_to_wav(path: Path, seconds: float, count_in_s: float) -> None:
    """Record `seconds` of mic audio (with a beeped countdown) and save it
    to `path`. Sample rate matches the rest of the pipeline (22.05 kHz).
    """
    import time
    from .audio_to_midi import SAMPLE_RATE, record

    print()
    print("=" * 60)
    print("Re-recording {} ({:.1f}s of audio)".format(path, seconds))
    print("=" * 60)
    try:
        input("Press Enter to start...")
    except EOFError:
        pass

    if count_in_s > 0:
        # Simple terminal count-in. No metronome audio — keep it dependency-free.
        steps = max(1, int(round(count_in_s)))
        for i in range(steps, 0, -1):
            print("  {}...".format(i), flush=True)
            time.sleep(count_in_s / steps)

    print("  GO", flush=True)
    audio = record(seconds, sample_rate=SAMPLE_RATE)
    _write_wav(audio, path, SAMPLE_RATE)
    print("  Saved {} ({:.2f}s)".format(path, len(audio) / SAMPLE_RATE))


def _write_midi(notes: List[TimedNote], out_path: Path, bpm: float) -> None:
    """Write a single-track Type-1 MIDI with the given tempo."""
    import pretty_midi

    pm = pretty_midi.PrettyMIDI(initial_tempo=float(bpm))
    inst = pretty_midi.Instrument(program=0, name="Voyo Transcription")
    for n in notes:
        inst.notes.append(
            pretty_midi.Note(
                velocity=n.velocity,
                pitch=int(n.pitch),
                start=float(n.start_s),
                end=float(max(n.end_s, n.start_s + 0.01)),
            )
        )
    pm.instruments.append(inst)
    pm.write(str(out_path))


def _print_notes(notes: List[TimedNote], bpm: float) -> None:
    print("\nTranscribed {} note(s):".format(len(notes)))
    beats_per_sec = bpm / 60.0
    for n in notes:
        print(
            "  {:>4}  start {:>5.2f}s ({:>5.2f}b)   dur {:>5.2f}s ({:>5.2f}b)   "
            "vel {:>3}  (midi={})".format(
                _midi_to_name(n.pitch),
                n.start_s, n.start_s * beats_per_sec,
                n.end_s - n.start_s, (n.end_s - n.start_s) * beats_per_sec,
                n.velocity, n.pitch,
            )
        )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(
        description="Convert a hummed/sung .wav into a .mid file."
    )
    ap.add_argument("wav", type=Path, help="Input .wav file")
    ap.add_argument(
        "-o", "--output", type=Path, default=None,
        help="Output .mid path (default: same name as input, .mid extension)",
    )
    ap.add_argument(
        "--engine", choices=("basic-pitch", "pyin"), default="basic-pitch",
        help="Transcription engine (default: basic-pitch)",
    )
    ap.add_argument(
        "--bpm", type=float, default=120.0,
        help="Tempo to embed in the MIDI file (default 120). "
             "Affects note timing only for --engine pyin.",
    )

    # basic-pitch tuning
    ap.add_argument("--onset-threshold", type=float, default=0.5)
    ap.add_argument("--frame-threshold", type=float, default=0.3)
    ap.add_argument("--min-note-ms", type=float, default=80.0)
    ap.add_argument("--fmin", type=float, default=110.0)
    ap.add_argument("--fmax", type=float, default=800.0)

    # pyin tuning (mirrors hum.py)
    ap.add_argument("--rms-gate", type=float, default=0.10)
    ap.add_argument(
        "--quantize", choices=("1/4", "1/8", "1/16", "1/32", "off"),
        default="1/16",
    )
    ap.add_argument("--no-octave-correct", action="store_true")

    # Recording (replaces / overwrites the input wav before transcribing)
    ap.add_argument(
        "--record", type=float, default=None, metavar="SECONDS",
        help="Record this many seconds from the default mic and save to "
             "the input wav path before transcribing.",
    )
    ap.add_argument(
        "--count-in", type=float, default=2.0,
        help="Spoken count-in seconds before recording (default 2). "
             "Only relevant with --record.",
    )

    # Post-processing
    ap.add_argument(
        "--no-mono", action="store_true",
        help="Disable the monophony filter that removes ghost notes "
             "(overlapping quieter pitches). Default: filter is on.",
    )

    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    if args.record is not None:
        if args.record <= 0:
            print("ERROR: --record SECONDS must be > 0")
            return 2
        # Make sure the output directory exists; otherwise sounddevice will
        # happily record but we'll fail to write the wav.
        args.wav.parent.mkdir(parents=True, exist_ok=True)
        _record_to_wav(args.wav, seconds=args.record, count_in_s=args.count_in)

    if not args.wav.exists():
        print("ERROR: {} does not exist".format(args.wav))
        return 2

    out_path = args.output or args.wav.with_suffix(".mid")

    if args.engine == "basic-pitch":
        notes = _transcribe_basic_pitch(
            args.wav,
            onset_threshold=args.onset_threshold,
            frame_threshold=args.frame_threshold,
            minimum_note_length_ms=args.min_note_ms,
            minimum_frequency=args.fmin,
            maximum_frequency=args.fmax,
        )
    else:
        grid = {"1/4": 1.0, "1/8": 0.5, "1/16": 0.25,
                "1/32": 0.125, "off": 0.0}[args.quantize]
        notes = _transcribe_pyin(
            args.wav,
            bpm=args.bpm,
            fmin=args.fmin,
            fmax=args.fmax,
            rms_gate=args.rms_gate,
            min_note_ms=args.min_note_ms,
            quantize_grid_beats=grid,
            correct_octaves=not args.no_octave_correct,
        )

    if not notes:
        print("\nNo notes detected.")
        return 1

    raw_count = len(notes)
    if not args.no_mono:
        notes = _monoify(notes)
        dropped = raw_count - len(notes)
        if dropped:
            log.info("Mono filter dropped %d ghost note(s).", dropped)

    _print_notes(notes, args.bpm)
    _write_midi(notes, out_path, bpm=args.bpm)
    print("\nWrote {} ({} notes, {:.1f} BPM, engine={}{}).".format(
        out_path, len(notes), args.bpm, args.engine,
        "" if args.no_mono else ", mono",
    ))
    return 0


if __name__ == "__main__":
    sys.exit(main())
