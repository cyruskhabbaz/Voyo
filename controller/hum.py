"""Phase D entry point — hum a melody, get a MIDI clip on Ableton's
Arrangement View timeline.

Workflow
--------
1. Ask Live for its current tempo (or use ``--bpm``).
2. Print a "Press Enter to start" prompt.
3. Turn on Live's metronome.
4. Silent count-in (1 bar at Live's BPM by default).
5. Record mic audio for ``--bars`` bars.
6. Turn off metronome, save the take to ``last_take.wav``.
7. Transcribe the audio to quantized MIDI notes.
8. Send the notes to Live as an Arrangement-View clip at ``--start-bar``.

Iteration helpers
-----------------
* ``--dry-run`` runs everything except step 8 — useful for tuning
  transcription parameters without rewriting the clip in Live.
* ``--load-wav PATH`` skips recording and re-transcribes a saved take.
  Combined with ``--bpm`` this requires no Live connection at all.
* The recorded audio is always written to ``last_take.wav`` so you can
  iterate without re-humming.

Examples
--------
    python -m controller.hum --bars 4 --track 1 --start-bar 0
    python -m controller.hum --dry-run --bars 2
    python -m controller.hum --load-wav last_take.wav --bpm 120 --dry-run
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
import wave
from pathlib import Path
from typing import List

import numpy as np

from .audio_to_midi import Note, SAMPLE_RATE, record, transcribe
from .osc_client import AbletonClient
from .speaker import Speaker


log = logging.getLogger("voyo.hum")

BEATS_PER_BAR = 4  # 4/4 only for now
LAST_TAKE_PATH = Path("last_take.wav")


def _bars_to_seconds(bars: float, bpm: float) -> float:
    return bars * BEATS_PER_BAR * 60.0 / bpm


def _save_wav(audio: np.ndarray, path: Path, sample_rate: int = SAMPLE_RATE) -> None:
    """Write a mono float32 array to a 16-bit PCM .wav."""
    pcm = np.clip(audio, -1.0, 1.0)
    pcm = (pcm * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    log.info("Saved take to %s (%.2fs)", path, len(audio) / sample_rate)


def _load_wav(path: Path) -> np.ndarray:
    """Read a mono .wav into a float32 array. Resamples nothing — caller
    must ensure SAMPLE_RATE matches."""
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        if sr != SAMPLE_RATE:
            raise ValueError(
                "{} has sample rate {} but transcriber expects {}".format(
                    path, sr, SAMPLE_RATE
                )
            )
        if wf.getnchannels() != 1:
            raise ValueError("{} is not mono".format(path))
        frames = wf.readframes(wf.getnframes())
    pcm = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    return pcm


_NOTE_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")


def _midi_to_name(pitch: int) -> str:
    return "{}{}".format(_NOTE_NAMES[pitch % 12], (pitch // 12) - 1)


def _print_notes(notes: List[Note]) -> None:
    print("\nTranscribed {} note(s):".format(len(notes)))
    for n in notes:
        print(
            "  {:>4}  bar {:>4.1f}  dur {:.2f}b  vel {:>3}  ({})".format(
                _midi_to_name(n.pitch),
                n.start_beat / BEATS_PER_BAR + 1,
                n.duration_beat,
                int(round(n.velocity)),
                n.pitch,
            )
        )


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Hum a melody into Ableton's Arrangement View."
    )

    # --- Recording / clip placement ---
    ap.add_argument("--bars", type=int, default=4, help="Recording length in bars")
    ap.add_argument(
        "--count-in", type=int, default=1, help="Count-in length in bars (default 1)"
    )
    ap.add_argument(
        "--track", type=int, default=1,
        help="Destination MIDI track index, 0-based (default 1)",
    )
    ap.add_argument(
        "--start-bar", type=int, default=0,
        help="Arrangement bar where the new clip starts (default 0)",
    )
    ap.add_argument(
        "--bpm", type=float, default=None,
        help="Override BPM. With --load-wav this skips Live entirely.",
    )

    # --- Transcription tuning ---
    ap.add_argument(
        "--quantize", type=str, default="1/16",
        choices=("1/4", "1/8", "1/16", "1/32", "off"),
        help="Note-timing quantization grid",
    )
    ap.add_argument(
        "--fmin", type=float, default=130.0,
        help="Lower pitch bound in Hz for pYIN (default 130 ≈ C3). "
             "Lower this only if you hum below middle C.",
    )
    ap.add_argument(
        "--fmax", type=float, default=700.0,
        help="Upper pitch bound in Hz for pYIN (default 700 ≈ F5).",
    )
    ap.add_argument(
        "--rms-gate", type=float, default=0.10,
        help="Drop notes whose mean RMS is below this fraction of peak (default 0.10).",
    )
    ap.add_argument(
        "--min-note-ms", type=float, default=100.0,
        help="Drop notes shorter than this many milliseconds (default 100).",
    )
    ap.add_argument(
        "--no-octave-correct", action="store_true",
        help="Disable the octave-jump correction post-pass.",
    )

    # --- Iteration / debugging ---
    ap.add_argument(
        "--dry-run", action="store_true",
        help="Record + transcribe + print, but do NOT send the clip to Live.",
    )
    ap.add_argument(
        "--load-wav", type=Path, default=None,
        help="Skip recording; transcribe this .wav file instead. "
             "Implies --dry-run unless --send-anyway is also set.",
    )
    ap.add_argument(
        "--send-anyway", action="store_true",
        help="With --load-wav, also send the resulting clip to Live.",
    )
    ap.add_argument(
        "--save-wav", type=Path, default=LAST_TAKE_PATH,
        help="Write the recorded audio to this path (default last_take.wav).",
    )

    ap.add_argument("--clear", action="store_true",
                    help="Delete the existing arrangement clip at --start-bar first.")
    ap.add_argument("-v", "--verbose", action="store_true", help="Debug logging")
    args = ap.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    grid_beats = {"1/4": 1.0, "1/8": 0.5, "1/16": 0.25,
                  "1/32": 0.125, "off": 0.0}[args.quantize]

    # --load-wav defaults to dry-run unless explicitly overridden.
    sending = not (args.dry_run or (args.load_wav and not args.send_anyway))

    transcribe_kwargs = dict(
        quantize_grid_beats=grid_beats,
        fmin_hz=args.fmin,
        fmax_hz=args.fmax,
        rms_gate=args.rms_gate,
        min_note_duration_ms=args.min_note_ms,
        correct_octaves=not args.no_octave_correct,
    )

    # ---- Branch A: re-transcribe a saved take. No Live involvement. ----
    if args.load_wav:
        if args.bpm is None:
            print("ERROR: --load-wav requires --bpm (we won't connect to Live).")
            return 2
        audio = _load_wav(args.load_wav)
        notes = transcribe(audio, bpm=args.bpm, **transcribe_kwargs)
        if not notes:
            print("\nNo notes detected.")
            return 1
        _print_notes(notes)
        if not sending:
            return 0
        # send-anyway path falls through into the OSC client below
        return _send_notes_to_live(args, notes)

    # ---- Branch B: record fresh audio. Needs Live (for tempo, metronome, send). ----
    speaker = Speaker()
    with AbletonClient(speaker=speaker) as ableton:
        if args.bpm is None:
            try:
                bpm = ableton.get_tempo(timeout=1.5)
            except TimeoutError as e:
                print("ERROR: {}".format(e))
                print("  Is the Voyo Control Surface enabled in Live?")
                return 2
            log.info("Live reports tempo = %.2f BPM", bpm)
        else:
            bpm = float(args.bpm)
            log.info("Using overridden BPM = %.2f", bpm)

        clip_start_beat = float(args.start_bar * BEATS_PER_BAR)
        clip_length_beats = float(args.bars * BEATS_PER_BAR)

        if sending and args.clear:
            ableton.clear_arrangement_clip(args.track, clip_start_beat)
            time.sleep(0.15)

        print()
        print("=" * 60)
        print(
            "Ready to record {} bar(s) at {:.1f} BPM{}".format(
                args.bars, bpm,
                "" if sending else "  [DRY RUN — clip will NOT be sent to Live]",
            )
        )
        print("  Track:    {}{}".format(
            args.track, "" if sending else "  (ignored in dry run)"
        ))
        print("  Start:    bar {}".format(args.start_bar + 1))
        print("  Count-in: {} bar(s) of click".format(args.count_in))
        print("  Quantize: {}".format(args.quantize))
        print("  Pitch:    {:.0f}-{:.0f} Hz, RMS gate {:.0%}".format(
            args.fmin, args.fmax, args.rms_gate))
        print("=" * 60)
        try:
            input("Press Enter to start...")
        except EOFError:
            pass
        speaker.speak("Recording in {} bars".format(args.count_in))

        ableton.set_metronome(True)
        count_in_seconds = _bars_to_seconds(args.count_in, bpm)
        record_seconds = _bars_to_seconds(args.bars, bpm)
        log.info("Count-in %.2fs, then recording %.2fs",
                 count_in_seconds, record_seconds)
        time.sleep(count_in_seconds)
        speaker.speak("Go")
        time.sleep(0.15)

        audio = record(record_seconds)
        ableton.set_metronome(False)

        if args.save_wav is not None:
            _save_wav(audio, args.save_wav)

        notes = transcribe(audio, bpm=bpm, **transcribe_kwargs)
        if not notes:
            speaker.speak("Didn't hear any notes")
            print("\nNo notes detected. Try humming louder, closer to the mic, "
                  "or lower --rms-gate.")
            return 1

        _print_notes(notes)

        if not sending:
            speaker.speak("Dry run done")
            print("\nDry run — clip not sent. Re-run with the same WAV using:")
            print("  python -m controller.hum --load-wav {} --bpm {:.1f} ...".format(
                args.save_wav, bpm))
            time.sleep(2.0)
            return 0

        ableton.create_arrangement_clip(
            track_index=args.track,
            clip_start_beat=clip_start_beat,
            clip_length_beats=clip_length_beats,
            notes=notes,
        )
        time.sleep(0.4)
        speaker.speak(
            "Recorded {} note{} at bar {}".format(
                len(notes),
                "" if len(notes) == 1 else "s",
                args.start_bar + 1,
            )
        )
        time.sleep(3.0)
        return 0


def _send_notes_to_live(args: argparse.Namespace, notes: List[Note]) -> int:
    """Helper for the --load-wav --send-anyway path: open OSC, push, exit."""
    speaker = Speaker()
    with AbletonClient(speaker=speaker) as ableton:
        clip_start_beat = float(args.start_bar * BEATS_PER_BAR)
        clip_length_beats = float(args.bars * BEATS_PER_BAR)
        if args.clear:
            ableton.clear_arrangement_clip(args.track, clip_start_beat)
            time.sleep(0.15)
        ableton.create_arrangement_clip(
            track_index=args.track,
            clip_start_beat=clip_start_beat,
            clip_length_beats=clip_length_beats,
            notes=notes,
        )
        time.sleep(0.4)
        speaker.speak("Sent {} notes to Live".format(len(notes)))
        time.sleep(2.0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
