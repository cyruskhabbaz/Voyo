"""Parameter sweep — A/B different transcription configs side-by-side.

Records (or loads) one take, transcribes it under N different preset
configurations, then writes each result to its own freshly-created MIDI
track in Live's Arrangement View. Each track is named with the preset
label so you can listen to them one at a time and pick the winner.

Examples
--------
    # Record fresh, sweep, send to Live:
    python -m controller.sweep --bars 4

    # Re-sweep an existing recording without re-humming:
    python -m controller.sweep --load-wav last_take.wav --bpm 120

    # Sweep only specific presets:
    python -m controller.sweep --load-wav last_take.wav --bpm 120 \\
        --only default no_octave snappy

You'll need to **restart Live once** after the bridge update so the new
``/live/create_midi_track`` and ``/live/rename_track`` handlers load.

Tuning the presets
------------------
Edit ``PRESETS`` in this file to add or remove sweep configs. Each
``Preset`` is a label + a dict of keyword args that get passed straight
through to :func:`audio_to_midi.transcribe`.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from .audio_to_midi import Note, record, transcribe
from .hum import (
    BEATS_PER_BAR,
    LAST_TAKE_PATH,
    _bars_to_seconds,
    _load_wav,
    _print_notes,
    _save_wav,
)
from .osc_client import AbletonClient
from .speaker import Speaker


log = logging.getLogger("voyo.sweep")


@dataclass
class Preset:
    """One row in the sweep matrix.

    `label` becomes part of the Live track name. `kwargs` are passed to
    :func:`audio_to_midi.transcribe`; anything not specified falls back
    to that function's defaults.
    """

    label: str
    kwargs: Dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Default sweep matrix
# ---------------------------------------------------------------------------
# Edit freely. The default set below tries to span the most common failure
# axes for hummed audio: pitch range, smoothing aggressiveness, octave
# correction, RMS gating, and minimum-duration filtering. If a preset
# produces zero notes or you don't care about it, drop it.
PRESETS: List[Preset] = [
    Preset(
        "default",
        # Whatever transcribe()'s current defaults are — your baseline.
        {},
    ),
    Preset(
        "raw",
        # Almost no post-processing — see what pYIN actually heard.
        dict(
            median_window=0,
            stability_frames=2,
            correct_octaves=False,
            rms_gate=0.0,
            min_note_duration_ms=50.0,
            fmin_hz=80.0,
            quantize_grid_beats=0.0,
        ),
    ),
    Preset(
        "low_fmin",
        # If you hummed in a low/chest register (below ~C3).
        dict(fmin_hz=80.0),
    ),
    Preset(
        "high_fmin",
        # If you hummed high/falsetto and pYIN keeps grabbing octaves below.
        dict(fmin_hz=200.0),
    ),
    Preset(
        "no_octave",
        # See if octave correction is helping or hurting on your take.
        dict(correct_octaves=False),
    ),
    Preset(
        "snappy",
        # Preserves fast runs; risk: more jitter / spurious short notes.
        dict(median_window=3, stability_frames=2, min_note_duration_ms=60.0),
    ),
    Preset(
        "smoothed",
        # Heavy smoothing; risk: slurs/melismas turn into one held note.
        dict(median_window=9, stability_frames=6, min_note_duration_ms=180.0),
    ),
    Preset(
        "strict_rms",
        # Drops more "soft" notes — useful if you're getting phantom notes
        # in the silence between phrases.
        dict(rms_gate=0.20),
    ),
]


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(
        description="Sweep transcription presets across the same take.",
    )
    # Recording / placement
    ap.add_argument("--bars", type=int, default=4, help="Recording length in bars")
    ap.add_argument("--count-in", type=int, default=1, help="Count-in bars (default 1)")
    ap.add_argument(
        "--start-bar", type=int, default=0,
        help="Arrangement bar where each preset's clip starts (default 0)",
    )
    ap.add_argument(
        "--bpm", type=float, default=None,
        help="Override BPM (required with --load-wav).",
    )
    ap.add_argument(
        "--quantize", type=str, default="1/16",
        choices=("1/4", "1/8", "1/16", "1/32", "off"),
        help="Default quantize grid for presets that don't override it",
    )

    # Iteration
    ap.add_argument(
        "--load-wav", type=Path, default=None,
        help="Skip recording; sweep this .wav file instead.",
    )
    ap.add_argument(
        "--save-wav", type=Path, default=LAST_TAKE_PATH,
        help="Where to save freshly-recorded audio (default last_take.wav).",
    )
    ap.add_argument(
        "--only", nargs="+", default=None, metavar="LABEL",
        help="Run only the named preset(s). Default: run them all.",
    )
    ap.add_argument(
        "--print-notes", action="store_true",
        help="Print the note list for each preset (verbose).",
    )
    ap.add_argument("-v", "--verbose", action="store_true", help="Debug logging")
    args = ap.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    grid_beats = {"1/4": 1.0, "1/8": 0.5, "1/16": 0.25,
                  "1/32": 0.125, "off": 0.0}[args.quantize]

    presets = PRESETS
    if args.only:
        wanted = set(args.only)
        presets = [p for p in PRESETS if p.label in wanted]
        missing = wanted - {p.label for p in PRESETS}
        if missing:
            print("ERROR: unknown preset(s): {}".format(", ".join(sorted(missing))))
            print("Available: {}".format(", ".join(p.label for p in PRESETS)))
            return 2
        if not presets:
            print("ERROR: --only filtered out every preset.")
            return 2

    speaker = Speaker()
    with AbletonClient(speaker=speaker) as ableton:
        # ---- 1. Tempo + audio ----
        bpm: Optional[float] = args.bpm
        if args.load_wav:
            if bpm is None:
                print("ERROR: --load-wav requires --bpm.")
                return 2
            audio = _load_wav(args.load_wav)
            log.info("Loaded %s, BPM=%.2f", args.load_wav, bpm)
        else:
            if bpm is None:
                try:
                    bpm = ableton.get_tempo(timeout=1.5)
                except TimeoutError as e:
                    print("ERROR: {} (is Voyo enabled in Live?)".format(e))
                    return 2
            print()
            print("=" * 60)
            print("Sweep mode — will create {} fresh MIDI track(s) in Live."
                  .format(len(presets)))
            print("Recording {} bar(s) at {:.1f} BPM after {}-bar count-in"
                  .format(args.bars, bpm, args.count_in))
            print("Presets: {}".format(", ".join(p.label for p in presets)))
            print("=" * 60)
            try:
                input("Press Enter to start...")
            except EOFError:
                pass
            speaker.speak("Recording in {} bars".format(args.count_in))

            ableton.set_metronome(True)
            time.sleep(_bars_to_seconds(args.count_in, bpm))
            speaker.speak("Go")
            time.sleep(0.15)
            audio = record(_bars_to_seconds(args.bars, bpm))
            ableton.set_metronome(False)

            if args.save_wav is not None:
                _save_wav(audio, args.save_wav)

        # ---- 2. Run each preset ----
        clip_start_beat = float(args.start_bar * BEATS_PER_BAR)
        clip_length_beats = float(args.bars * BEATS_PER_BAR)

        results: List[Dict[str, Any]] = []
        for preset in presets:
            kwargs = dict(preset.kwargs)
            kwargs.setdefault("quantize_grid_beats", grid_beats)
            log.info("--- preset: %s | %s ---", preset.label, kwargs)

            try:
                notes = transcribe(audio, bpm=float(bpm), **kwargs)
            except Exception as e:
                log.error("preset %s failed during transcribe: %s", preset.label, e)
                results.append(
                    {"preset": preset, "track_index": None,
                     "notes": 0, "error": str(e)}
                )
                continue

            if not notes:
                log.warning("preset %s produced 0 notes", preset.label)
                results.append(
                    {"preset": preset, "track_index": None,
                     "notes": 0, "error": "no notes"}
                )
                continue

            if args.print_notes:
                print("\n[{}]".format(preset.label))
                _print_notes(notes)

            # Create + name a track for this preset
            try:
                new_idx = ableton.create_midi_track(timeout=3.0)
            except TimeoutError as e:
                log.error("create_midi_track timed out for preset %s: %s",
                          preset.label, e)
                results.append({"preset": preset, "track_index": None,
                                "notes": len(notes), "error": "create_track timeout"})
                continue
            time.sleep(0.10)

            label = "Voyo: {} ({}n)".format(preset.label, len(notes))
            ableton.rename_track(new_idx, label)
            time.sleep(0.05)

            ableton.create_arrangement_clip(
                track_index=new_idx,
                clip_start_beat=clip_start_beat,
                clip_length_beats=clip_length_beats,
                notes=notes,
            )
            time.sleep(0.20)

            results.append({"preset": preset, "track_index": new_idx,
                            "notes": len(notes), "error": None})
            print("  -> track {} '{}': {} notes".format(new_idx + 1, label, len(notes)))

        # ---- 3. Summary ----
        print()
        print("=" * 60)
        print("Sweep complete — {} preset(s) sent to Live"
              .format(sum(1 for r in results if r["track_index"] is not None)))
        print("=" * 60)
        for r in results:
            preset = r["preset"]
            if r["track_index"] is None:
                print("  [skip]  {:<12} ({})".format(preset.label, r["error"]))
            else:
                print("  Track {:>2}  {:<12} ({} notes)".format(
                    r["track_index"] + 1, preset.label, r["notes"]))
        print()
        print("Tip: solo each track in Live to compare them.")
        print("     Once you pick a winner, re-run hum.py with those flags:")
        for r in results:
            if r["track_index"] is not None:
                preset = r["preset"]
                if preset.kwargs:
                    cli = _kwargs_to_cli(preset.kwargs)
                    print("       {:<12}  python -m controller.hum --load-wav {} --bpm {:.1f} {}"
                          .format(preset.label, args.save_wav or args.load_wav,
                                  bpm, cli))

        speaker.speak("Sweep done")
        time.sleep(2.0)
    return 0


def _kwargs_to_cli(kwargs: Dict[str, Any]) -> str:
    """Best-effort: turn a transcribe() kwargs dict into hum.py CLI flags."""
    flag_map = {
        "fmin_hz": "--fmin",
        "fmax_hz": "--fmax",
        "rms_gate": "--rms-gate",
        "min_note_duration_ms": "--min-note-ms",
    }
    parts: List[str] = []
    for k, v in kwargs.items():
        if k in flag_map:
            parts.append("{} {}".format(flag_map[k], v))
        elif k == "correct_octaves" and not v:
            parts.append("--no-octave-correct")
        elif k == "quantize_grid_beats":
            grid_to_label = {1.0: "1/4", 0.5: "1/8", 0.25: "1/16",
                             0.125: "1/32", 0.0: "off"}
            label = grid_to_label.get(v)
            if label:
                parts.append("--quantize {}".format(label))
        # Other kwargs (median_window, stability_frames) aren't on hum.py's
        # CLI yet; left out here. Edit them in audio_to_midi.py if needed.
    return " ".join(parts)


if __name__ == "__main__":
    sys.exit(main())
