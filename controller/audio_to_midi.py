"""Audio-to-MIDI transcription for Phase D.

Pipeline
--------
1. :func:`record` captures mono audio from the default input device using
   sounddevice (PortAudio).
2. :func:`transcribe` runs `librosa.pyin` to produce a per-frame F0 estimate
   and a voiced/unvoiced mask, then segments the pitch stream into discrete
   :class:`Note` objects (one per sustained humming pitch).
3. Notes are quantized to a 1/16-note grid by default.

The pipeline is **offline** — we record the whole take first, then transcribe
in one pass. That gives `pYIN` the full context it needs for accurate pitch
tracking and cleaner note boundaries.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import List, Optional

import numpy as np

log = logging.getLogger("voyo.audio")

SAMPLE_RATE = 22050  # 22.05 kHz is plenty for humming (pitch range ~50-800 Hz)
HOP_LENGTH = 256     # ~11.6 ms per frame at 22.05 kHz


@dataclass(frozen=True)
class Note:
    """A single transcribed note, ready to feed to `insert_midi_note`."""

    pitch: int           # MIDI note number (0-127)
    start_beat: float    # position within the clip, in beats
    duration_beat: float # length, in beats
    velocity: float      # 1-127

    def __repr__(self) -> str:  # concise for debug output
        return (
            "Note(pitch={} start={:.3f} dur={:.3f} vel={:.0f})"
        ).format(self.pitch, self.start_beat, self.duration_beat, self.velocity)


# ---------------------------------------------------------------------------
# Recording
# ---------------------------------------------------------------------------

def record(duration_seconds: float, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Block for `duration_seconds`, capturing mono audio from the default input.

    Returns a 1-D float32 numpy array of shape `(duration * sample_rate,)`.
    """
    import sounddevice as sd  # imported lazily so the module loads without audio HW

    log.info(
        "Recording %.2fs of audio at %d Hz...", duration_seconds, sample_rate
    )
    frames = int(round(duration_seconds * sample_rate))
    audio = sd.rec(frames, samplerate=sample_rate, channels=1, dtype="float32")
    sd.wait()
    return audio.reshape(-1)


# ---------------------------------------------------------------------------
# Transcription
# ---------------------------------------------------------------------------

def transcribe(
    audio: np.ndarray,
    bpm: float,
    sample_rate: int = SAMPLE_RATE,
    quantize_grid_beats: float = 0.25,  # 1/16 note
    fmin_hz: float = 130.0,             # ~C3 — most humming sits above here;
                                        # going lower invites subharmonic locks
    fmax_hz: float = 700.0,             # ~F5 — typical humming upper bound
    min_note_duration_ms: float = 100.0,
    stability_frames: int = 4,
    median_window: int = 5,
    rms_gate: float = 0.10,             # drop notes whose mean RMS < 10% of peak
    correct_octaves: bool = True,
) -> List[Note]:
    """Transcribe a mono audio array into quantized MIDI notes.

    Parameters
    ----------
    audio
        1-D float32 array (typically from :func:`record`).
    bpm
        Tempo to use when converting seconds to beats. Should match Live's
        current tempo for notes to land on the grid.
    quantize_grid_beats
        Snap note starts and durations to this beat resolution. 0.25 = 1/16.
        Pass 0 to disable quantization.
    fmin_hz, fmax_hz
        Expected pitch range of the input. Tighter is better — pYIN tends to
        lock onto subharmonics if you give it too much room downward.
    min_note_duration_ms
        Notes shorter than this are dropped as pitch-tracker jitter.
    stability_frames
        A pitch change is only committed after this many consecutive frames
        at the new pitch. Suppresses single-frame blips from vibrato etc.
    median_window
        Width of the median filter applied to the MIDI-integer stream
        before segmentation. Cleans up isolated jitter; 0 disables.
    rms_gate
        Drop notes whose mean RMS is below this fraction of the peak RMS
        of the whole take. Filters breath, mouse clicks, room noise.
    correct_octaves
        Detect and fix octave jumps (a common pYIN failure mode where the
        tracker briefly latches onto the 2nd harmonic).
    """
    import librosa  # lazy import — librosa is heavy to load

    if audio.ndim > 1:
        audio = audio.reshape(-1)
    # pYIN expects roughly normalized input; humming through a laptop mic
    # often clips in at low volume, so pre-normalize gently.
    peak = float(np.max(np.abs(audio))) or 1.0
    audio = audio / peak * 0.9

    log.info("Running librosa.pyin on %.2fs of audio...", len(audio) / sample_rate)
    f0, voiced_flag, voiced_prob = librosa.pyin(
        audio,
        fmin=fmin_hz,
        fmax=fmax_hz,
        sr=sample_rate,
        frame_length=2048,
        hop_length=HOP_LENGTH,
    )

    rms = librosa.feature.rms(
        y=audio, frame_length=2048, hop_length=HOP_LENGTH
    ).reshape(-1)

    # Align lengths (pyin and rms sometimes differ by one frame).
    n_frames = min(len(f0), len(rms))
    f0 = f0[:n_frames]
    voiced_flag = voiced_flag[:n_frames]
    voiced_prob = voiced_prob[:n_frames]
    rms = rms[:n_frames]

    # Convert Hz -> MIDI (int), -1 where unvoiced or invalid.
    # Also require voiced_prob >= 0.5 to be conservative.
    with np.errstate(divide="ignore", invalid="ignore"):
        midi_float = 69.0 + 12.0 * np.log2(f0 / 440.0)
    valid = voiced_flag & (voiced_prob >= 0.5) & np.isfinite(midi_float)
    midi_int = np.where(valid, np.rint(midi_float), -1).astype(int)

    # Median-filter the MIDI stream to flatten 1-3 frame jitter (vibrato,
    # transient pitch wobble between notes). Unvoiced (-1) frames stay -1.
    if median_window and median_window >= 3:
        midi_int = _median_filter_with_mask(midi_int, median_window)

    # Segment into notes using a stability-based state machine (see docstring).
    beats_per_second = float(bpm) / 60.0
    seconds_per_frame = HOP_LENGTH / float(sample_rate)
    beats_per_frame = seconds_per_frame * beats_per_second

    raw_segments = _segment(midi_int, rms, stability_frames=stability_frames)

    out: List[Note] = []
    max_rms = float(rms.max()) or 1.0
    min_duration_frames = max(
        1, int(round(min_note_duration_ms / 1000.0 / seconds_per_frame))
    )

    for pitch, start_frame, end_frame in raw_segments:
        if (end_frame - start_frame) < min_duration_frames:
            continue

        seg_rms = float(rms[start_frame:end_frame].mean())
        if seg_rms < rms_gate * max_rms:
            continue  # too quiet — likely breath / room noise

        start_beat = start_frame * beats_per_frame
        dur_beat = (end_frame - start_frame) * beats_per_frame

        if quantize_grid_beats > 0:
            start_q = round(start_beat / quantize_grid_beats) * quantize_grid_beats
            end_beat = start_beat + dur_beat
            end_q = round(end_beat / quantize_grid_beats) * quantize_grid_beats
            dur_q = max(quantize_grid_beats, end_q - start_q)
            start_beat, dur_beat = start_q, dur_q

        velocity = _rms_to_velocity(seg_rms, max_rms)
        out.append(
            Note(
                pitch=int(pitch),
                start_beat=float(start_beat),
                duration_beat=float(dur_beat),
                velocity=float(velocity),
            )
        )

    if correct_octaves:
        out = _correct_octaves(out)

    log.info("Transcribed %d notes.", len(out))
    return out


# ---------------------------------------------------------------------------
# Internals
# ---------------------------------------------------------------------------

def _segment(midi_int: np.ndarray, rms: np.ndarray, stability_frames: int):
    """Yield `(pitch, start_frame, end_frame)` tuples for stable pitch runs.

    Uses a simple state machine:
      - Track the currently "committed" pitch.
      - When frames report a different pitch, buffer them until the new pitch
        has been seen for `stability_frames` consecutive frames, then commit
        the pitch change. This filters single-frame jitter without needing
        scipy.
    """
    committed_pitch = -1
    committed_start = 0
    candidate_pitch = -1
    candidate_count = 0

    out = []

    def close(end_frame: int) -> None:
        if committed_pitch >= 0:
            out.append((committed_pitch, committed_start, end_frame))

    for i, p in enumerate(midi_int):
        if p == committed_pitch:
            candidate_pitch = -1
            candidate_count = 0
            continue
        if p == candidate_pitch:
            candidate_count += 1
        else:
            candidate_pitch = int(p)
            candidate_count = 1
        if candidate_count >= stability_frames:
            # Commit the change.
            change_frame = i - candidate_count + 1
            close(change_frame)
            committed_pitch = candidate_pitch
            committed_start = change_frame
            candidate_pitch = -1
            candidate_count = 0

    close(len(midi_int))
    # Drop silence runs (committed_pitch == -1 entries are filtered here).
    return [(p, s, e) for (p, s, e) in out if p >= 0]


def _rms_to_velocity(seg_rms: float, max_rms: float, floor: int = 40, ceil: int = 120) -> float:
    """Map linear RMS energy onto a MIDI velocity, never below `floor`."""
    if max_rms <= 0:
        return float(floor)
    ratio = max(0.0, min(1.0, seg_rms / max_rms))
    return float(floor + (ceil - floor) * ratio)


def _median_filter_with_mask(arr: np.ndarray, window: int) -> np.ndarray:
    """Median-filter the integer pitch stream while treating -1 (unvoiced)
    as missing data. Without this guard, a single voiced frame surrounded
    by silence would get flipped to -1 by the median.
    """
    if window < 3:
        return arr
    half = window // 2
    out = arr.copy()
    n = len(arr)
    for i in range(n):
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        window_vals = arr[lo:hi]
        voiced = window_vals[window_vals >= 0]
        if voiced.size == 0:
            out[i] = -1
        else:
            out[i] = int(np.median(voiced))
    return out


def _correct_octaves(notes: List[Note], jump_threshold: int = 7) -> List[Note]:
    """Pull octave-jumped notes back toward the running median pitch.

    pYIN's most common failure on hummed input is a momentary lock on the
    2nd harmonic — the result is one note that's exactly +12 (or +24)
    semitones above its neighbors. We detect this by looking at the median
    of the last few committed pitches: if the new note is at least
    `jump_threshold` semitones above (or below) that median *and* an
    octave shift would put it within `jump_threshold` of the median,
    rewrite the note's pitch.
    """
    if len(notes) < 3:
        return notes

    corrected: List[Note] = []
    recent_pitches: List[int] = []
    window = 3

    for n in notes:
        if not recent_pitches:
            corrected.append(n)
            recent_pitches.append(n.pitch)
            continue

        median_pitch = int(np.median(recent_pitches[-window:]))
        diff = n.pitch - median_pitch
        new_pitch = n.pitch
        if abs(diff) >= jump_threshold:
            # Try shifts of -24, -12, +12, +24 and pick whichever lands
            # closest to the running median (tie-breaks to smaller shift).
            best = (abs(diff), 0)
            for shift in (-24, -12, 12, 24):
                cand = n.pitch + shift
                if 0 <= cand <= 127:
                    cand_diff = abs(cand - median_pitch)
                    if cand_diff < best[0]:
                        best = (cand_diff, shift)
            if best[1] != 0:
                new_pitch = n.pitch + best[1]

        if new_pitch != n.pitch:
            log.debug(
                "octave-corrected pitch %d -> %d (median=%d)",
                n.pitch, new_pitch, median_pitch,
            )
            corrected.append(
                Note(
                    pitch=int(new_pitch),
                    start_beat=n.start_beat,
                    duration_beat=n.duration_beat,
                    velocity=n.velocity,
                )
            )
        else:
            corrected.append(n)
        recent_pitches.append(corrected[-1].pitch)

    return corrected
