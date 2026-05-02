# Voyo — Ableton Vision-Voice Bridge

A Python bridge that lets you drive Ableton Live 12 hands-free via computer
vision (gestures), voice commands, and humming-to-MIDI. Designed with
accessibility in mind — every action produces immediate spoken feedback.

## Architecture

Two Remote Scripts run side-by-side in Live, on different OSC ports:

```
┌─────────────────────┐   :11010 / :11011   ┌─────────────────────────┐
│  controller/        │  ◀────────────────▶ │  remote_script/Voyo/    │  ← bespoke composites
│  (your venv)        │                     │  (Live's Python 3.11)   │    (humming → arrangement
│  python-osc + ...   │                     │  stdlib-only OSC        │     clip, TTS feedback)
│                     │   :11000 / :11001   ┌─────────────────────────┐
│                     │  ◀────────────────▶ │  vendor/AbletonOSC/     │  ← full Live API surface
└─────────────────────┘                     │  (Live's Python 3.11)   │    (~250 OSC paths)
      │                                     └─────────────────────────┘
      ▼
   webcam, mic,
   macOS `say` (TTS)
```

- **`controller/`** — runs in your own Python venv.
  - `osc_client.AbletonClient` talks to **Voyo** (custom composites) on 11010/11011.
  - `ableton_osc.AbletonOSC` talks to **AbletonOSC** (everything else) on 11000/11001.
- **`remote_script/Voyo/`** — Voyo's Python 3.11 script. Stdlib-only OSC codec,
  hand-rolled because Live's bundled Python has no pip.
- **`vendor/AbletonOSC/`** — Vendored copy of [AbletonOSC](https://github.com/ideoforms/AbletonOSC).
  Exposes all of Live's API as OSC paths.

## Setup (one-time)

```bash
cd /Users/cyruskhabbaz/Desktop/coding/voyo

# 1. Python venv for the controller side
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# 2. Symlink BOTH remote scripts into Ableton's User Library
ABLETON_REMOTE="$HOME/Music/Ableton/User Library/Remote Scripts"
ln -sf "$(pwd)/remote_script/Voyo" "$ABLETON_REMOTE/Voyo"
ln -sf "$(pwd)/vendor/AbletonOSC"   "$ABLETON_REMOTE/AbletonOSC"

# 3. In Ableton Live 12:
#    Settings → Link, Tempo & MIDI → Control Surface
#    - Slot 1: choose "Voyo"        (status bar: "Voyo: OSC bridge ready on 11010")
#    - Slot 2: choose "AbletonOSC"  (status bar: "AbletonOSC: Listening for OSC on port 11000")
```

Live supports up to six Control Surface slots, so loading both at the same
time is fully supported.

## Running the Phase A smoke test

With Ableton open and Voyo selected as a Control Surface:

```bash
source venv/bin/activate
python -m controller.main
```

This will exercise all four OSC commands (`select_track`, `load_plugin`,
`set_parameter`, `insert_midi_note`) and speak the track-name feedback it
receives back from Ableton.

## Natural-language agent

`python -m controller.agent` opens a REPL that drives Live with an LLM.
Every public method on `controller.ableton_osc.AbletonOSC` (~66 ops:
transport, track state, clips, view, devices, scenes…) is auto-registered
as a tool, plus `hum_into_arrangement` which composes the full hum → record
→ transcribe → place-on-timeline pipeline behind one verb.

Two LLM providers are supported. Default is Gemini.

```bash
# Gemini — Developer API (API key)
export GEMINI_API_KEY=...
python -m controller.agent

# Gemini — Vertex AI (GCP billing + Application Default Credentials)
export GEMINI_BACKEND=vertex
export GOOGLE_CLOUD_PROJECT=your-project-id
export GOOGLE_CLOUD_LOCATION=us-central1   # optional; defaults to us-central1
gcloud auth application-default login      # or set GOOGLE_APPLICATION_CREDENTIALS
python -m controller.agent --gemini-backend vertex

# Anthropic
export ANTHROPIC_API_KEY=...
python -m controller.agent --provider anthropic

# Examples once the REPL is open:
# you> what's the tempo?
# you> set it to 124
# you> arm track 3 and hum me a 4-bar bassline at bar 1
# you> mute the drums and play
```

Useful flags:
- `--provider gemini|anthropic` — pick the LLM backend (default: gemini).
- `--gemini-backend developer|vertex` — Gemini Developer API vs Vertex AI (`$GEMINI_BACKEND`).
- `--model ...` or `$GEMINI_MODEL` / `$ANTHROPIC_MODEL` — override the model.
- `--mock` — skip the LLM; route a few keywords directly through tool dispatch (no API key needed; useful for plumbing checks).
- `--prompt "..."` — single-shot, non-interactive.

## Audio → MIDI file conversion

Standalone tool, no Live required. Drag the resulting `.mid` into any DAW.

```bash
python -m controller.wav_to_midi last_take.wav            # transcribe
python -m controller.wav_to_midi last_take.wav --record 8 # re-record + transcribe
python -m controller.wav_to_midi last_take.wav --engine pyin --bpm 120
```

Defaults to Spotify's `basic-pitch` (neural) with a monophony post-filter
that drops ghost harmonics.

## Phases

- **Phase A — OSC Bridge** — done (custom Voyo bridge + AbletonOSC).
- **Phase D — Humming-to-MIDI** — done (record → pYIN/basic-pitch → arrangement clip).
- **Phase E — Natural-language agent** — done (Anthropic tool use over the full Live API).
- Phase B — CV Hand-Tracking (MediaPipe)
- Phase C — Voice Input (faster-whisper feeding the agent)
