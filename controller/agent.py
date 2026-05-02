"""Natural-language agent for Ableton Live.

Wires together:

* :class:`controller.ableton_osc.AbletonOSC` — full Live API surface.
* :class:`controller.osc_client.AbletonClient` — Voyo-specific composites
  (humming → arrangement clip, etc.).
* :class:`controller.tools.ToolRegistry` — auto-generated tool schemas.
* An LLM with tool calling — Gemini (default) or Anthropic.
* :class:`controller.speaker.Speaker` — spoken confirmation for blind users.

Usage
-----
1. **Gemini** — pick one transport:
     - **Developer API** (API key): ``export GEMINI_API_KEY=...``
     - **Vertex AI** (GCP billing / ADC): ``export GOOGLE_CLOUD_PROJECT=...``,
       ``export GOOGLE_CLOUD_LOCATION=us-central1``, run
       ``gcloud auth application-default login`` *or* set
       ``GOOGLE_APPLICATION_CREDENTIALS`` to a service-account JSON.
       Then: ``python -m controller.agent --gemini-backend vertex``
2. **Anthropic**: ``export ANTHROPIC_API_KEY=...`` →
   ``python -m controller.agent --provider anthropic``
3. Live must have both *Voyo* and *AbletonOSC* loaded as Control Surfaces.

Type any natural-language command at the prompt. ``exit`` / ``quit`` / Ctrl-D
to leave. Use ``--mock`` to run without any API key (tiny keyword router;
useful for offline tool-dispatch testing).
"""

from __future__ import annotations

import argparse
import logging
import os
import random
import re
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional

import google.auth.exceptions

# Load .env from CWD or repo root if present. Optional — not a hard dep.
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from .ableton_osc import AbletonOSC
from .osc_client import AbletonClient
from .speaker import Speaker
from .tools import Tool, ToolRegistry, tools_from_object


log = logging.getLogger("voyo.agent")

_DEFAULT_VERTEX_LOCATION = "us-central1"

# One Client per backend fingerprint — ``run_gemini_loop`` runs every REPL line;
# rebuilding logs SDK/auth noise every message otherwise.
_gemini_client_cache: Dict[str, Any] = {}
_warned_vertex_extra_api_keys = False


def _gemini_client_cache_key(backend: str) -> str:
    b = backend.strip().lower()
    if b == "developer":
        key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or ""
        return "developer|{}".format(hash(key))
    if b == "vertex":
        project = (
            os.environ.get("GOOGLE_CLOUD_PROJECT")
            or os.environ.get("GCP_PROJECT")
            or os.environ.get("VERTEX_PROJECT_ID")
            or ""
        )
        location = (
            os.environ.get("GOOGLE_CLOUD_LOCATION")
            or os.environ.get("GCP_LOCATION")
            or os.environ.get("VERTEX_LOCATION")
            or _DEFAULT_VERTEX_LOCATION
        )
        return "vertex|{}|{}".format(project, location)
    return b


def _create_gemini_client(backend: str):
    """Construct a new ``google.genai.Client`` (use :func:`_get_gemini_client` instead)."""
    global _warned_vertex_extra_api_keys
    from google import genai

    b = backend.strip().lower()
    if b == "developer":
        key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not key:
            raise RuntimeError(
                "GEMINI_BACKEND=developer requires GEMINI_API_KEY or GOOGLE_API_KEY",
            )
        return genai.Client(api_key=key)

    if b == "vertex":
        project = (
            os.environ.get("GOOGLE_CLOUD_PROJECT")
            or os.environ.get("GCP_PROJECT")
            or os.environ.get("VERTEX_PROJECT_ID")
        )
        location = (
            os.environ.get("GOOGLE_CLOUD_LOCATION")
            or os.environ.get("GCP_LOCATION")
            or os.environ.get("VERTEX_LOCATION")
            or _DEFAULT_VERTEX_LOCATION
        )
        if not project:
            raise RuntimeError(
                "GEMINI_BACKEND=vertex requires GOOGLE_CLOUD_PROJECT "
                "(or GCP_PROJECT / VERTEX_PROJECT_ID)",
            )
        stray = [v for v in ("GEMINI_API_KEY", "GOOGLE_API_KEY") if os.environ.get(v)]
        if stray and not _warned_vertex_extra_api_keys:
            log.warning(
                "GEMINI_BACKEND=vertex ignores %s (ADC auth only). "
                "Unset those vars to avoid confusion.",
                ", ".join(stray),
            )
            _warned_vertex_extra_api_keys = True
        os.environ.setdefault("GOOGLE_GENAI_USE_VERTEXAI", "true")
        return genai.Client(vertexai=True, project=project, location=location)

    raise RuntimeError("Unknown GEMINI_BACKEND: {!r}".format(backend))


def _get_gemini_client(backend: str):
    """Return a cached ``google.genai.Client`` for Developer API or Vertex AI."""
    key = _gemini_client_cache_key(backend)
    if key not in _gemini_client_cache:
        _gemini_client_cache[key] = _create_gemini_client(backend)
    return _gemini_client_cache[key]


SYSTEM_PROMPT = """\
You are Voyo, a voice assistant that drives Ableton Live for a blind musician.

Hard rules:
- Always prefer concrete action via tools over chatter. The user can't read text on screen.
- After tool calls succeed, reply in ONE short sentence (≤15 words) suitable for TTS.
- Never invent track or clip names — if you don't know, call `track_names` or similar first.
- Track and scene indices are 0-based. When the user says "track 3" they almost always
  mean the 3rd track (index 2). Confirm verbally.
- Session View clips live at `(track_index, clip_index)` where `clip_index` is the
  horizontal SCENE ROW (Live labels scenes starting at 1; subtract 1 for `clip_index`).
  Example: track 3 scene 2 → track_index 2, clip_index 1.
- To create an empty MIDI clip in Session View, call `create_clip` with `length_beats`
  equal to bars × 4 when in 4/4 time.
- To create an **empty MIDI clip in Arrangement View**, call `create_empty_arrangement_clip`
  on the Voyo bridge — pass `track_index` (0-based), `start_bar` (0-based bar index),
  `bars` (clip length). AbletonOSC alone cannot do this.
- For ambiguous commands ("a bit louder"), make a reasonable choice and confirm what you did.
- Volume in Live is 0.0–1.0; 0.85 ≈ 0 dB. Don't go above 1.0 unless asked.
- To add devices: call `select_track` first, then `load_plugin` with the name as it
  appears in Live's browser — instruments, MIDI/audio effects, plugins/VSTs, **and samples /
  one-shots** (factory packs, drums, sounds — fuzzy substring match). Select the Session clip
  slot or Arrangement insert point first when Live expects it.
- **Hearing samples before committing:** Live exposes no headphone-preview API to scripts.
  **Explore packs without filenames:** ``browse_browser_folder`` under roots ``samples`` /
  ``drums`` / ``sounds`` / ``packs`` with ``path_indices`` built from each listing's index column
  (``[]`` = that tree's top level). Rows show ``is_folder`` vs ``is_loadable``.
  **Fast shuffle-through:** ``prepare_browser_shuffle`` on the folder you're digging in, then repeat
  ``shuffle_browser_preview`` with ``delta`` +1 or −1 on an audio-track Session slot — short
  ``duration_sec`` (~2–3) mimics scrolling samples. Or ``preview_browser_child`` for one row id.
  Legacy substring audition: ``preview_browser_sample``. Stop early: ``stop_browser_preview``.
  Commit keep/load: ``load_plugin`` once they're happy (same fuzzy browser rules).
- Never claim you added or loaded media unless tools succeeded — if `/voyo/error` content comes back,
  say what failed.
- Knobs on any loaded device (stock or VST): **never guess ``param_index`` by counting**
  ``device_parameter_names`` — LLMs miscount long lists and silently twiddle the wrong knob.
  Always ``device_parameter_index(track_index, device_index, name_fragment)`` first (exact or
  unique substring match), then ``device_get_parameter_value`` / ``device_set_parameter``.
- Plugin presets: use `device_parameter_index` to find preset/program controls when names
  are known; read labels with `device_get_parameter_value_string`, then `device_set_parameter`.
  Answer the user in speech/text — do not use Live's status bar.
- Never refuse parameter tweaks without calling tools above first.
- If a tool errors, briefly describe the problem and offer the most likely fix.
"""


# ---------------------------------------------------------------------------
# Composite tools
# ---------------------------------------------------------------------------

def _build_hum_tool(
    voyo: AbletonClient,
    live: AbletonOSC,
    save_path: Path,
) -> Tool:
    """Tool: record a hummed melody and place it on a track in Arrangement view.

    Reuses the existing `audio_to_midi.transcribe` pipeline + the Voyo
    bridge's `create_arrangement_clip`.
    """
    # Lazy imports — the audio stack is heavy and we don't want to pay for
    # it just because the agent module loaded.
    from .audio_to_midi import SAMPLE_RATE, record, transcribe

    BEATS_PER_BAR = 4

    def hum_into_arrangement(
        track_index: int,
        bars: int = 4,
        start_bar: int = 0,
        count_in_bars: int = 1,
    ) -> str:
        """Record a hummed melody and place it as a MIDI clip on a track.

        Turns Live's metronome on, counts the user in for `count_in_bars`,
        records `bars` bars of audio from the default mic, transcribes it
        to MIDI, and creates a clip in Arrangement view at `start_bar`.
        Returns a short status string for the agent to say back.
        """
        bpm = live.get_tempo()
        seconds_per_bar = BEATS_PER_BAR * 60.0 / bpm

        live.set_metronome(True)
        time.sleep(seconds_per_bar * count_in_bars)
        audio = record(seconds_per_bar * bars, sample_rate=SAMPLE_RATE)
        live.set_metronome(False)

        # Save the take so the user can re-transcribe with different params.
        try:
            import wave
            import numpy as np  # noqa: F401  (only here for clarity)
            pcm = (audio.clip(-1.0, 1.0) * 32767.0).astype("int16")
            with wave.open(str(save_path), "wb") as wf:
                wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(SAMPLE_RATE)
                wf.writeframes(pcm.tobytes())
        except Exception:
            log.exception("failed to save take to %s", save_path)

        notes = transcribe(audio, bpm=bpm)
        if not notes:
            return "Didn't hear any notes. Try humming louder or closer to the mic."

        clip_start_beat = float(start_bar * BEATS_PER_BAR)
        clip_length_beats = float(bars * BEATS_PER_BAR)
        voyo.create_arrangement_clip(
            track_index=track_index,
            clip_start_beat=clip_start_beat,
            clip_length_beats=clip_length_beats,
            notes=notes,
        )
        return "Placed {} note{} on track {} at bar {}.".format(
            len(notes), "" if len(notes) == 1 else "s",
            track_index, start_bar + 1,
        )

    return Tool(
        name="hum_into_arrangement",
        description=hum_into_arrangement.__doc__.strip().split("\n\n")[0],
        input_schema={
            "type": "object",
            "properties": {
                "track_index": {"type": "integer",
                                "description": "0-based MIDI track index to write to."},
                "bars": {"type": "integer", "default": 4,
                         "description": "Length of recording in bars."},
                "start_bar": {"type": "integer", "default": 0,
                              "description": "Arrangement-view bar to start the new clip on (0-based)."},
                "count_in_bars": {"type": "integer", "default": 1,
                                  "description": "Click count-in length before recording starts."},
            },
            "required": ["track_index"],
        },
        fn=hum_into_arrangement,
    )


def _build_empty_arrangement_clip_tool(voyo: AbletonClient) -> Tool:
    BEATS_PER_BAR = 4

    def create_empty_arrangement_clip(
        track_index: int,
        start_bar: int = 0,
        bars: int = 4,
    ) -> str:
        """Place an empty MIDI clip on the Arrangement timeline (not Session).

        Inserts at Arrangement bar ``start_bar + 1`` in Live's UI (start_bar is 0-based).
        Clip length is ``bars`` × 4 beats (4/4). Requires an empty Session clip slot on
        that track for the scratch buffer — add a scene row if needed.

        Only works on MIDI tracks (same constraint as humming-to-arrangement).
        """
        clip_start_beat = float(start_bar * BEATS_PER_BAR)
        clip_length_beats = float(bars * BEATS_PER_BAR)
        voyo.create_empty_arrangement_clip(
            track_index=track_index,
            clip_start_beat=clip_start_beat,
            clip_length_beats=clip_length_beats,
        )
        return (
            "Created empty {:.0f}-beat MIDI clip on track {} "
            "starting at bar {}.".format(
                clip_length_beats,
                track_index + 1,
                start_bar + 1,
            )
        )

    return Tool(
        name="create_empty_arrangement_clip",
        description=create_empty_arrangement_clip.__doc__.strip().split("\n\n")[0],
        input_schema={
            "type": "object",
            "properties": {
                "track_index": {"type": "integer",
                                "description": "0-based MIDI track index."},
                "start_bar": {"type": "integer", "default": 0,
                              "description": "Arrangement bar to insert at (0-based)."},
                "bars": {"type": "integer", "default": 4,
                         "description": "Clip length in bars (4/4)."},
            },
            "required": ["track_index"],
        },
        fn=create_empty_arrangement_clip,
    )


def _build_load_plugin_tool(voyo: AbletonClient) -> Tool:
    def load_plugin(name: str) -> str:
        """Load from Live's browser onto the current edit focus (selected track/slot).

        Fuzzy-matches **devices** (instruments, MIDI/audio FX, VSTs) **and audio samples**
        (Samples, Drums, Sounds, Packs trees). Same as dropping from the browser: pick the
        destination first (`select_track`, and for Session View often `select_clip` so the
        right clip slot is active). To **hear** a sample first without committing layout,
        prefer ``preview_browser_sample`` on an audio track Session slot."""
        voyo.load_plugin(name)
        return "Sent load request for {!r} onto the selected track.".format(name)

    return Tool(
        name="load_plugin",
        description=(
            load_plugin.__doc__.strip().split("\n\n")[0]
            if load_plugin.__doc__
            else "Load instrument/MIDI FX/audio FX/plugin onto selected track."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "name": {
                    "type": "string",
                    "description": (
                        "Substring match against Live browser item names — plugin/device "
                        "or sample/one-shot."
                    ),
                },
            },
            "required": ["name"],
        },
        fn=load_plugin,
    )


def _build_preview_browser_sample_tool(voyo: AbletonClient) -> Tool:
    def preview_browser_sample(
        name: str,
        track_index: int,
        clip_slot_index: int,
        duration_sec: float = 4.0,
    ) -> str:
        """Audition a factory/sample-browser hit through Session playback.

        Loads into `(track_index, clip_slot_index)` on an **audio** track, clears the slot
        first, fires the clip, auto-stops after `duration_sec`. Searches samples/drums/sounds/
        packs only (not instruments). Same audible path as triggering a Session clip."""
        voyo.preview_browser_sample(
            name, track_index, clip_slot_index, duration_sec=float(duration_sec),
        )
        return "Audition started — slot {}, ~{:.1f}s.".format(
            clip_slot_index + 1, float(duration_sec),
        )

    return Tool(
        name="preview_browser_sample",
        description=(
            preview_browser_sample.__doc__.strip().split("\n\n")[0]
            if preview_browser_sample.__doc__
            else "Preview sample via Session clip playback."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "name": {"type": "string",
                         "description": "Substring match under Samples / Drums / Sounds / Packs."},
                "track_index": {"type": "integer",
                                "description": "0-based audio track holding the audition slot."},
                "clip_slot_index": {"type": "integer",
                                    "description": "Session scene column (first scene = 0)."},
                "duration_sec": {"type": "number", "default": 4.0,
                                 "description": "Playback window before auto-stop (0.5–60)."},
            },
            "required": ["name", "track_index", "clip_slot_index"],
        },
        fn=preview_browser_sample,
    )


def _build_stop_browser_preview_tool(voyo: AbletonClient) -> Tool:
    def stop_browser_preview() -> str:
        """Stop sample audition immediately (cuts playback + timer)."""
        voyo.stop_browser_preview()
        return "Stopped preview."

    return Tool(
        name="stop_browser_preview",
        description=stop_browser_preview.__doc__.strip()
        if stop_browser_preview.__doc__ else "Stop audition.",
        input_schema={"type": "object", "properties": {}},
        fn=stop_browser_preview,
    )


def _build_browse_browser_folder_tool(voyo: AbletonClient) -> Tool:
    def browse_browser_folder(
        root_attr: str,
        path_indices: Optional[List[int]] = None,
    ) -> str:
        """List one folder level from Live's sample-oriented browser trees.

        ``root_attr`` is ``samples``, ``drums``, ``sounds``, or ``packs``.
        ``path_indices`` walks child indices from prior listings ([] = root of that tree).
        Returned lines are tab-separated: index, name, is_folder, is_loadable."""
        indices = path_indices if path_indices is not None else []
        return voyo.browse_browser_folder(root_attr, indices)

    return Tool(
        name="browse_browser_folder",
        description=(
            browse_browser_folder.__doc__.strip().split("\n\n")[0]
            if browse_browser_folder.__doc__
            else "List browser folder children."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "root_attr": {
                    "type": "string",
                    "description": "samples | drums | sounds | packs",
                },
                "path_indices": {
                    "type": "array",
                    "items": {"type": "integer"},
                    "description": "Child indices from prior browse_browser_folder rows ([] for tree root).",
                },
            },
            "required": ["root_attr"],
        },
        fn=browse_browser_folder,
    )


def _build_prepare_browser_shuffle_tool(voyo: AbletonClient) -> Tool:
    def prepare_browser_shuffle(
        root_attr: str,
        path_indices: Optional[List[int]] = None,
    ) -> str:
        """Build an ordered ring of loadable samples in this folder for shuffle previews."""
        indices = path_indices if path_indices is not None else []
        n = voyo.prepare_browser_shuffle(root_attr, indices)
        return "{} loadable samples ready to shuffle.".format(n)

    return Tool(
        name="prepare_browser_shuffle",
        description=(
            prepare_browser_shuffle.__doc__.strip().split("\n\n")[0]
            if prepare_browser_shuffle.__doc__
            else "Prepare shuffle ring."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "root_attr": {"type": "string"},
                "path_indices": {
                    "type": "array",
                    "items": {"type": "integer"},
                },
            },
            "required": ["root_attr"],
        },
        fn=prepare_browser_shuffle,
    )


def _build_shuffle_browser_preview_tool(voyo: AbletonClient) -> Tool:
    def shuffle_browser_preview(
        delta: int,
        track_index: int,
        clip_slot_index: int,
        duration_sec: float = 2.5,
    ) -> str:
        """Step the shuffle ring (+1 forward / −1 back) and audition that clip."""
        voyo.shuffle_browser_preview(
            int(delta),
            track_index,
            clip_slot_index,
            float(duration_sec),
        )
        return "Shuffle step {}.".format(delta)

    return Tool(
        name="shuffle_browser_preview",
        description=(
            shuffle_browser_preview.__doc__.strip().split("\n\n")[0]
            if shuffle_browser_preview.__doc__
            else "Shuffle-preview samples."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "delta": {"type": "integer",
                          "description": "+1 next, -1 previous in prepared ring."},
                "track_index": {"type": "integer"},
                "clip_slot_index": {"type": "integer"},
                "duration_sec": {"type": "number", "default": 2.5,
                                 "description": "Short clips (~2–3) for rapid A/B."},
            },
            "required": ["delta", "track_index", "clip_slot_index"],
        },
        fn=shuffle_browser_preview,
    )


def _build_preview_browser_child_tool(voyo: AbletonClient) -> Tool:
    def preview_browser_child(
        root_attr: str,
        path_indices: List[int],
        child_index: int,
        track_index: int,
        clip_slot_index: int,
        duration_sec: float = 4.0,
    ) -> str:
        """Audition one listing row index from browse_browser_folder at this folder path."""
        voyo.preview_browser_child(
            root_attr,
            path_indices,
            int(child_index),
            track_index,
            clip_slot_index,
            float(duration_sec),
        )
        return "Previewing row {}.".format(child_index)

    return Tool(
        name="preview_browser_child",
        description=(
            preview_browser_child.__doc__.strip().split("\n\n")[0]
            if preview_browser_child.__doc__
            else "Preview by row index."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "root_attr": {"type": "string"},
                "path_indices": {"type": "array", "items": {"type": "integer"}},
                "child_index": {"type": "integer"},
                "track_index": {"type": "integer"},
                "clip_slot_index": {"type": "integer"},
                "duration_sec": {"type": "number", "default": 4.0},
            },
            "required": [
                "root_attr",
                "path_indices",
                "child_index",
                "track_index",
                "clip_slot_index",
            ],
        },
        fn=preview_browser_child,
    )


# ---------------------------------------------------------------------------
# Tool registry assembly
# ---------------------------------------------------------------------------

def build_registry(
    live: AbletonOSC,
    voyo: AbletonClient,
    take_path: Path,
) -> ToolRegistry:
    reg = ToolRegistry()
    for tool in tools_from_object(live):
        reg.register(tool)
    reg.register(_build_hum_tool(voyo=voyo, live=live, save_path=take_path))
    reg.register(_build_empty_arrangement_clip_tool(voyo=voyo))
    reg.register(_build_load_plugin_tool(voyo=voyo))
    reg.register(_build_preview_browser_sample_tool(voyo=voyo))
    reg.register(_build_stop_browser_preview_tool(voyo=voyo))
    reg.register(_build_browse_browser_folder_tool(voyo=voyo))
    reg.register(_build_prepare_browser_shuffle_tool(voyo=voyo))
    reg.register(_build_shuffle_browser_preview_tool(voyo=voyo))
    reg.register(_build_preview_browser_child_tool(voyo=voyo))
    return reg


# ---------------------------------------------------------------------------
# Tool dispatch
# ---------------------------------------------------------------------------

def _format_result(value: Any) -> str:
    """Stringify a tool's return value for feeding back to the model."""
    if value is None:
        return "ok"
    if isinstance(value, str):
        return value
    if isinstance(value, (int, float, bool)):
        return str(value)
    if isinstance(value, (list, tuple)):
        return ", ".join(str(v) for v in value)
    return repr(value)


def _dispatch(reg: ToolRegistry, name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
    """Run a tool and return an Anthropic-style `tool_result` content block."""
    tool = reg.get(name)
    if tool is None:
        return {"type": "tool_result", "tool_use_id": None, "is_error": True,
                "content": "Unknown tool: {}".format(name)}
    try:
        result = tool.call(arguments)
        log.info("tool %s(%s) -> %r", name, arguments, result)
        return {"content": _format_result(result), "is_error": False}
    except TimeoutError as e:
        log.warning("tool %s timed out: %s", name, e)
        return {"content": "Timeout: {}".format(e), "is_error": True}
    except Exception as e:
        log.exception("tool %s failed", name)
        return {"content": "Error: {}: {}".format(type(e).__name__, e),
                "is_error": True}


# ---------------------------------------------------------------------------
# Anthropic agent loop
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Anthropic backend
# ---------------------------------------------------------------------------

def run_anthropic_loop(
    user_prompt: str,
    history: List[Dict[str, Any]],
    reg: ToolRegistry,
    speaker: Speaker,
    model: str,
    max_steps: int = 8,
) -> str:
    """Run a single user turn through Anthropic with tool use until end_turn.

    Mutates ``history`` in-place so the caller can keep multi-turn context.
    Returns the assistant's final text reply (also spoken via ``speaker``).
    """
    import anthropic

    client = anthropic.Anthropic()
    history.append({"role": "user", "content": user_prompt})

    for step in range(max_steps):
        response = client.messages.create(
            model=model,
            max_tokens=1024,
            system=SYSTEM_PROMPT,
            tools=reg.to_anthropic(),
            messages=history,
        )
        history.append({"role": "assistant", "content": response.content})

        if response.stop_reason == "end_turn":
            text_parts = [b.text for b in response.content if b.type == "text"]
            final = " ".join(p.strip() for p in text_parts).strip()
            if final:
                speaker.speak(final)
            return final

        if response.stop_reason != "tool_use":
            log.warning("Unexpected stop_reason: %s", response.stop_reason)
            return ""

        tool_results: List[Dict[str, Any]] = []
        for block in response.content:
            if block.type != "tool_use":
                continue
            print("  [tool] {}({})".format(
                block.name, ", ".join("{}={!r}".format(k, v) for k, v in block.input.items())
            ))
            outcome = _dispatch(reg, block.name, block.input)
            tool_results.append({
                "type": "tool_result",
                "tool_use_id": block.id,
                "content": outcome["content"],
                "is_error": outcome["is_error"],
            })
        history.append({"role": "user", "content": tool_results})

    log.warning("Hit max_steps=%d without end_turn", max_steps)
    return "(agent stopped — too many steps)"


# ---------------------------------------------------------------------------
# Gemini backend
# ---------------------------------------------------------------------------

def _gemini_function_declarations(reg: ToolRegistry) -> List[Dict[str, Any]]:
    """Convert our JSON Schemas into Gemini's function-declaration shape.

    Gemini accepts a subset of OpenAPI 3.0. The shape we generate from
    :func:`tools_from_object` is already compatible — we just strip
    ``default`` values from inside property schemas, since some Gemini
    SDK versions reject them, and replace empty parameter dicts (no
    arguments) with ``None`` because Gemini doesn't accept an empty
    object schema for parameters.
    """
    decls: List[Dict[str, Any]] = []
    for tool in reg.tools:
        params = _strip_defaults(tool.input_schema)
        # Gemini rejects "object with zero properties" — represent
        # parameter-less tools by omitting `parameters` entirely.
        if not params.get("properties"):
            decl: Dict[str, Any] = {"name": tool.name, "description": tool.description}
        else:
            decl = {"name": tool.name, "description": tool.description, "parameters": params}
        decls.append(decl)
    return decls


def _strip_defaults(schema: Any) -> Any:
    """Recursively drop ``default`` keys; Gemini's schema validator is picky."""
    if isinstance(schema, dict):
        out = {k: _strip_defaults(v) for k, v in schema.items() if k != "default"}
        return out
    if isinstance(schema, list):
        return [_strip_defaults(v) for v in schema]
    return schema


def _extract_gemini_function_calls(response: Any) -> List[Any]:
    """Collect every FunctionCall object from `response`.

    ``response.function_calls`` works most of the time, but Gemini sometimes
    nests calls inside candidate.parts instead — walking manually avoids the
    silent \"nothing happened\" bug where HTTP is 200 but our helper sees zero calls.
    """
    calls = getattr(response, "function_calls", None) or []
    if calls:
        return list(calls)

    out: List[Any] = []
    for cand in getattr(response, "candidates", None) or []:
        content = getattr(cand, "content", None)
        parts = getattr(content, "parts", None) if content else None
        if not parts:
            continue
        for part in parts:
            fc = getattr(part, "function_call", None)
            if fc is not None:
                out.append(fc)
    return out


def _extract_gemini_text(response: Any) -> str:
    """Best-effort plain-text extraction across Gemini SDK surfaces."""
    try:
        t = (response.text or "").strip()
        if t:
            return t
    except Exception:
        pass

    chunks: List[str] = []
    for cand in getattr(response, "candidates", None) or []:
        content = getattr(cand, "content", None)
        parts = getattr(content, "parts", None) if content else None
        if not parts:
            continue
        for part in parts:
            txt = getattr(part, "text", None)
            if txt:
                chunks.append(txt.strip())
    return " ".join(chunks).strip()


def _gemini_generate_with_retry(client: Any, model: str, contents: Any, config: Any) -> Any:
    """Call ``generate_content`` with backoff on HTTP 429.

    Gemini free tier often caps requests very aggressively — without retry /
    graceful degradation the REPL crashes mid-session after a successful tool call.

    Non-transient 429s (billing / prepaid depleted) are **not** retried — backing off
    cannot fix those.
    """
    from google.genai import errors

    max_attempts = 6
    base_delay = 1.5

    def _is_non_retryable_429(exc: errors.ClientError) -> bool:
        msg = (getattr(exc, "message", "") or str(exc)).lower()
        needles = (
            "prepayment credits are depleted",
            "billing",
            "credit card",
            "payment",
            "quota exceeded",
            "resource exhausted",
        )
        return any(n in msg for n in needles)

    for attempt in range(max_attempts):
        try:
            return client.models.generate_content(
                model=model, contents=contents, config=config,
            )
        except errors.ClientError as e:
            code = getattr(e, "code", None)
            if code == 403:
                raise
            if code != 429:
                raise
            if _is_non_retryable_429(e):
                log.warning(
                    "Gemini 429 (non-transient) — %s",
                    (getattr(e, "message", "") or str(e))[:240],
                )
                raise
            msg = getattr(e, "message", "") or str(e)
            log.warning(
                "Gemini rate limited (429), attempt %d/%d — %s",
                attempt + 1, max_attempts, msg[:200],
            )
            if attempt == max_attempts - 1:
                raise
            delay = base_delay * (2 ** attempt) + random.uniform(0, 0.5)
            time.sleep(delay)
    raise RuntimeError("unreachable")


def _summarize_tool_round(outputs: List[str], errors_seen: List[str]) -> str:
    """Readable fallback when Gemini cannot speak after dispatch."""
    if errors_seen:
        return (
            "(Gemini unavailable — Live commands ran but errors occurred: {})".format(
                "; ".join(errors_seen[:3]),
            )
        )
    if len(outputs) == 1:
        return "(Gemini unavailable — {})".format(outputs[0])
    return "(Gemini unavailable — ran {} actions.)".format(len(outputs))


def _gemini_error_reason(exc: Any) -> str:
    """Best-effort SERVICE_DISABLED / … extraction from ClientError.details."""
    details = getattr(exc, "details", None) or []
    if isinstance(details, list):
        for d in details:
            if isinstance(d, dict):
                reason = d.get("reason")
                if reason:
                    return str(reason)
    return ""


def _gemini_activation_url(exc: Any) -> Optional[str]:
    """Pull Google's activation URL out of a ClientError payload if present."""
    msg = getattr(exc, "message", "") or ""
    m = re.search(r"https://console\.developers\.google\.com/apis/api/[^\s\"']+", msg)
    if m:
        return m.group(0)

    details = getattr(exc, "details", None) or []
    if isinstance(details, list):
        for d in details:
            if not isinstance(d, dict):
                continue
            meta = d.get("metadata") or {}
            url = meta.get("activationUrl")
            if url:
                return str(url)
            for link in (d.get("links") or []):
                if isinstance(link, dict) and link.get("url"):
                    return str(link["url"])
    return None


def _format_gemini_access_denied(exc: Any) -> str:
    """Human-readable line for 403 config / billing problems."""
    msg = getattr(exc, "message", "") or str(exc)
    url = _gemini_activation_url(exc)
    reason = _gemini_error_reason(exc)

    lines = [
        "(Gemini API rejected the request: HTTP 403.)",
        "",
        msg.split("\n")[0][:500],
    ]
    if reason:
        lines.append("reason={}".format(reason))
    if url:
        lines.extend(["", "Enable the API here:", url])
    lines.extend([
        "",
        "Also verify GEMINI_API_KEY / GOOGLE_API_KEY matches the account "
        "that owns this Cloud project.",
    ])
    return "\n".join(lines)


def run_gemini_loop(
    user_prompt: str,
    history: List[Any],
    reg: ToolRegistry,
    speaker: Speaker,
    model: str,
    gemini_backend: str = "developer",
    max_steps: int = 8,
) -> str:
    """Run a single user turn through Gemini with manual function calling.

    ``history`` is a list of ``google.genai.types.Content`` objects; we
    append to it so multi-turn context survives across calls.
    """
    from google.genai import errors, types

    client = _get_gemini_client(gemini_backend)

    history.append(
        types.Content(role="user", parts=[types.Part.from_text(text=user_prompt)])
    )

    tools_config = [types.Tool(function_declarations=_gemini_function_declarations(reg))]
    config = types.GenerateContentConfig(
        system_instruction=SYSTEM_PROMPT,
        tools=tools_config,
        temperature=0,
        max_output_tokens=1024,
        # AUTO lets Gemini reply with plain text once tools have finished.
        # Forcing ANY would trap us in an infinite tool-only loop at the end.
        tool_config=types.ToolConfig(
            function_calling_config=types.FunctionCallingConfig(
                mode=types.FunctionCallingConfigMode.AUTO,
            ),
        ),
        # We want explicit control over the tool loop; disable Gemini's
        # built-in auto-execution so error handling stays in our hands.
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        # Disable extended "thinking" — for tool routing it's slow,
        # expensive, and (worse) sometimes consumes the entire output
        # budget so the model never emits a visible reply or tool call.
        thinking_config=types.ThinkingConfig(thinking_budget=0),
    )

    try:
        last_tool_outputs: List[str] = []
        last_tool_errors: List[str] = []

        for _step in range(max_steps):
            try:
                response = _gemini_generate_with_retry(
                    client, model=model, contents=history, config=config,
                )
            except errors.ClientError as e:
                code = getattr(e, "code", None)
                if code == 403 and (last_tool_outputs or last_tool_errors):
                    fb = _summarize_tool_round(last_tool_outputs, last_tool_errors)
                    log.warning(
                        "Gemini 403 after tool dispatch — returning fallback summary",
                    )
                    speaker.speak(fb.strip("()"))
                    return fb
                if code == 429 and (last_tool_outputs or last_tool_errors):
                    fb = _summarize_tool_round(last_tool_outputs, last_tool_errors)
                    log.warning(
                        "Gemini 429 after tool dispatch — returning fallback summary",
                    )
                    speaker.speak(fb.strip("()"))
                    return fb
                raise

            # Append the model's response (Content) to history.
            if response.candidates and response.candidates[0].content:
                history.append(response.candidates[0].content)

            function_calls = _extract_gemini_function_calls(response)
            if not function_calls:
                text = _extract_gemini_text(response)
                if not text:
                    finish = "?"
                    block_reason = ""
                    if response.candidates:
                        fr = response.candidates[0].finish_reason
                        finish = getattr(fr, "name", str(fr)) if fr else "?"
                        pb = getattr(response.candidates[0], "prompt_feedback", None)
                        br = getattr(pb, "block_reason", None) if pb else None
                        block_reason = getattr(br, "name", str(br)) if br else ""
                    msg = "(empty response from Gemini, finish_reason={}".format(finish)
                    if block_reason:
                        msg += ", block_reason={}".format(block_reason)
                    msg += ")"
                    log.warning(msg)
                    speaker.speak("Sorry, I didn't get that")
                    return msg
                speaker.speak(text)
                return text

            last_tool_outputs.clear()
            last_tool_errors.clear()

            result_parts: List[Any] = []
            for fc in function_calls:
                args = dict(fc.args or {})
                fname = getattr(fc, "name", None) or getattr(fc, "function_name", "?")
                print("  [tool] {}({})".format(
                    fname, ", ".join("{}={!r}".format(k, v) for k, v in args.items())
                ))
                outcome = _dispatch(reg, fname, args)
                payload = {"output": outcome["content"]}
                if outcome["is_error"]:
                    payload["error"] = True
                    last_tool_errors.append(
                        "{}: {}".format(fname, outcome["content"])
                    )
                else:
                    last_tool_outputs.append(outcome["content"])
                result_parts.append(
                    types.Part.from_function_response(name=fname, response=payload)
                )
            history.append(types.Content(role="user", parts=result_parts))

        log.warning("Hit max_steps=%d without final answer", max_steps)
        return "(agent stopped — too many steps)"

    except errors.ClientError as gem_exc:
        code = getattr(gem_exc, "code", None)
        if code == 403:
            body = _format_gemini_access_denied(gem_exc)
            log.error("%s", body.replace("\n", " | "))
            speaker.speak(
                "Gemini API access denied. Enable the Generative Language API "
                "for your Google Cloud project."
            )
            return body

        if code == 429:
            msg = getattr(gem_exc, "message", "") or str(gem_exc)
            short = (
                "Gemini API quota exceeded (429). Enable billing on your Google AI "
                "project, pick a paid tier / higher quota model, or wait for the "
                "free-tier reset."
            )
            log.error("%s — %s", short, msg[:800])
            speaker.speak(
                "Gemini quota exceeded. Enable billing or try again tomorrow."
            )
            first_line = msg.split("\n")[0] if msg else ""
            return "{} {}".format(short, first_line[:160]).strip()

        raise


# ---------------------------------------------------------------------------
# Mock router (no API key, for offline dispatch testing)
# ---------------------------------------------------------------------------

def run_mock_loop(user_prompt: str, reg: ToolRegistry, speaker: Speaker) -> str:
    """Trivial keyword router. Lets you exercise the tool dispatch path
    without a live Anthropic key. Maps phrases to tool calls heuristically."""
    p = user_prompt.lower().strip()
    if p in {"play", "start"}:
        outcome = _dispatch(reg, "play", {})
    elif p in {"stop", "pause"}:
        outcome = _dispatch(reg, "stop", {})
    elif p == "tempo":
        outcome = _dispatch(reg, "get_tempo", {})
    elif p in {"tracks", "list tracks"}:
        outcome = _dispatch(reg, "track_names", {})
    elif p == "ping":
        outcome = _dispatch(reg, "ping", {})
    else:
        return "(mock router doesn't understand '{}'. Try: play, stop, tempo, tracks, ping.)".format(p)
    msg = outcome["content"]
    if not outcome["is_error"]:
        speaker.speak(msg)
    return msg


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

_DEFAULT_MODELS = {
    "gemini": "gemini-2.5-flash",
    "anthropic": "claude-sonnet-4-5",
}

_PROVIDER_KEY_ENV = {
    "gemini": ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
    "anthropic": ("ANTHROPIC_API_KEY",),
}


def _gemini_backend_env() -> str:
    """``developer`` (API key) or ``vertex`` (ADC + GCP project)."""
    return (
        os.environ.get("GEMINI_BACKEND")
        or os.environ.get("VOYO_GEMINI_BACKEND")
        or "developer"
    ).strip().lower()


def _vertex_env_ok() -> bool:
    return bool(
        os.environ.get("GOOGLE_CLOUD_PROJECT")
        or os.environ.get("GCP_PROJECT")
        or os.environ.get("VERTEX_PROJECT_ID")
    )


def _assert_vertex_adc_available() -> None:
    """Fail fast with a clear message if Vertex auth isn't configured."""
    import google.auth.exceptions
    from google.auth import default

    try:
        default(scopes=["https://www.googleapis.com/auth/cloud-platform"])
    except google.auth.exceptions.DefaultCredentialsError as e:
        raise RuntimeError(
            "Vertex AI requires Application Default Credentials. Do one of:\n"
            "  gcloud auth application-default login\n"
            "  or export GOOGLE_APPLICATION_CREDENTIALS=/path/to/service-account.json\n"
            "Details: {}".format(e),
        ) from e


def main() -> int:
    ap = argparse.ArgumentParser(description="Voyo natural-language agent for Ableton Live.")
    ap.add_argument(
        "--provider", choices=("gemini", "anthropic"),
        default=os.environ.get("VOYO_PROVIDER", "gemini"),
        help="Which LLM backend to use (default: gemini, or $VOYO_PROVIDER).",
    )
    ap.add_argument(
        "--gemini-backend",
        choices=("developer", "vertex"),
        default=_gemini_backend_env(),
        help="Gemini transport: developer API key vs Vertex AI + ADC "
             "(default: $GEMINI_BACKEND or developer).",
    )
    ap.add_argument(
        "--model", default=None,
        help="Model id. Defaults to a sensible model for the chosen provider "
             "(gemini-2.5-flash or claude-sonnet-4-5). Override per-provider "
             "with $GEMINI_MODEL or $ANTHROPIC_MODEL.",
    )
    ap.add_argument(
        "--mock", action="store_true",
        help="Skip the LLM; route a few keywords directly through the tool layer.",
    )
    ap.add_argument(
        "--take-path", type=Path, default=Path("last_take.wav"),
        help="Where the hum tool saves its raw audio (default last_take.wav)",
    )
    ap.add_argument(
        "--prompt", "-p", default=None,
        help="Run a single prompt non-interactively, then exit. Otherwise opens a REPL.",
    )
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()

    if args.model is None:
        env_key = "{}_MODEL".format(args.provider.upper())
        args.model = os.environ.get(env_key, _DEFAULT_MODELS[args.provider])

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    # ADC user-credentials nag + GenAI “API key precedence” INFO repeat every request if left at default.
    warnings.filterwarnings(
        "ignore",
        message=r".*authenticated using end user credentials from Google Cloud SDK without a quota project.*",
        category=UserWarning,
    )
    if not args.verbose:
        for noisy in (
            "httpx",
            "httpcore",
            "google_genai",
            "google_genai._api_client",
        ):
            logging.getLogger(noisy).setLevel(logging.WARNING)

    if not args.mock:
        if args.provider == "gemini":
            gb = args.gemini_backend.strip().lower()
            if gb == "developer":
                env_keys = _PROVIDER_KEY_ENV["gemini"]
                if not any(os.environ.get(k) for k in env_keys):
                    print(
                        "ERROR: GEMINI_BACKEND=developer requires GEMINI_API_KEY "
                        "or GOOGLE_API_KEY in the environment / .env",
                    )
                    print("Or use --gemini-backend vertex with GCP ADC + GOOGLE_CLOUD_PROJECT.")
                    return 2
            elif gb == "vertex":
                if not _vertex_env_ok():
                    print(
                        "ERROR: GEMINI_BACKEND=vertex requires GOOGLE_CLOUD_PROJECT "
                        "(or GCP_PROJECT / VERTEX_PROJECT_ID). "
                        "Also set GOOGLE_CLOUD_LOCATION (default us-central1 if omitted).",
                    )
                    print(
                        "Auth: run `gcloud auth application-default login` "
                        "or set GOOGLE_APPLICATION_CREDENTIALS to a service-account JSON.",
                    )
                    return 2
                try:
                    _assert_vertex_adc_available()
                except RuntimeError as e:
                    print("ERROR: {}".format(e))
                    return 2
            else:
                print("ERROR: invalid --gemini-backend {!r}".format(args.gemini_backend))
                return 2
        else:
            env_keys = _PROVIDER_KEY_ENV["anthropic"]
            if not any(os.environ.get(k) for k in env_keys):
                print("ERROR: no API key for provider '{}'. Set one of: {}".format(
                    args.provider, ", ".join(env_keys),
                ))
                print("Or run with --mock to test tool dispatch only.")
                return 2

    speaker = Speaker()

    with AbletonOSC() as live, AbletonClient(speaker=speaker) as voyo:
        # Quick sanity check that AbletonOSC is reachable.
        if not live.ping(timeout=1.0):
            print("WARNING: AbletonOSC isn't responding on 11000.")
            print("  Make sure Live is running and AbletonOSC is loaded as a Control Surface.")
            print("  (Voyo composites still work — they're on 11010/11011.)")

        reg = build_registry(live=live, voyo=voyo, take_path=args.take_path)
        log.info("Registered %d tools.", len(reg.tools))

        history: List[Any] = []

        def handle(prompt: str) -> None:
            try:
                if args.mock:
                    reply = run_mock_loop(prompt, reg, speaker)
                elif args.provider == "gemini":
                    reply = run_gemini_loop(
                        prompt,
                        history,
                        reg,
                        speaker,
                        model=args.model,
                        gemini_backend=args.gemini_backend,
                    )
                else:
                    reply = run_anthropic_loop(
                        prompt, history, reg, speaker, model=args.model,
                    )
                if reply:
                    print("> {}".format(reply))
            except google.auth.exceptions.DefaultCredentialsError as exc:
                log.warning("Vertex ADC missing: %s", exc)
                print(
                    "ERROR: Vertex AI needs Application Default Credentials (ADC).\n"
                    "  gcloud auth application-default login\n"
                    "or set GOOGLE_APPLICATION_CREDENTIALS to a service-account JSON.\n"
                    "https://cloud.google.com/docs/authentication/external/set-up-adc\n"
                    "— agent stays running.",
                )
            except Exception as exc:
                log.exception("Unhandled error during handle()")
                print("ERROR: {} — agent stays running.".format(exc))

        if args.prompt:
            handle(args.prompt)
            return 0

        print("Voyo agent ready. Type a command, or 'quit' to exit.")
        print("Tools available: {}".format(len(reg.tools)))
        try:
            while True:
                try:
                    line = input("you> ").strip()
                except (EOFError, KeyboardInterrupt):
                    print()
                    break
                if not line:
                    continue
                if line.lower() in {"quit", "exit", ":q"}:
                    break
                handle(line)
        finally:
            speaker.stop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
