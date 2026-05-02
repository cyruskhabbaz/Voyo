"""OSC client + feedback listener — the controller-side half of the voyo bridge.

NOTE: Voyo uses ports 11010 (out) / 11011 (in). Standard AbletonOSC defaults
to 11000/11001, so the two scripts can run side by side in Live without
clashing. See :mod:`controller.ableton_osc` for the AbletonOSC client.

Outbound (controller → Ableton) on port 11010:
    /live/select_track            i           track_index
    /live/load_plugin             s           plugin_name
    /live/preview_browser_sample   sii[f]      name, track_index, clip_slot_index [, duration_sec]
    /live/stop_browser_preview    (none)
    /live/browser_list            s i i...      root_attr, path_len, path indices...
    /live/browser_shuffle_prepare s i i...    root_attr, path_len, path indices...
    /live/browser_shuffle_preview iiif          delta, track_index, clip_slot_index, duration_sec
    /live/preview_browser_child   s i i...iiif  root, path_len, path..., child_idx, track, slot, dur
    /live/set_parameter           iif         device_index, param_index, value
    /live/insert_midi_note        iiiffff     track, clip, pitch, start, duration, velocity

Inbound (Ableton → controller) on port 11011:
    /voyo/track_name              is          index, name       -> spoken via TTS
    /voyo/ok                      s           op
    /voyo/error                   ss          op, message       -> spoken via TTS
    /voyo/preview_started         s           browser_item_label -> spoken via TTS
    /voyo/browser_ls_data         s           listing text (blocking browse reply)
    /voyo/browser_shuffle_ready   i           loadable count after shuffle_prepare
    /voyo/tempo                   f           bpm               -> reply to get_tempo
    /voyo/empty_slot              ii          track_index, slot_index (-1 = none)

Phase D additions:
    /live/get_tempo               (none)
    /live/metronome               i           1/0 enable
    /live/find_empty_slot         i           track_index
    /live/clear_clip              ii          track_index, slot_index
    /live/create_arrangement_clip iff + N*(iff f)
                                              track, clip_start_beat, clip_len_beats,
                                              then a flat list of (pitch, note_start,
                                              dur, velocity) quadruples.
    /live/create_empty_arrangement_clip iff   track_index, clip_start_beat,
                                              clip_length_beats — empty MIDI clip
                                              placed on the Arrangement timeline.
    /live/clear_arrangement_clip  if          track_index, clip_start_beat
"""

from __future__ import annotations

import logging
import threading
from typing import Any, Callable, Iterable, List, Optional, Tuple

from pythonosc.dispatcher import Dispatcher
from pythonosc.osc_server import ThreadingOSCUDPServer
from pythonosc.udp_client import SimpleUDPClient

from .speaker import Speaker

log = logging.getLogger("voyo.osc")


DEFAULT_SEND_HOST = "127.0.0.1"
DEFAULT_SEND_PORT = 11010
DEFAULT_LISTEN_HOST = "127.0.0.1"
DEFAULT_LISTEN_PORT = 11011


class AbletonClient:
    """Send commands to the Ableton Remote Script and handle its replies.

    The client owns a background UDP server that listens for confirmation /
    feedback messages. Feedback is routed to a :class:`Speaker` so blind
    users get immediate audio confirmation.
    """

    def __init__(
        self,
        send_host: str = DEFAULT_SEND_HOST,
        send_port: int = DEFAULT_SEND_PORT,
        listen_host: str = DEFAULT_LISTEN_HOST,
        listen_port: int = DEFAULT_LISTEN_PORT,
        speaker: Optional[Speaker] = None,
    ) -> None:
        self._client = SimpleUDPClient(send_host, send_port)
        self._speaker = speaker if speaker is not None else Speaker()

        self._dispatcher = Dispatcher()
        self._dispatcher.map("/voyo/track_name", self._on_track_name)
        self._dispatcher.map("/voyo/ok", self._on_ok)
        self._dispatcher.map("/voyo/error", self._on_error)
        self._dispatcher.map("/voyo/tempo", self._on_tempo)
        self._dispatcher.map("/voyo/empty_slot", self._on_empty_slot)
        self._dispatcher.map("/voyo/track_created", self._on_track_created)
        self._dispatcher.map("/voyo/preview_started", self._on_preview_started)
        self._dispatcher.map("/voyo/browser_ls_data", self._on_browser_ls_data)
        self._dispatcher.map("/voyo/browser_shuffle_ready", self._on_browser_shuffle_ready)
        self._dispatcher.set_default_handler(self._on_unknown)

        # Latches for blocking request/reply helpers (get_tempo, find_empty_slot,
        # create_midi_track). Each holds a threading.Event + the most recent value.
        self._tempo_event = threading.Event()
        self._tempo_value: Optional[float] = None
        self._slot_event = threading.Event()
        self._slot_value: Optional[Tuple[int, int]] = None
        self._track_created_event = threading.Event()
        self._track_created_value: Optional[int] = None
        self._browser_ls_event = threading.Event()
        self._browser_ls_text: Optional[str] = None
        self._shuffle_ready_event = threading.Event()
        self._shuffle_ready_count: Optional[int] = None

        self._server = ThreadingOSCUDPServer(
            (listen_host, listen_port), self._dispatcher
        )
        self._server_thread = threading.Thread(
            target=self._server.serve_forever,
            name="voyo-osc-listener",
            daemon=True,
        )

        # Optional user-supplied callbacks (set by caller after construction).
        self.on_track_name: Optional[Callable[[int, str], None]] = None
        self.on_ok: Optional[Callable[[str], None]] = None
        self.on_error: Optional[Callable[[str, str], None]] = None

    # ------------------------------------------------------------------ lifecycle
    def start(self) -> None:
        self._server_thread.start()
        log.info(
            "Listening for Ableton feedback on %s:%d",
            *self._server.server_address,
        )

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._speaker.stop()

    def __enter__(self) -> "AbletonClient":
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    # ------------------------------------------------------------------ outbound
    def select_track(self, index: int) -> None:
        """Select a track by index (0-based). Ableton will reply with
        /voyo/track_name so the name can be spoken."""
        log.debug("select_track(%d)", index)
        self._client.send_message("/live/select_track", int(index))

    def load_plugin(self, name: str) -> None:
        """Browser-load by fuzzy name onto the context Live applies (selected track/slot).

        Resolves instruments, effects, plugins, **and** samples/drums/sounds packs."""
        log.debug("load_plugin(%r)", name)
        self._client.send_message("/live/load_plugin", str(name))

    def preview_browser_sample(
        self,
        name: str,
        track_index: int,
        clip_slot_index: int,
        duration_sec: float = 4.0,
    ) -> None:
        """Audition a factory/sample-browser hit in Session View (audio clip → fire).

        Clears the slot first; uses samples/drums/sounds/packs trees only.
        Live has no script API for headphone preview — this plays through the session clip."""
        log.debug(
            "preview_browser_sample(%r, track=%d, slot=%d, dur=%.2f)",
            name, track_index, clip_slot_index, duration_sec,
        )
        self._client.send_message(
            "/live/preview_browser_sample",
            [
                str(name),
                int(track_index),
                int(clip_slot_index),
                float(duration_sec),
            ],
        )

    def stop_browser_preview(self) -> None:
        """Stop any in-flight audition clip and cancel its auto-stop timer."""
        log.debug("stop_browser_preview()")
        self._client.send_message("/live/stop_browser_preview", [])

    def browse_browser_folder(
        self,
        root_attr: str,
        path_indices: Optional[List[int]] = None,
        timeout: float = 6.0,
    ) -> str:
        """List immediate children under ``samples`` / ``drums`` / ``sounds`` / ``packs``.

        Pass ``path_indices`` as child indices from prior listings ([] = tree root).
        """
        path_indices = path_indices or []
        self._browser_ls_event.clear()
        self._browser_ls_text = None
        payload: List[Any] = [str(root_attr).lower(), int(len(path_indices))]
        payload.extend(int(i) for i in path_indices)
        self._client.send_message("/live/browser_list", payload)
        if not self._browser_ls_event.wait(timeout):
            raise TimeoutError(
                "No /voyo/browser_ls_data within {}s — is Voyo enabled in Live?".format(timeout),
            )
        if self._browser_ls_text is None:
            raise TimeoutError("browser listing reply was empty")
        return self._browser_ls_text

    def prepare_browser_shuffle(
        self,
        root_attr: str,
        path_indices: Optional[List[int]] = None,
        timeout: float = 6.0,
    ) -> int:
        """Cache loadable samples in this folder for rapid ``shuffle_browser_preview`` stepping."""
        path_indices = path_indices or []
        self._shuffle_ready_event.clear()
        self._shuffle_ready_count = None
        payload: List[Any] = [str(root_attr).lower(), int(len(path_indices))]
        payload.extend(int(i) for i in path_indices)
        self._client.send_message("/live/browser_shuffle_prepare", payload)
        if not self._shuffle_ready_event.wait(timeout):
            raise TimeoutError(
                "No /voyo/browser_shuffle_ready within {}s".format(timeout),
            )
        if self._shuffle_ready_count is None:
            raise TimeoutError("shuffle_prepare reply missing")
        return int(self._shuffle_ready_count)

    def shuffle_browser_preview(
        self,
        delta: int,
        track_index: int,
        clip_slot_index: int,
        duration_sec: float = 2.5,
    ) -> None:
        """Step the shuffle ring prepared via :meth:`prepare_browser_shuffle` (delta ±1 typical)."""
        self._client.send_message(
            "/live/browser_shuffle_preview",
            [
                int(delta),
                int(track_index),
                int(clip_slot_index),
                float(duration_sec),
            ],
        )

    def preview_browser_child(
        self,
        root_attr: str,
        path_indices: List[int],
        child_index: int,
        track_index: int,
        clip_slot_index: int,
        duration_sec: float = 4.0,
    ) -> None:
        """Audition the row ``child_index`` from :meth:`browse_browser_folder` at ``path_indices``."""
        payload: List[Any] = [
            str(root_attr).lower(),
            int(len(path_indices)),
        ]
        payload.extend(int(i) for i in path_indices)
        payload.extend(
            [
                int(child_index),
                int(track_index),
                int(clip_slot_index),
                float(duration_sec),
            ]
        )
        self._client.send_message("/live/preview_browser_child", payload)

    def set_parameter(
        self, device_index: int, param_index: int, value: float
    ) -> None:
        """Set a device parameter on the selected track.

        `value` is expected to be 0.0-1.0 (normalized)."""
        log.debug(
            "set_parameter(dev=%d, param=%d, val=%.3f)",
            device_index,
            param_index,
            value,
        )
        self._client.send_message(
            "/live/set_parameter",
            [int(device_index), int(param_index), float(value)],
        )

    def insert_midi_note(
        self,
        track_index: int,
        clip_index: int,
        pitch: int,
        start_time: float,
        duration: float,
        velocity: float = 100.0,
    ) -> None:
        """Insert a MIDI note into `tracks[track_index].clip_slots[clip_index]`.

        If the slot is empty, Ableton creates a new MIDI clip long enough to
        hold the note. `start_time` and `duration` are in beats.
        """
        log.debug(
            "insert_midi_note(track=%d, clip=%d, pitch=%d, start=%.3f, dur=%.3f, vel=%.1f)",
            track_index,
            clip_index,
            pitch,
            start_time,
            duration,
            velocity,
        )
        self._client.send_message(
            "/live/insert_midi_note",
            [
                int(track_index),
                int(clip_index),
                int(pitch),
                float(start_time),
                float(duration),
                float(velocity),
            ],
        )

    # ------------------------------------------------------------------ Phase D outbound
    def set_metronome(self, enabled: bool) -> None:
        """Turn Live's metronome (click) on or off."""
        log.debug("set_metronome(%s)", enabled)
        # Use 1/0 instead of T/F so wire-compat stays boring across codecs.
        self._client.send_message("/live/metronome", 1 if enabled else 0)

    def get_tempo(self, timeout: float = 1.0) -> float:
        """Synchronously query Live's current BPM.

        Sends `/live/get_tempo` and blocks up to `timeout` seconds for
        `/voyo/tempo` to come back. Raises :class:`TimeoutError` if no
        reply arrives (usually means Voyo isn't selected in Live).
        """
        self._tempo_event.clear()
        self._tempo_value = None
        self._client.send_message("/live/get_tempo", [])
        if not self._tempo_event.wait(timeout):
            raise TimeoutError(
                "No /voyo/tempo reply within {}s — is Voyo enabled in Live?".format(timeout)
            )
        assert self._tempo_value is not None
        return self._tempo_value

    def find_empty_slot(self, track_index: int, timeout: float = 1.0) -> int:
        """Ask Live for the first empty clip slot on the given track.

        Returns the slot index, or -1 if the track has no empty slots.
        Raises :class:`TimeoutError` on no reply.
        """
        self._slot_event.clear()
        self._slot_value = None
        self._client.send_message("/live/find_empty_slot", int(track_index))
        if not self._slot_event.wait(timeout):
            raise TimeoutError(
                "No /voyo/empty_slot reply within {}s".format(timeout)
            )
        assert self._slot_value is not None
        reply_track, slot = self._slot_value
        if reply_track != track_index:
            # Stale reply from an earlier call; retry once.
            return self.find_empty_slot(track_index, timeout)
        return slot

    def clear_clip(self, track_index: int, slot_index: int) -> None:
        """Delete the clip in (track, slot) so the next note-insert starts fresh."""
        log.debug("clear_clip(track=%d, slot=%d)", track_index, slot_index)
        self._client.send_message(
            "/live/clear_clip", [int(track_index), int(slot_index)]
        )

    # --- Arrangement View variants ---
    def create_arrangement_clip(
        self,
        track_index: int,
        clip_start_beat: float,
        clip_length_beats: float,
        notes: Iterable[Any],
    ) -> None:
        """Create a MIDI clip in Arrangement View pre-filled with `notes`.

        `notes` may be any iterable where each element has the attributes
        ``pitch``, ``start_beat``, ``duration_beat`` and ``velocity`` (e.g.
        an ``audio_to_midi.Note``), or is a 4-tuple of
        ``(pitch, start_beat, duration_beat, velocity)``.

        The Remote Script needs the full note set up front because
        Ableton's Python API (as of Live 12.0.x) has no way to create an
        empty Arrangement clip directly. Voyo instead creates a scratch
        clip in Session View, fills it, then calls
        ``song.duplicate_clip_to_arrangement`` to copy it onto the
        timeline at ``clip_start_beat``.
        """
        args: List[Any] = [
            int(track_index),
            float(clip_start_beat),
            float(clip_length_beats),
        ]
        count = 0
        for n in notes:
            if hasattr(n, "pitch"):
                pitch = int(n.pitch)
                nstart = float(n.start_beat)
                ndur = float(n.duration_beat)
                vel = float(n.velocity)
            else:
                pitch_raw, nstart_raw, ndur_raw, vel_raw = n
                pitch = int(pitch_raw)
                nstart = float(nstart_raw)
                ndur = float(ndur_raw)
                vel = float(vel_raw)
            args.extend([pitch, nstart, ndur, vel])
            count += 1
        log.debug(
            "create_arrangement_clip(track=%d, start=%.2f, len=%.2f, notes=%d)",
            track_index, clip_start_beat, clip_length_beats, count,
        )
        self._client.send_message("/live/create_arrangement_clip", args)

    def create_empty_arrangement_clip(
        self,
        track_index: int,
        clip_start_beat: float,
        clip_length_beats: float,
    ) -> None:
        """Place an empty MIDI clip on the Arrangement timeline.

        Uses the same scratch-Session-slot → duplicate-to-arrangement trick as
        :meth:`create_arrangement_clip`, but inserts zero MIDI notes.

        ``clip_start_beat`` is the Arrangement insertion position (beat 0 =
        song start). ``clip_length_beats`` sets how long the empty clip lasts.
        """
        log.debug(
            "create_empty_arrangement_clip(track=%d, start=%.2f, len=%.2f)",
            track_index, clip_start_beat, clip_length_beats,
        )
        self._client.send_message(
            "/live/create_empty_arrangement_clip",
            [
                int(track_index),
                float(clip_start_beat),
                float(clip_length_beats),
            ],
        )

    def create_midi_track(self, timeout: float = 2.0) -> int:
        """Add a fresh MIDI track at the end of the song.

        Blocks up to `timeout` seconds for ``/voyo/track_created`` to come
        back with the new track's index. Raises :class:`TimeoutError` on
        no reply.
        """
        self._track_created_event.clear()
        self._track_created_value = None
        log.debug("create_midi_track()")
        self._client.send_message("/live/create_midi_track", [])
        if not self._track_created_event.wait(timeout):
            raise TimeoutError(
                "No /voyo/track_created reply within {}s".format(timeout)
            )
        assert self._track_created_value is not None
        return self._track_created_value

    def rename_track(self, track_index: int, name: str) -> None:
        """Set the display name of an existing track."""
        log.debug("rename_track(%d, %r)", track_index, name)
        self._client.send_message(
            "/live/rename_track", [int(track_index), str(name)]
        )

    def clear_arrangement_clip(self, track_index: int, clip_start_beat: float) -> None:
        """Delete the Arrangement-View clip at `clip_start_beat` on the
        given track (if any) — lets you start a fresh take without leftover
        notes from a previous hum.
        """
        log.debug(
            "clear_arrangement_clip(track=%d, start=%.2f)",
            track_index, clip_start_beat,
        )
        self._client.send_message(
            "/live/clear_arrangement_clip",
            [int(track_index), float(clip_start_beat)],
        )

    # ------------------------------------------------------------------ inbound
    def _on_track_name(self, _address: str, index: int, name: str) -> None:
        log.info("Track %d: %s", index, name)
        self._speaker.speak(f"Track {int(index) + 1}: {name}")
        if self.on_track_name:
            self.on_track_name(int(index), str(name))

    def _on_ok(self, _address: str, op: str) -> None:
        log.info("ok: %s", op)
        if self.on_ok:
            self.on_ok(str(op))

    def _on_error(self, _address: str, op: str, message: str) -> None:
        log.error("error: %s — %s", op, message)
        # Speak errors so blind users aren't left guessing why nothing happened.
        self._speaker.speak(f"Error: {message}")
        if self.on_error:
            self.on_error(str(op), str(message))

    def _on_tempo(self, _address: str, bpm: float) -> None:
        self._tempo_value = float(bpm)
        self._tempo_event.set()
        log.debug("tempo reply: %.2f BPM", bpm)

    def _on_empty_slot(self, _address: str, track_index: int, slot_index: int) -> None:
        self._slot_value = (int(track_index), int(slot_index))
        self._slot_event.set()
        log.debug("empty_slot reply: track=%d slot=%d", track_index, slot_index)

    def _on_track_created(self, _address: str, index: int) -> None:
        self._track_created_value = int(index)
        self._track_created_event.set()
        log.debug("track_created reply: index=%d", index)

    def _on_preview_started(self, _address: str, label: str) -> None:
        log.info("preview_started: %s", label)
        self._speaker.speak("Previewing {}".format(str(label)))

    def _on_browser_ls_data(self, _address: str, text: str) -> None:
        self._browser_ls_text = str(text)
        self._browser_ls_event.set()

    def _on_browser_shuffle_ready(self, _address: str, count: int) -> None:
        self._shuffle_ready_count = int(count)
        self._shuffle_ready_event.set()

    def _on_unknown(self, address: str, *args) -> None:
        log.warning("Unhandled OSC message: %s %r", address, args)
