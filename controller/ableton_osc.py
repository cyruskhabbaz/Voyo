"""Python client for the AbletonOSC remote script.

`AbletonOSC <https://github.com/ideoforms/AbletonOSC>`_ exposes essentially
all of Ableton Live's Python API over OSC. Its paths follow a strict
convention:

* ``/live/<object>/<verb>/<property>``
* Verbs are ``get`` / ``set`` / ``start_listen`` / ``stop_listen``,
  plus method calls like ``/live/song/start_playing``.
* Replies for getters are sent back to the same address with the value
  appended after the original args.

That regularity lets us cover the *whole* API with a small, generic
client (``call``, ``get``, ``set``, ``listen``) instead of one method per
path. Common operations also get typed convenience wrappers below for
ergonomics and so an LLM tool layer can introspect them.

Ports
-----
AbletonOSC defaults: send to **11000**, receive on **11001**.
Voyo's own bridge runs on 11010/11011 to avoid the clash, so both
remote scripts can be loaded simultaneously.
"""

from __future__ import annotations

import logging
import threading
from contextlib import contextmanager
from typing import Any, Callable, Dict, List, Optional, Tuple

from pythonosc.dispatcher import Dispatcher
from pythonosc.osc_server import ThreadingOSCUDPServer
from pythonosc.udp_client import SimpleUDPClient


log = logging.getLogger("voyo.ableton_osc")


DEFAULT_SEND_HOST = "127.0.0.1"
DEFAULT_SEND_PORT = 11000
DEFAULT_LISTEN_HOST = "127.0.0.1"
DEFAULT_LISTEN_PORT = 11001


# A response handler is invoked with the OSC reply args (already stripped
# of the leading address). Generic enough to cover both one-shot replies
# and listener pushes.
ReplyHandler = Callable[[Tuple[Any, ...]], None]


class AbletonOSCClient:
    """Talk to AbletonOSC over OSC.

    Three styles of interaction:

    * :meth:`call` — fire-and-forget OSC message (e.g. ``start_playing``).
    * :meth:`get` — synchronous request/reply with a timeout.
    * :meth:`listen` — subscribe to ``start_listen/<prop>`` push updates;
      returns a context manager that auto-unsubscribes.

    The bulk of AbletonOSC's surface — every getter/setter/listener for
    every property of every object — is covered by these three primitives
    plus the typed wrappers below.
    """

    def __init__(
        self,
        send_host: str = DEFAULT_SEND_HOST,
        send_port: int = DEFAULT_SEND_PORT,
        listen_host: str = DEFAULT_LISTEN_HOST,
        listen_port: int = DEFAULT_LISTEN_PORT,
    ) -> None:
        self._client = SimpleUDPClient(send_host, send_port)

        self._lock = threading.Lock()
        # path + arg-key -> (Event, list-of-results). Used for one-shot get().
        self._pending: Dict[Tuple[str, Tuple[Any, ...]], Tuple[threading.Event, List[Any]]] = {}
        # path + arg-key -> [callback, ...]. Used for listen() subscriptions.
        self._listeners: Dict[Tuple[str, Tuple[Any, ...]], List[ReplyHandler]] = {}

        self._dispatcher = Dispatcher()
        self._dispatcher.set_default_handler(self._on_any)

        self._server = ThreadingOSCUDPServer(
            (listen_host, listen_port), self._dispatcher
        )
        self._server_thread = threading.Thread(
            target=self._server.serve_forever,
            name="abletonosc-listener",
            daemon=True,
        )
        self._started = False

    # ------------------------------------------------------------------ lifecycle
    def start(self) -> None:
        if self._started:
            return
        self._server_thread.start()
        self._started = True
        log.info(
            "AbletonOSC listener bound to %s:%d (sending to %s:%d)",
            *self._server.server_address,
            self._client._address, self._client._port,  # private, but stable
        )

    def close(self) -> None:
        if not self._started:
            return
        self._server.shutdown()
        self._server.server_close()
        self._started = False

    def __enter__(self) -> "AbletonOSCClient":
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    # ------------------------------------------------------------------ generic API
    def call(self, path: str, *args: Any) -> None:
        """Send an OSC message with no expected reply.

        Examples:
            client.call("/live/song/start_playing")
            client.call("/live/song/create_midi_track", -1)
        """
        log.debug("call %s %r", path, args)
        self._send(path, args)

    def get(
        self,
        path: str,
        *args: Any,
        timeout: float = 1.0,
        skip_args: int = 0,
    ) -> Tuple[Any, ...]:
        """Synchronously query an AbletonOSC getter.

        ``path`` is the full OSC address (e.g. ``"/live/song/get/tempo"``).
        ``args`` are the query parameters (e.g. ``(0,)`` for track 0).
        ``skip_args`` strips that many leading values from the reply —
        AbletonOSC echoes back ``track_id`` and friends before the
        actual value, and most callers don't want them.

        Raises :class:`TimeoutError` on no reply.
        """
        key = (path, tuple(args))
        event = threading.Event()
        with self._lock:
            self._pending[key] = (event, [])
        try:
            self._send(path, args)
            if not event.wait(timeout):
                raise TimeoutError(
                    "No reply to {} {!r} within {}s — is AbletonOSC running "
                    "on the configured port?".format(path, args, timeout)
                )
            with self._lock:
                _, results = self._pending.pop(key)
        finally:
            with self._lock:
                self._pending.pop(key, None)
        reply = tuple(results)
        return reply[skip_args:]

    def set(self, path: str, *args: Any) -> None:
        """Alias for :meth:`call` — semantic sugar for setter paths."""
        self.call(path, *args)

    @contextmanager
    def listen(
        self,
        property_path: str,
        *args: Any,
        callback: ReplyHandler,
    ):
        """Subscribe to AbletonOSC's ``start_listen`` mechanism.

        ``property_path`` should be the **getter** path of the property
        you want to watch. The client transparently swaps ``/get/`` for
        ``/start_listen/`` to subscribe and ``/stop_listen/`` to unsub.

        Replies arrive at the getter path; we route them to ``callback``.

        Example:
            def on_tempo(args): print("tempo now", args[0])
            with client.listen("/live/song/get/tempo", callback=on_tempo):
                # ... do stuff ...
        """
        if "/get/" not in property_path:
            raise ValueError(
                "listen() expects a /get/... path; got {!r}".format(property_path)
            )
        start_path = property_path.replace("/get/", "/start_listen/")
        stop_path = property_path.replace("/get/", "/stop_listen/")
        key = (property_path, tuple(args))

        with self._lock:
            self._listeners.setdefault(key, []).append(callback)
            first_subscriber = len(self._listeners[key]) == 1

        if first_subscriber:
            self._send(start_path, args)
        try:
            yield
        finally:
            with self._lock:
                callbacks = self._listeners.get(key, [])
                if callback in callbacks:
                    callbacks.remove(callback)
                last_unsub = not callbacks
                if last_unsub:
                    self._listeners.pop(key, None)
            if last_unsub:
                self._send(stop_path, args)

    # ------------------------------------------------------------------ low-level
    def _send(self, path: str, args: Tuple[Any, ...]) -> None:
        if args:
            self._client.send_message(path, list(args))
        else:
            self._client.send_message(path, [])

    def _on_any(self, address: str, *raw: Any) -> None:
        """Single dispatch point. AbletonOSC echoes the request args back
        ahead of the value, so we match replies to pending get() calls
        by trying progressively shorter prefixes of the reply."""
        # 1) Listener fan-out. We need to find the matching subscription;
        #    listeners are keyed by `(path, query_args)` where query_args
        #    is the prefix that AbletonOSC echoes back. Try the longest
        #    matching prefix first (e.g. for /live/track/get/volume the
        #    reply is `track_id, value` — match key `(path, (track_id,))`).
        for n_prefix in range(len(raw), -1, -1):
            key = (address, tuple(raw[:n_prefix]))
            with self._lock:
                callbacks = list(self._listeners.get(key, []))
                pending = self._pending.get(key)
            if callbacks:
                value = tuple(raw)
                for cb in callbacks:
                    try:
                        cb(value)
                    except Exception:  # never let user code kill the server
                        log.exception("listener callback raised for %s", address)
            if pending is not None:
                event, sink = pending
                sink.extend(raw)
                event.set()
                return
            if callbacks:
                return
        log.debug("Unhandled OSC reply: %s %r", address, raw)


# ---------------------------------------------------------------------------
# Typed convenience wrappers
#
# These cover the operations an agent / user is most likely to want as
# first-class verbs. They are intentionally a thin slice — anything else
# can be reached via .call() / .get() / .set() / .listen() above.
# ---------------------------------------------------------------------------


class AbletonOSC:
    """High-level facade over :class:`AbletonOSCClient`.

    Each method is a one-liner that delegates to the generic client.
    The point of this class is:

    1. **Discoverability** — IDE autocomplete + docstrings for the common
       50 ops, instead of memorizing OSC paths.
    2. **Tool generation** — when we wire up the LLM agent, this class is
       introspected (via ``inspect``) to auto-emit JSON tool schemas.
    """

    def __init__(self, client: Optional[AbletonOSCClient] = None) -> None:
        self.client = client if client is not None else AbletonOSCClient()
        self._owns_client = client is None

    def start(self) -> "AbletonOSC":
        if self._owns_client:
            self.client.start()
        return self

    def close(self) -> None:
        if self._owns_client:
            self.client.close()

    def __enter__(self) -> "AbletonOSC":
        return self.start()

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    # ---------------------------------------------------- application
    def ping(self, timeout: float = 1.0) -> bool:
        """Returns True if AbletonOSC is responsive."""
        try:
            self.client.get("/live/test", timeout=timeout)
            return True
        except TimeoutError:
            return False

    def version(self) -> Tuple[int, int]:
        """Live's major.minor version."""
        major, minor = self.client.get("/live/application/get/version")
        return int(major), int(minor)

    def show_message(self, message: str) -> None:
        """Show a message in Live's status bar."""
        self.client.call("/live/api/show_message", message)

    # ---------------------------------------------------- transport
    def play(self) -> None:
        self.client.call("/live/song/start_playing")

    def stop(self) -> None:
        self.client.call("/live/song/stop_playing")

    def continue_playing(self) -> None:
        self.client.call("/live/song/continue_playing")

    def stop_all_clips(self) -> None:
        self.client.call("/live/song/stop_all_clips")

    def jump_by(self, beats: float) -> None:
        self.client.call("/live/song/jump_by", float(beats))

    def jump_to_next_cue(self) -> None:
        self.client.call("/live/song/jump_to_next_cue")

    def jump_to_prev_cue(self) -> None:
        self.client.call("/live/song/jump_to_prev_cue")

    def tap_tempo(self) -> None:
        self.client.call("/live/song/tap_tempo")

    def undo(self) -> None:
        self.client.call("/live/song/undo")

    def redo(self) -> None:
        self.client.call("/live/song/redo")

    def is_playing(self) -> bool:
        return bool(self.client.get("/live/song/get/is_playing")[0])

    # ---------------------------------------------------- song-level
    def get_tempo(self) -> float:
        return float(self.client.get("/live/song/get/tempo")[0])

    def set_tempo(self, bpm: float) -> None:
        self.client.set("/live/song/set/tempo", float(bpm))

    def get_metronome(self) -> bool:
        return bool(self.client.get("/live/song/get/metronome")[0])

    def set_metronome(self, on: bool) -> None:
        self.client.set("/live/song/set/metronome", 1 if on else 0)

    def get_current_song_time(self) -> float:
        return float(self.client.get("/live/song/get/current_song_time")[0])

    def set_current_song_time(self, beats: float) -> None:
        self.client.set("/live/song/set/current_song_time", float(beats))

    def get_song_length(self) -> float:
        return float(self.client.get("/live/song/get/song_length")[0])

    def num_tracks(self) -> int:
        return int(self.client.get("/live/song/get/num_tracks")[0])

    def num_scenes(self) -> int:
        return int(self.client.get("/live/song/get/num_scenes")[0])

    def track_names(self) -> List[str]:
        return list(self.client.get("/live/song/get/track_names"))

    def create_audio_track(self, index: int = -1) -> None:
        self.client.call("/live/song/create_audio_track", int(index))

    def create_midi_track(self, index: int = -1) -> None:
        self.client.call("/live/song/create_midi_track", int(index))

    def create_return_track(self) -> None:
        self.client.call("/live/song/create_return_track")

    def create_scene(self, index: int = -1) -> None:
        self.client.call("/live/song/create_scene", int(index))

    def delete_track(self, index: int) -> None:
        self.client.call("/live/song/delete_track", int(index))

    def delete_scene(self, index: int) -> None:
        self.client.call("/live/song/delete_scene", int(index))

    def duplicate_track(self, index: int) -> None:
        self.client.call("/live/song/duplicate_track", int(index))

    def duplicate_scene(self, index: int) -> None:
        self.client.call("/live/song/duplicate_scene", int(index))

    def capture_midi(self) -> None:
        """Mimics Live's "Capture MIDI" button (great after a happy accident)."""
        self.client.call("/live/song/capture_midi")

    # ---------------------------------------------------- track props
    def track_name(self, index: int) -> str:
        return str(self.client.get("/live/track/get/name", int(index), skip_args=1)[0])

    def set_track_name(self, index: int, name: str) -> None:
        self.client.set("/live/track/set/name", int(index), str(name))

    def get_track_volume(self, index: int) -> float:
        """Track volume in Live's 0.0-1.0 unit (0.85 ≈ 0 dB)."""
        return float(self.client.get("/live/track/get/volume", int(index), skip_args=1)[0])

    def set_track_volume(self, index: int, value: float) -> None:
        self.client.set("/live/track/set/volume", int(index), float(value))

    def get_track_panning(self, index: int) -> float:
        return float(self.client.get("/live/track/get/panning", int(index), skip_args=1)[0])

    def set_track_panning(self, index: int, value: float) -> None:
        """-1.0 (full left) to 1.0 (full right)."""
        self.client.set("/live/track/set/panning", int(index), float(value))

    def get_track_mute(self, index: int) -> bool:
        return bool(self.client.get("/live/track/get/mute", int(index), skip_args=1)[0])

    def set_track_mute(self, index: int, on: bool) -> None:
        self.client.set("/live/track/set/mute", int(index), 1 if on else 0)

    def get_track_solo(self, index: int) -> bool:
        return bool(self.client.get("/live/track/get/solo", int(index), skip_args=1)[0])

    def set_track_solo(self, index: int, on: bool) -> None:
        self.client.set("/live/track/set/solo", int(index), 1 if on else 0)

    def get_track_arm(self, index: int) -> bool:
        return bool(self.client.get("/live/track/get/arm", int(index), skip_args=1)[0])

    def set_track_arm(self, index: int, on: bool) -> None:
        self.client.set("/live/track/set/arm", int(index), 1 if on else 0)

    def get_track_send(self, track_index: int, send_index: int) -> float:
        reply = self.client.get(
            "/live/track/get/send", int(track_index), int(send_index), skip_args=2,
        )
        return float(reply[0])

    def set_track_send(self, track_index: int, send_index: int, value: float) -> None:
        self.client.set(
            "/live/track/set/send",
            int(track_index), int(send_index), float(value),
        )

    def stop_all_clips_on_track(self, track_index: int) -> None:
        self.client.call("/live/track/stop_all_clips", int(track_index))

    # ---------------------------------------------------- clips
    def fire_clip(self, track_index: int, clip_index: int) -> None:
        self.client.call("/live/clip/fire", int(track_index), int(clip_index))

    def stop_clip(self, track_index: int, clip_index: int) -> None:
        self.client.call("/live/clip/stop", int(track_index), int(clip_index))

    def fire_clip_slot(self, track_index: int, clip_index: int) -> None:
        """Fire the slot itself (also triggers stop button if slot is empty)."""
        self.client.call("/live/clip_slot/fire", int(track_index), int(clip_index))

    def slot_has_clip(self, track_index: int, clip_index: int) -> bool:
        reply = self.client.get(
            "/live/clip_slot/get/has_clip", int(track_index), int(clip_index), skip_args=2,
        )
        return bool(reply[0])

    def create_clip(self, track_index: int, clip_index: int, length_beats: float) -> None:
        self.client.call(
            "/live/clip_slot/create_clip",
            int(track_index), int(clip_index), float(length_beats),
        )

    def delete_clip(self, track_index: int, clip_index: int) -> None:
        self.client.call(
            "/live/clip_slot/delete_clip", int(track_index), int(clip_index)
        )

    def add_notes(
        self,
        track_index: int,
        clip_index: int,
        notes: List[Tuple[int, float, float, int, bool]],
    ) -> None:
        """Add MIDI notes to a clip. Each note: (pitch, start_beat, duration_beat, velocity, mute)."""
        flat: List[Any] = [int(track_index), int(clip_index)]
        for pitch, start, dur, vel, mute in notes:
            flat += [int(pitch), float(start), float(dur), int(vel), 1 if mute else 0]
        self.client.call("/live/clip/add/notes", *flat)

    def remove_all_notes(self, track_index: int, clip_index: int) -> None:
        self.client.call("/live/clip/remove/notes", int(track_index), int(clip_index))

    def get_clip_name(self, track_index: int, clip_index: int) -> str:
        reply = self.client.get(
            "/live/clip/get/name", int(track_index), int(clip_index), skip_args=2,
        )
        return str(reply[0])

    def set_clip_name(self, track_index: int, clip_index: int, name: str) -> None:
        self.client.set(
            "/live/clip/set/name", int(track_index), int(clip_index), str(name)
        )

    # ---------------------------------------------------- view
    def selected_track(self) -> int:
        return int(self.client.get("/live/view/get/selected_track")[0])

    def select_track(self, index: int) -> None:
        self.client.set("/live/view/set/selected_track", int(index))

    def selected_scene(self) -> int:
        return int(self.client.get("/live/view/get/selected_scene")[0])

    def select_scene(self, index: int) -> None:
        self.client.set("/live/view/set/selected_scene", int(index))

    def select_clip(self, track_index: int, scene_index: int) -> None:
        self.client.set(
            "/live/view/set/selected_clip", int(track_index), int(scene_index)
        )

    def select_device(self, track_index: int, device_index: int) -> None:
        self.client.set(
            "/live/view/set/selected_device", int(track_index), int(device_index)
        )

    # ---------------------------------------------------- devices
    def num_devices(self, track_index: int) -> int:
        reply = self.client.get(
            "/live/track/get/num_devices", int(track_index), skip_args=1,
        )
        return int(reply[0])

    def device_names(self, track_index: int) -> List[str]:
        reply = self.client.get(
            "/live/track/get/devices/name", int(track_index), skip_args=1,
        )
        return [str(x) for x in reply]

    def device_num_parameters(
        self, track_index: int, device_index: int,
    ) -> int:
        """Return how many automatable parameters the device exposes."""
        reply = self.client.get(
            "/live/device/get/num_parameters",
            int(track_index), int(device_index), skip_args=2,
        )
        return int(reply[0])

    def device_parameter_names(
        self, track_index: int, device_index: int,
    ) -> List[str]:
        """Parameter display names in index order (use with device_set_parameter)."""
        reply = self.client.get(
            "/live/device/get/parameters/name",
            int(track_index), int(device_index), skip_args=2, timeout=10.0,
        )
        return [str(x) for x in reply]

    def device_parameter_index(
        self, track_index: int, device_index: int, name_substring: str,
    ) -> int:
        """Resolve ``param_index`` for ``device_get/set_parameter`` from a name fragment.

        Matches **exact** parameter names first (case-insensitive), then a **unique**
        substring match. LLMs miscount long ``device_parameter_names`` lists — always
        use this instead of guessing indices.

        Also accepts spelling variants without spaces/slashes (e.g. ``dry wet`` → Dry/Wet).
        """

        def _compact(s: str) -> str:
            return "".join(ch.lower() for ch in s if ch.isalnum())

        names = self.device_parameter_names(track_index, device_index)
        raw = name_substring.strip()
        if not raw:
            raise ValueError("name_substring must be non-empty")
        needle = raw.lower()

        exact = [i for i, n in enumerate(names) if n.lower() == needle]
        if len(exact) == 1:
            return exact[0]

        substr = [i for i, n in enumerate(names) if needle in n.lower()]
        if len(substr) == 1:
            return substr[0]

        cn = _compact(raw)
        if cn:
            compact_eq = [i for i, n in enumerate(names) if _compact(n) == cn]
            if len(compact_eq) == 1:
                return compact_eq[0]
            compact_sub = [i for i, n in enumerate(names) if cn in _compact(n)]
            if len(compact_sub) == 1:
                return compact_sub[0]

        if not substr:
            preview = ", ".join(names[:12])
            raise ValueError(
                "No parameter matching {!r} (showing first 12): {}".format(
                    name_substring, preview,
                )
            )

        pairs = ", ".join("{}:{!r}".format(i, names[i]) for i in substr[:15])
        raise ValueError(
            "Ambiguous {!r} — {} matches: {}".format(
                name_substring, len(substr), pairs,
            )
        )

    def device_get_parameter_value(
        self, track_index: int, device_index: int, param_index: int,
    ) -> float:
        reply = self.client.get(
            "/live/device/get/parameter/value",
            int(track_index), int(device_index), int(param_index), skip_args=3,
        )
        return float(reply[0])

    def device_get_parameter_value_string(
        self, track_index: int, device_index: int, param_index: int,
    ) -> str:
        """Human-readable parameter value (often preset names for Program/Preset params)."""
        reply = self.client.get(
            "/live/device/get/parameter/value_string",
            int(track_index), int(device_index), int(param_index), skip_args=3,
        )
        return str(reply[0])

    def device_set_parameter(
        self, track_index: int, device_index: int, param_index: int, value: float,
    ) -> None:
        """Set one device parameter (normalized 0–1 unless the plugin uses other scaling).

        Quantized preset/program params accept stepped values within 0–1."""
        self.client.set(
            "/live/device/set/parameter/value",
            int(track_index), int(device_index), int(param_index), float(value),
        )


__all__ = ["AbletonOSCClient", "AbletonOSC"]
