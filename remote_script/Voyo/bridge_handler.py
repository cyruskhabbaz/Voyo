"""Voyo — Ableton side of the OSC bridge.

Runs inside Live 12's bundled Python 3.11. Live's Python environment is
sandboxed (no pip), so this module uses only the standard library plus
Live's own API. A tiny OSC 1.0 codec is implemented at the top of the
file.

Threading model
---------------
Live's API is **not** thread-safe: anything touching `song.tracks`,
`browser`, `clip_slots`, etc. must run on Live's main thread. We receive
OSC datagrams on a background thread, decode them, then push callables
onto a thread-safe queue. Live calls `update_display()` every ~100 ms
on its main thread, and that's where we drain the queue.
"""

from __future__ import annotations

import logging
import queue
import socket
import struct
import threading
import traceback
from typing import Any, Callable, List, Optional, Tuple

import Live

logger = logging.getLogger("Voyo")

LISTEN_HOST = "127.0.0.1"
LISTEN_PORT = 11010
REPLY_HOST = "127.0.0.1"
REPLY_PORT = 11011


# ---------------------------------------------------------------------------
# Minimal OSC 1.0 codec (stdlib only — no python-osc inside Live's sandbox)
# ---------------------------------------------------------------------------

def _pad4(n: int) -> int:
    return (4 - (n % 4)) % 4


def _write_string(s: str) -> bytes:
    b = s.encode("utf-8") + b"\x00"
    return b + b"\x00" * _pad4(len(b))


def _read_string(buf: bytes, offset: int) -> Tuple[str, int]:
    end = buf.index(b"\x00", offset)
    s = buf[offset:end].decode("utf-8")
    consumed = end - offset + 1
    return s, offset + consumed + _pad4(consumed)


def parse_message(packet: bytes) -> Tuple[str, List[Any]]:
    """Parse a single OSC message. Bundles are not supported (we don't use them)."""
    address, off = _read_string(packet, 0)
    tags, off = _read_string(packet, off)
    if not tags.startswith(","):
        raise ValueError("Malformed OSC message: type-tag string must start with ','")

    args: List[Any] = []
    for tag in tags[1:]:
        if tag == "i":
            (val,) = struct.unpack_from(">i", packet, off)
            args.append(val)
            off += 4
        elif tag == "f":
            (val,) = struct.unpack_from(">f", packet, off)
            args.append(val)
            off += 4
        elif tag == "s":
            val, off = _read_string(packet, off)
            args.append(val)
        elif tag == "T":
            args.append(True)
        elif tag == "F":
            args.append(False)
        else:
            raise ValueError("Unsupported OSC type tag: " + tag)
    return address, args


def build_message(address: str, *args: Any) -> bytes:
    tags = ","
    body = b""
    for a in args:
        # bool must be checked before int (bool is a subclass of int).
        if isinstance(a, bool):
            tags += "T" if a else "F"
        elif isinstance(a, int):
            tags += "i"
            body += struct.pack(">i", a)
        elif isinstance(a, float):
            tags += "f"
            body += struct.pack(">f", a)
        elif isinstance(a, str):
            tags += "s"
            body += _write_string(a)
        else:
            raise ValueError("Unsupported OSC arg type: " + type(a).__name__)
    return _write_string(address) + _write_string(tags) + body


# ---------------------------------------------------------------------------
# Background UDP server
# ---------------------------------------------------------------------------

class _OscServer(threading.Thread):
    """UDP receive loop. Hands decoded (address, args) tuples to a callback."""

    def __init__(
        self,
        host: str,
        port: int,
        on_message: Callable[[str, List[Any]], None],
    ) -> None:
        super().__init__(name="voyo-osc-server", daemon=True)
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.settimeout(0.5)
        self._sock.bind((host, port))
        self._on_message = on_message
        self._running = True

    def run(self) -> None:
        while self._running:
            try:
                data, _addr = self._sock.recvfrom(8192)
            except socket.timeout:
                continue
            except OSError:
                break
            if not data or data.startswith(b"#bundle"):
                # We don't emit bundles, so we don't need to parse them either.
                continue
            try:
                address, args = parse_message(data)
            except Exception:
                logger.error("OSC parse failed:\n%s", traceback.format_exc())
                continue
            try:
                self._on_message(address, args)
            except Exception:
                logger.error("OSC dispatch failed:\n%s", traceback.format_exc())

    def stop(self) -> None:
        self._running = False
        try:
            self._sock.close()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Remote Script
# ---------------------------------------------------------------------------

class BridgeHandler:
    """Ableton-side OSC bridge. Live instantiates this once via
    `create_instance(c_instance)` from the package `__init__.py`.
    """

    def __init__(self, c_instance: Any) -> None:
        self._c_instance = c_instance

        # Reply socket — used to send feedback back to the controller.
        self._reply_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

        # Main-thread task queue, drained in update_display().
        self._tasks: "queue.Queue[Callable[[], None]]" = queue.Queue()

        # Receive loop.
        self._server = _OscServer(
            LISTEN_HOST, LISTEN_PORT, self._enqueue_from_osc
        )
        self._server.start()

        # Sample audition: load into Session slot + fire; Timer queues stop on main thread.
        self._preview_stop_timer: Optional[threading.Timer] = None
        self._preview_slot: Optional[Tuple[int, int]] = None
        self._preview_generation = 0

        # Producer shuffle within one folder: (browse_child_index, BrowserItem) pairs.
        self._shuffle_entries: List[Tuple[int, Any]] = []
        self._shuffle_cursor = -1

        self._show(
            "Voyo: OSC bridge ready on {}:{}".format(LISTEN_HOST, LISTEN_PORT)
        )
        logger.info("Voyo bridge started (recv %d, reply %d)", LISTEN_PORT, REPLY_PORT)

    # ------------------------------------------------------------------ Live lifecycle
    def disconnect(self) -> None:
        """Called by Live when the Remote Script is unloaded."""
        logger.info("Voyo bridge shutting down")
        self._cancel_preview_timer()
        self._server.stop()
        try:
            self._reply_sock.close()
        except Exception:
            pass

    def connect_script_instances(self, instances) -> None:
        pass

    def can_lock_to_devices(self) -> bool:
        return False

    def suggest_input_port(self) -> str:
        return ""

    def suggest_output_port(self) -> str:
        return ""

    def suggest_map_mode(self, cc_no: int, channel: int) -> int:
        return Live.MidiMap.MapMode.absolute

    def request_rebuild_midi_map(self) -> None:
        pass

    def build_midi_map(self, midi_map_handle: int) -> None:
        pass

    def refresh_state(self) -> None:
        pass

    def receive_midi(self, midi_bytes) -> None:
        pass

    def update_display(self) -> None:
        """Drain queued tasks on Live's main thread."""
        # Process everything currently queued; bail out fast if empty.
        while True:
            try:
                task = self._tasks.get_nowait()
            except queue.Empty:
                return
            try:
                task()
            except Exception:
                logger.error("Main-thread task failed:\n%s", traceback.format_exc())

    # ------------------------------------------------------------------ plumbing
    def _enqueue_from_osc(self, address: str, args: List[Any]) -> None:
        """Called on the OSC thread. Marshals work onto Live's main thread."""
        self._tasks.put(lambda: self._dispatch(address, args))

    def _dispatch(self, address: str, args: List[Any]) -> None:
        """Routes an OSC message to the matching handler. Main thread only."""
        handler = {
            "/live/select_track": self._handle_select_track,
            "/live/load_plugin": self._handle_load_plugin,
            "/live/set_parameter": self._handle_set_parameter,
            "/live/insert_midi_note": self._handle_insert_midi_note,
            "/live/get_tempo": self._handle_get_tempo,
            "/live/metronome": self._handle_metronome,
            "/live/find_empty_slot": self._handle_find_empty_slot,
            "/live/clear_clip": self._handle_clear_clip,
            "/live/create_arrangement_clip": self._handle_create_arrangement_clip,
            "/live/create_empty_arrangement_clip": self._handle_create_empty_arrangement_clip,
            "/live/clear_arrangement_clip": self._handle_clear_arrangement_clip,
            "/live/create_midi_track": self._handle_create_midi_track,
            "/live/rename_track": self._handle_rename_track,
            "/live/preview_browser_sample": self._handle_preview_browser_sample,
            "/live/stop_browser_preview": self._handle_stop_browser_preview,
            "/live/browser_list": self._handle_browser_list,
            "/live/browser_shuffle_prepare": self._handle_browser_shuffle_prepare,
            "/live/browser_shuffle_preview": self._handle_browser_shuffle_preview,
            "/live/preview_browser_child": self._handle_preview_browser_child,
        }.get(address)
        if handler is None:
            self._send_error(address, "unknown address")
            return
        try:
            handler(args)
        except Exception as e:
            logger.error(
                "Handler for %s failed:\n%s", address, traceback.format_exc()
            )
            self._send_error(address, str(e))

    def _send(self, address: str, *args: Any) -> None:
        try:
            packet = build_message(address, *args)
            self._reply_sock.sendto(packet, (REPLY_HOST, REPLY_PORT))
        except Exception:
            logger.error("Failed to send %s: %s", address, traceback.format_exc())

    def _send_error(self, op: str, message: str) -> None:
        self._show("Voyo error: " + message)
        self._send("/voyo/error", op, message)

    def _send_ok(self, op: str) -> None:
        self._send("/voyo/ok", op)

    def _show(self, text: str) -> None:
        try:
            self._c_instance.show_message(text)
        except Exception:
            logger.info("%s", text)

    def _cancel_preview_timer(self) -> None:
        if self._preview_stop_timer is not None:
            self._preview_stop_timer.cancel()
            self._preview_stop_timer = None

    def _clip_slot_stop(self, cs: Any) -> None:
        """Best-effort stop playback for a Session clip slot."""
        sp = getattr(cs, "stop_playing", None)
        if callable(sp):
            try:
                sp()
                return
            except Exception:
                pass
        st = getattr(cs, "stop", None)
        if callable(st):
            try:
                st()
            except Exception:
                pass

    def _silence_last_preview_slot(self) -> None:
        self._cancel_preview_timer()
        if self._preview_slot is None:
            return
        ti, si = self._preview_slot
        try:
            song = self._song()
            self._clip_slot_stop(song.tracks[ti].clip_slots[si])
        except Exception:
            pass

    def _schedule_preview_autostop(self, track_index: int, slot_index: int, delay_s: float) -> None:
        self._preview_generation += 1
        gen = self._preview_generation

        def _timer_fire() -> None:
            self._tasks.put(
                lambda g=gen, ti=track_index, si=slot_index: self._stop_preview_if_current(
                    g, ti, si,
                )
            )

        self._preview_stop_timer = threading.Timer(delay_s, _timer_fire)
        self._preview_stop_timer.daemon = True
        self._preview_stop_timer.start()

    def _stop_preview_if_current(self, generation: int, track_index: int, slot_index: int) -> None:
        if generation != self._preview_generation:
            return
        self._preview_stop_timer = None
        try:
            song = self._song()
            cs = song.tracks[track_index].clip_slots[slot_index]
            self._clip_slot_stop(cs)
        except Exception:
            pass

    def _audition_browser_item(
        self,
        browser: Any,
        match: Any,
        label: str,
        track_index: int,
        slot_index: int,
        duration: float,
        op: str,
    ) -> bool:
        """Load ``match`` into Session slot, verify audio clip, fire, schedule stop."""
        song = self._song()
        if not (0 <= track_index < len(song.tracks)):
            self._send_error(op, "track_index out of range")
            return False
        track = song.tracks[track_index]
        if not (0 <= slot_index < len(track.clip_slots)):
            self._send_error(op, "clip_slot_index out of range")
            return False

        self._silence_last_preview_slot()

        song.view.selected_track = track
        song.view.selected_scene = song.scenes[slot_index]

        cs = track.clip_slots[slot_index]
        try:
            if cs.has_clip:
                cs.delete_clip()
        except Exception as e:
            self._send_error(op, "clear slot failed: {}".format(e))
            return False

        try:
            browser.load_item(match)
        except Exception as e:
            self._send_error(op, "Live refused load: {}".format(e))
            return False

        if not cs.has_clip:
            self._send_error(op, "load produced no clip")
            return False

        clip = cs.clip
        if not bool(getattr(clip, "is_audio_clip", False)):
            try:
                cs.delete_clip()
            except Exception:
                pass
            self._send_error(
                op,
                "not an audio clip — pick another row or open a deeper folder",
            )
            return False

        try:
            clip.fire()
        except Exception as e:
            self._send_error(op, "fire failed: {}".format(e))
            try:
                cs.delete_clip()
            except Exception:
                pass
            return False

        self._preview_slot = (track_index, slot_index)
        self._schedule_preview_autostop(track_index, slot_index, duration)
        self._send("/voyo/preview_started", str(label))
        self._send_ok(op)
        return True

    # ------------------------------------------------------------------ handlers
    def _song(self) -> Any:
        return self._c_instance.song()

    def _handle_select_track(self, args: List[Any]) -> None:
        (index,) = args
        song = self._song()
        if not (0 <= index < len(song.tracks)):
            self._send_error("/live/select_track", "index out of range")
            return
        track = song.tracks[index]
        song.view.selected_track = track
        self._show("Track {}: {}".format(index + 1, track.name))
        # Feedback so the controller can speak the track name.
        self._send("/voyo/track_name", int(index), str(track.name))

    def _handle_load_plugin(self, args: List[Any]) -> None:
        (name,) = args
        app = Live.Application.get_application()
        browser = app.browser
        roots = _browser_roots_all(browser)

        target_lower = name.lower()
        match = _find_browser_item(roots, target_lower)
        if match is None:
            self._send_error("/live/load_plugin", "no match for '{}'".format(name))
            return

        try:
            browser.load_item(match)
        except Exception as e:
            self._send_error("/live/load_plugin", "Live refused: {}".format(e))
            return

        self._show("Loaded: {}".format(match.name))
        self._send_ok("/live/load_plugin")

    def _handle_preview_browser_sample(self, args: List[Any]) -> None:
        """Load a matching browser sample into Session `(track, slot)`, fire, auto-stop.

        Live does not expose the Browser headphone-preview API to scripts; this uses the
        same audible path as triggering a Session clip (short audition window).
        """
        if len(args) < 3:
            self._send_error(
                "/live/preview_browser_sample",
                "need name (string), track_index (int), clip_slot_index (int) [, duration_sec (float)]",
            )
            return
        query = str(args[0])
        track_index = int(args[1])
        slot_index = int(args[2])
        duration = float(args[3]) if len(args) > 3 else 4.0
        duration = max(0.5, min(60.0, duration))

        app = Live.Application.get_application()
        browser = app.browser
        roots = _browser_roots_samples(browser)
        target_lower = query.lower()
        match = _find_browser_item(roots, target_lower)
        if match is None:
            self._send_error(
                "/live/preview_browser_sample",
                "no sample match for '{}' (samples/drums/sounds/packs only)".format(query),
            )
            return

        label = getattr(match, "name", None) or query
        self._audition_browser_item(
            browser, match, label, track_index, slot_index, duration,
            "/live/preview_browser_sample",
        )

    def _handle_browser_list(self, args: List[Any]) -> None:
        """Reply with tab-separated rows: child_index<TAB>name<TAB>folder<TAB>loadable."""
        try:
            root_attr, path_indices = _parse_root_path(args)
        except ValueError as e:
            self._send_error("/live/browser_list", str(e))
            return

        app = Live.Application.get_application()
        browser = app.browser
        node, msg = _resolve_browser_folder(browser, root_attr, path_indices)
        if node is None:
            self._send_error("/live/browser_list", msg or "bad path")
            return

        text = _browser_folder_listing_text(node)
        self._send("/voyo/browser_ls_data", text)

    def _handle_browser_shuffle_prepare(self, args: List[Any]) -> None:
        """Cache ordered loadable rows (with browse indices) for shuffle_preview."""
        try:
            root_attr, path_indices = _parse_root_path(args)
        except ValueError as e:
            self._send_error("/live/browser_shuffle_prepare", str(e))
            return

        app = Live.Application.get_application()
        browser = app.browser
        node, msg = _resolve_browser_folder(browser, root_attr, path_indices)
        if node is None:
            self._send_error("/live/browser_shuffle_prepare", msg or "bad path")
            return

        children = getattr(node, "children", None)
        if not children:
            self._send_error("/live/browser_shuffle_prepare", "folder has no children")
            return

        entries: List[Tuple[int, Any]] = []
        for i, ch in enumerate(children):
            try:
                if bool(getattr(ch, "is_loadable", False)):
                    entries.append((i, ch))
            except Exception:
                continue

        if not entries:
            self._send_error(
                "/live/browser_shuffle_prepare",
                "no loadable samples here — open a subfolder",
            )
            return

        self._shuffle_entries = entries
        self._shuffle_cursor = -1
        self._send("/voyo/browser_shuffle_ready", int(len(entries)))

    def _handle_browser_shuffle_preview(self, args: List[Any]) -> None:
        """delta (+/-1 typical): step ring around shuffle_prepare entries and audition."""
        if len(args) < 4:
            self._send_error(
                "/live/browser_shuffle_preview",
                "need delta (int), track_index, clip_slot_index, duration_sec (float)",
            )
            return
        delta = int(args[0])
        track_index = int(args[1])
        slot_index = int(args[2])
        duration = float(args[3])
        duration = max(0.5, min(60.0, duration))

        if not self._shuffle_entries:
            self._send_error(
                "/live/browser_shuffle_preview",
                "call browser_shuffle_prepare first",
            )
            return

        n = len(self._shuffle_entries)
        self._shuffle_cursor = (self._shuffle_cursor + delta) % n
        browse_row, match = self._shuffle_entries[self._shuffle_cursor]

        app = Live.Application.get_application()
        browser = app.browser
        name = getattr(match, "name", "") or "sample"
        label = "{} {}/{}, row {}".format(
            name,
            self._shuffle_cursor + 1,
            n,
            browse_row,
        )
        self._audition_browser_item(
            browser,
            match,
            label,
            track_index,
            slot_index,
            duration,
            "/live/browser_shuffle_preview",
        )

    def _handle_preview_browser_child(self, args: List[Any]) -> None:
        """Audition exact child_index under folder path (matches browse_browser_folder rows)."""
        if len(args) < 6:
            self._send_error(
                "/live/preview_browser_child",
                "need root, path_len, [...path], child_idx, track, slot, duration",
            )
            return
        root_attr = str(args[0])
        path_len = int(args[1])
        need = 2 + path_len + 4
        if len(args) < need:
            self._send_error("/live/preview_browser_child", "missing path indices or tail args")
            return
        path_indices = [int(args[2 + i]) for i in range(path_len)]
        child_idx = int(args[2 + path_len])
        track_index = int(args[3 + path_len])
        slot_index = int(args[4 + path_len])
        duration = float(args[5 + path_len])
        duration = max(0.5, min(60.0, duration))

        app = Live.Application.get_application()
        browser = app.browser
        node, msg = _resolve_browser_folder(browser, root_attr, path_indices)
        if node is None:
            self._send_error("/live/preview_browser_child", msg or "bad path")
            return

        children = getattr(node, "children", None)
        if not children or not (0 <= child_idx < len(children)):
            self._send_error("/live/preview_browser_child", "child_idx out of range")
            return

        match = children[child_idx]
        label = getattr(match, "name", "") or "row {}".format(child_idx)
        self._audition_browser_item(
            browser,
            match,
            label,
            track_index,
            slot_index,
            duration,
            "/live/preview_browser_child",
        )

    def _handle_stop_browser_preview(self, args: List[Any]) -> None:
        self._cancel_preview_timer()
        if self._preview_slot is not None:
            ti, si = self._preview_slot
            try:
                song = self._song()
                self._clip_slot_stop(song.tracks[ti].clip_slots[si])
            except Exception:
                pass
            self._preview_slot = None
        self._send_ok("/live/stop_browser_preview")

    def _handle_set_parameter(self, args: List[Any]) -> None:
        device_index, param_index, value = args
        song = self._song()
        track = song.view.selected_track
        if track is None:
            self._send_error("/live/set_parameter", "no selected track")
            return
        if not (0 <= device_index < len(track.devices)):
            self._send_error("/live/set_parameter", "device_index out of range")
            return
        device = track.devices[device_index]
        if not (0 <= param_index < len(device.parameters)):
            self._send_error("/live/set_parameter", "param_index out of range")
            return
        param = device.parameters[param_index]
        # Controller sends a normalized 0.0-1.0; map it to the param's real range.
        clamped = max(0.0, min(1.0, float(value)))
        target = param.min + clamped * (param.max - param.min)
        if not param.is_enabled:
            self._send_error("/live/set_parameter", "param not enabled")
            return
        param.value = target
        self._send_ok("/live/set_parameter")

    def _handle_insert_midi_note(self, args: List[Any]) -> None:
        track_index, clip_index, pitch, start_time, duration, velocity = args
        song = self._song()
        if not (0 <= track_index < len(song.tracks)):
            self._send_error("/live/insert_midi_note", "track_index out of range")
            return
        track = song.tracks[track_index]
        if not track.has_midi_input:
            self._send_error("/live/insert_midi_note", "not a MIDI track")
            return
        if not (0 <= clip_index < len(track.clip_slots)):
            self._send_error("/live/insert_midi_note", "clip_index out of range")
            return
        slot = track.clip_slots[clip_index]
        if not slot.has_clip:
            # Round up to whole beats so the clip is at least 1 bar long.
            length = max(4.0, float(start_time) + float(duration))
            slot.create_clip(length)
        clip = slot.clip
        if not clip.is_midi_clip:
            self._send_error("/live/insert_midi_note", "clip is not MIDI")
            return

        # Live 12 requires a real Live.Clip.MidiNoteSpecification — a plain
        # dict raises "No registered converter was able to produce a C++
        # rvalue of type NPythonClip::TNoteSpecification". Older Live
        # versions (pre-11) only have set_notes with tuples; handle both.
        MidiNoteSpecification = getattr(Live.Clip, "MidiNoteSpecification", None)
        if MidiNoteSpecification is not None and hasattr(clip, "add_new_notes"):
            spec = MidiNoteSpecification(
                pitch=int(pitch),
                start_time=float(start_time),
                duration=float(duration),
                velocity=float(velocity),
                mute=False,
            )
            clip.add_new_notes((spec,))
        else:
            # Fallback for very old Live: set_notes replaces the whole clip.
            clip.set_notes(
                ((int(pitch), float(start_time), float(duration), int(velocity), False),)
            )
        self._send_ok("/live/insert_midi_note")

    # ------------------------------------------------------------------ Phase D handlers
    def _handle_get_tempo(self, args: List[Any]) -> None:
        """Query Live's current tempo. Reply on /voyo/tempo."""
        bpm = float(self._song().tempo)
        self._send("/voyo/tempo", bpm)

    def _handle_metronome(self, args: List[Any]) -> None:
        """Turn Live's click on or off."""
        (enabled,) = args
        self._song().metronome = bool(enabled)
        self._send_ok("/live/metronome")

    def _handle_find_empty_slot(self, args: List[Any]) -> None:
        """Report the index of the first empty clip slot on `track_index`.
        Replies on /voyo/empty_slot with (track_index, slot_index). If no
        empty slot exists, slot_index is -1.
        """
        (track_index,) = args
        song = self._song()
        if not (0 <= track_index < len(song.tracks)):
            self._send_error("/live/find_empty_slot", "track_index out of range")
            return
        track = song.tracks[track_index]
        found = -1
        for i, slot in enumerate(track.clip_slots):
            if not slot.has_clip:
                found = i
                break
        self._send("/voyo/empty_slot", int(track_index), int(found))

    def _handle_clear_clip(self, args: List[Any]) -> None:
        """Delete the clip in tracks[t].clip_slots[s] if any, so the next
        insert_midi_note on that slot starts fresh."""
        track_index, slot_index = args
        song = self._song()
        if not (0 <= track_index < len(song.tracks)):
            self._send_error("/live/clear_clip", "track_index out of range")
            return
        track = song.tracks[track_index]
        if not (0 <= slot_index < len(track.clip_slots)):
            self._send_error("/live/clear_clip", "slot_index out of range")
            return
        slot = track.clip_slots[slot_index]
        if slot.has_clip:
            slot.delete_clip()
        self._send_ok("/live/clear_clip")

    def _scratch_arrangement_clip(
        self,
        track_index: int,
        length_beats: float,
        op_tag: str,
    ):
        """Return ``(track, scratch_slot, duplicate_fn)`` or ``None`` if error.

        Finds an empty Session slot on ``song.tracks[track_index]``, creates a
        MIDI clip of ``length_beats``, and validates
        ``track.duplicate_clip_to_arrangement``. On failure sends ``_send_error``
        for ``op_tag`` and returns ``None``.
        """
        song = self._song()
        if not (0 <= track_index < len(song.tracks)):
            self._send_error(op_tag, "track_index out of range")
            return None
        track = song.tracks[track_index]
        if not track.has_midi_input:
            self._send_error(op_tag, "not a MIDI track")
            return None

        duplicate = getattr(track, "duplicate_clip_to_arrangement", None)
        if duplicate is None:
            self._send_error(
                op_tag,
                "Track.duplicate_clip_to_arrangement missing — "
                "known Track attrs: {}".format(
                    sorted(a for a in dir(track) if "dup" in a.lower() or "clip" in a.lower())
                ),
            )
            return None

        scratch_slot = None
        for slot in track.clip_slots:
            if not slot.has_clip:
                scratch_slot = slot
                break
        if scratch_slot is None:
            self._send_error(
                op_tag,
                "no empty session clip slot on track {} — add a scene".format(
                    track_index
                ),
            )
            return None

        try:
            scratch_slot.create_clip(length_beats)
        except Exception as e:
            self._send_error(op_tag, "create_clip failed: {}".format(e))
            return None

        return track, scratch_slot, duplicate

    def _populate_scratch_notes(self, scratch_clip: Any, note_args: List[Any], op_tag: str) -> bool:
        """Fill ``scratch_clip`` with MIDI notes from flattened quadruples.

        Returns ``False`` if adding notes failed (scratch clip is deleted).
        """
        MidiNoteSpecification = getattr(Live.Clip, "MidiNoteSpecification", None)
        specs = []
        fallback_tuples = []
        for i in range(0, len(note_args), 4):
            pitch, nstart, ndur, vel = note_args[i : i + 4]
            if MidiNoteSpecification is not None:
                specs.append(
                    MidiNoteSpecification(
                        pitch=int(pitch),
                        start_time=float(nstart),
                        duration=float(ndur),
                        velocity=float(vel),
                        mute=False,
                    )
                )
            else:
                fallback_tuples.append(
                    (int(pitch), float(nstart), float(ndur), int(vel), False)
                )

        scratch_slot = scratch_clip.canonical_parent
        try:
            if specs and hasattr(scratch_clip, "add_new_notes"):
                scratch_clip.add_new_notes(tuple(specs))
            elif fallback_tuples:
                scratch_clip.set_notes(tuple(fallback_tuples))
        except Exception as e:
            scratch_slot.delete_clip()
            self._send_error(op_tag, "add_new_notes failed: {}".format(e))
            return False
        return True

    def _duplicate_scratch_then_cleanup(
        self,
        scratch_slot: Any,
        duplicate: Any,
        scratch_clip: Any,
        start_beat: float,
        op_tag: str,
        status_fmt: str,
    ) -> bool:
        """Call ``duplicate(scratch_clip, start_beat)``, delete scratch slot.

        Returns ``False`` on duplicate failure (scratch removed).
        """
        try:
            duplicate(scratch_clip, start_beat)
        except Exception as e:
            scratch_slot.delete_clip()
            self._send_error(
                op_tag,
                "duplicate_clip_to_arrangement failed: {}".format(e),
            )
            return False

        try:
            scratch_slot.delete_clip()
        except Exception:
            logger.warning("Could not remove scratch session clip", exc_info=True)

        self._show(status_fmt)
        self._send_ok(op_tag)
        return True

    # --- Arrangement View (primary target for humming workflow) ---
    #
    # Live 12.0.x's Python API has no direct way to create an empty MIDI
    # clip in Arrangement View — Track.create_midi_clip only exists on
    # Live 12.1+. To stay compatible across all Live 11+ versions, we use
    # the session-scratch trick:
    #   1. Find an empty Session View clip slot on the target track.
    #   2. Create a MIDI clip there ("scratch clip").
    #   3. Populate it with all the notes (batched in a single
    #      `add_new_notes` call — faster and atomic).
    #   4. Call `song.duplicate_clip_to_arrangement(scratch_clip, time)`
    #      which copies the clip onto the timeline at the requested beat.
    #   5. Delete the scratch session clip.
    # The user sees only a permanent arrangement clip; the session blip
    # lasts a few milliseconds.
    def _handle_create_arrangement_clip(self, args: List[Any]) -> None:
        """Create a filled MIDI clip in Arrangement View.

        Args (flattened over OSC):
            track_index (i), start_beat (f), length_beats (f),
            then repeating quadruples of (pitch i, note_start f, duration f, velocity f).
        """
        if len(args) < 3:
            self._send_error("/live/create_arrangement_clip", "too few args")
            return
        track_index = int(args[0])
        start_beat = float(args[1])
        length_beats = float(args[2])
        note_args = args[3:]
        if len(note_args) % 4 != 0:
            self._send_error(
                "/live/create_arrangement_clip",
                "note args must come in quadruples (pitch, start, dur, vel)",
            )
            return

        op = "/live/create_arrangement_clip"
        trio = self._scratch_arrangement_clip(track_index, length_beats, op)
        if trio is None:
            return
        _track, scratch_slot, duplicate = trio
        scratch_clip = scratch_slot.clip

        if not self._populate_scratch_notes(scratch_clip, note_args, op):
            return

        num_notes = len(note_args) // 4
        status = "Voyo: clip at bar {} ({} notes)".format(
            int(start_beat / 4) + 1, num_notes,
        )
        self._duplicate_scratch_then_cleanup(
            scratch_slot, duplicate, scratch_clip, start_beat, op, status,
        )

    def _handle_create_empty_arrangement_clip(self, args: List[Any]) -> None:
        """Create an empty MIDI clip of ``length_beats`` at ``start_beat``.

        OSC args: ``track_index`` (i), ``clip_start_beat`` (f),
        ``length_beats`` (f).

        Uses the same Session scratch-slot + ``duplicate_clip_to_arrangement``
        path as :meth:`_handle_create_arrangement_clip`, but writes zero notes.
        """
        if len(args) < 3:
            self._send_error("/live/create_empty_arrangement_clip", "too few args")
            return
        track_index = int(args[0])
        start_beat = float(args[1])
        length_beats = float(args[2])

        op = "/live/create_empty_arrangement_clip"
        trio = self._scratch_arrangement_clip(track_index, length_beats, op)
        if trio is None:
            return
        _track, scratch_slot, duplicate = trio
        scratch_clip = scratch_slot.clip

        status = "Voyo: empty MIDI clip at bar {} ({:.1f} beats)".format(
            int(start_beat / 4) + 1, length_beats,
        )
        self._duplicate_scratch_then_cleanup(
            scratch_slot, duplicate, scratch_clip, start_beat, op, status,
        )

    def _handle_clear_arrangement_clip(self, args: List[Any]) -> None:
        """Delete the Arrangement-View clip starting at `clip_start_beat` on
        the given track, if any. Useful for 'record a fresh take at bar 0'.
        """
        track_index, clip_start_beat = args
        song = self._song()
        if not (0 <= track_index < len(song.tracks)):
            self._send_error(
                "/live/clear_arrangement_clip", "track_index out of range"
            )
            return
        track = song.tracks[track_index]
        clip = _find_arrangement_clip_at(track, float(clip_start_beat))
        if clip is None:
            self._send_ok("/live/clear_arrangement_clip")  # nothing to do
            return
        # Live 11/12: Track.delete_clip(clip) removes an arrangement clip.
        delete_clip = getattr(track, "delete_clip", None)
        if delete_clip is None:
            self._send_error(
                "/live/clear_arrangement_clip",
                "track has no delete_clip method (Live version too old)",
            )
            return
        try:
            delete_clip(clip)
        except Exception as e:
            self._send_error(
                "/live/clear_arrangement_clip",
                "delete failed: {}".format(e),
            )
            return
        self._send_ok("/live/clear_arrangement_clip")

    # --- Track creation / renaming (used by the sweep tool) ---
    def _handle_create_midi_track(self, args: List[Any]) -> None:
        """Add a MIDI track at the end of the song. Reply with its index."""
        song = self._song()
        new_index = len(song.tracks)
        try:
            song.create_midi_track(new_index)
        except Exception as e:
            self._send_error(
                "/live/create_midi_track", "create_midi_track failed: {}".format(e)
            )
            return
        self._send("/voyo/track_created", int(new_index))

    def _handle_rename_track(self, args: List[Any]) -> None:
        """Set tracks[track_index].name = name."""
        if len(args) < 2:
            self._send_error("/live/rename_track", "expected (track_index, name)")
            return
        track_index = int(args[0])
        name = str(args[1])
        song = self._song()
        if not (0 <= track_index < len(song.tracks)):
            self._send_error("/live/rename_track", "track_index out of range")
            return
        try:
            song.tracks[track_index].name = name
        except Exception as e:
            self._send_error("/live/rename_track", "rename failed: {}".format(e))
            return
        self._send_ok("/live/rename_track")


# ---------------------------------------------------------------------------
# Arrangement clip lookup
# ---------------------------------------------------------------------------

def _find_arrangement_clip_at(track: Any, start_beat: float, tol: float = 1e-3) -> Optional[Any]:
    """Return the Arrangement-View clip on `track` whose `start_time` equals
    `start_beat` (within `tol` beats), or None.
    """
    clips = getattr(track, "arrangement_clips", None)
    if clips is None:
        return None
    for c in clips:
        try:
            if abs(float(c.start_time) - start_beat) < tol:
                return c
        except Exception:
            continue
    return None


# ---------------------------------------------------------------------------
# Browser search helper
# ---------------------------------------------------------------------------

_VALID_BROWSER_SAMPLE_ROOTS = frozenset({"samples", "drums", "sounds", "packs"})


def _parse_root_path(args: List[Any]) -> Tuple[str, List[int]]:
    """OSC args: ``root_attr``, ``path_len``, ``path_idx`` × path_len."""
    if len(args) < 2:
        raise ValueError("need root_attr (string) and path_len (int)")
    root_attr = str(args[0]).strip().lower()
    path_len = int(args[1])
    if root_attr not in _VALID_BROWSER_SAMPLE_ROOTS:
        raise ValueError(
            "root_attr must be one of: samples, drums, sounds, packs",
        )
    if path_len < 0:
        raise ValueError("path_len must be >= 0")
    if len(args) < 2 + path_len:
        raise ValueError(
            "missing path indices (need {} after path_len)".format(path_len),
        )
    path_indices = [int(args[2 + i]) for i in range(path_len)]
    return root_attr, path_indices


def _resolve_browser_folder(
    browser: Any,
    root_attr: str,
    path_indices: List[int],
) -> Tuple[Optional[Any], Optional[str]]:
    """Walk ``root_attr`` → children[path[0]] → … Returns terminal folder node."""
    root = getattr(browser, root_attr, None)
    if root is None:
        return None, "browser has no {!r} root".format(root_attr)
    node = root
    for depth, idx in enumerate(path_indices):
        children = getattr(node, "children", None)
        if not children:
            return None, "no children at path depth {}".format(depth)
        if not (0 <= idx < len(children)):
            return None, "child index {} invalid at depth {} (have {})".format(
                idx, depth, len(children),
            )
        node = children[idx]
    return node, None


def _browser_folder_listing_text(node: Any, max_rows: int = 48) -> str:
    """Human + agent-readable index table matching Live child order."""
    children = getattr(node, "children", None)
    if not children:
        return "(empty folder)"
    lines: List[str] = []
    extra = 0
    for i, ch in enumerate(children):
        try:
            name = getattr(ch, "name", "") or "?"
            kids = getattr(ch, "children", None)
            is_folder = bool(kids)
            loadable = 1 if getattr(ch, "is_loadable", False) else 0
            folder_flag = 1 if is_folder else 0
            row = "{}\t{}\t{}\t{}".format(i, name, folder_flag, loadable)
            if len(lines) < max_rows:
                lines.append(row)
            else:
                extra += 1
        except Exception:
            continue
    body = "\n".join(lines)
    if extra:
        body += "\n... {} more rows (narrow folder)".format(extra)
    legend = "columns: index<TAB>name<TAB>is_folder<TAB>is_loadable"
    return legend + "\n" + body


def _browser_roots_all(browser: Any) -> List[Any]:
    """Browser trees searched for generic ``load_plugin`` (devices + samples)."""
    roots: List[Any] = []
    for attr in (
        "instruments",
        "audio_effects",
        "midi_effects",
        "plugins",
        "samples",
        "drums",
        "sounds",
        "packs",
    ):
        root = getattr(browser, attr, None)
        if root is not None:
            roots.append(root)
    return roots


def _browser_roots_samples(browser: Any) -> List[Any]:
    """Subset used for audition-only loads (avoid dropping Vital onto a clip slot)."""
    roots: List[Any] = []
    for attr in ("samples", "drums", "sounds", "packs"):
        root = getattr(browser, attr, None)
        if root is not None:
            roots.append(root)
    return roots


def _find_browser_item(roots: List[Any], target_lower: str) -> Optional[Any]:
    """Breadth-first search of Live's browser tree for a loadable item whose
    name contains `target_lower` (case-insensitive). Returns the first
    loadable match, or None.
    """
    frontier: List[Any] = list(roots)
    best: Optional[Any] = None
    while frontier:
        next_frontier: List[Any] = []
        for node in frontier:
            try:
                name = getattr(node, "name", "") or ""
                is_loadable = getattr(node, "is_loadable", False)
                if is_loadable and target_lower in name.lower():
                    # Prefer exact (case-insensitive) match over substring.
                    if name.lower() == target_lower:
                        return node
                    if best is None:
                        best = node
                children = getattr(node, "children", None)
                if children:
                    next_frontier.extend(children)
            except Exception:
                # Some browser nodes raise on attribute access; skip them.
                continue
        frontier = next_frontier
    return best
