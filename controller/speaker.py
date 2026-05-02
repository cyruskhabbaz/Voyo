"""Text-to-speech feedback for blind users, using macOS `say`.

`say` is built into macOS, zero-config, and has excellent low-latency voices.
Each call runs in a background subprocess so the caller never blocks; a new
utterance cancels the previous one so rapid events (e.g. scrubbing through
tracks) don't queue up into a backlog.
"""

from __future__ import annotations

import shutil
import subprocess
import threading
from typing import Optional


class Speaker:
    """Non-blocking TTS wrapper around macOS `say`.

    Calling :meth:`speak` immediately interrupts any in-flight utterance
    so fast successive events don't pile up.
    """

    def __init__(self, voice: Optional[str] = None, rate: int = 200) -> None:
        self._voice = voice
        self._rate = rate
        self._proc: Optional[subprocess.Popen[bytes]] = None
        self._lock = threading.Lock()
        self._available = shutil.which("say") is not None
        if not self._available:
            # Fall back to print so the app still works off-Mac.
            print("[Speaker] macOS `say` not found — falling back to print()")

    def speak(self, text: str) -> None:
        if not text:
            return
        if not self._available:
            print(f"[TTS] {text}")
            return

        with self._lock:
            # Interrupt any currently-speaking utterance.
            if self._proc is not None and self._proc.poll() is None:
                self._proc.terminate()

            cmd = ["say", "-r", str(self._rate)]
            if self._voice:
                cmd += ["-v", self._voice]
            cmd += ["--", text]
            self._proc = subprocess.Popen(
                cmd,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )

    def stop(self) -> None:
        with self._lock:
            if self._proc is not None and self._proc.poll() is None:
                self._proc.terminate()
                self._proc = None
