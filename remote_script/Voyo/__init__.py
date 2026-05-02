"""Ableton Live Remote Script entry point.

Live scans `~/Music/Ableton/User Library/Remote Scripts/` for folders
containing an `__init__.py` that exposes `create_instance`. The returned
object's lifecycle methods (`update_display`, `disconnect`, etc.) are
driven by Live on its main thread.
"""

from .bridge_handler import BridgeHandler


def create_instance(c_instance):
    return BridgeHandler(c_instance)
