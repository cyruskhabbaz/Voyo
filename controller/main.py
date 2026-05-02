"""Phase A smoke test.

Run with Ableton Live open and the `Voyo` Control Surface enabled. This script
will cycle through the four OSC commands and speak any feedback that comes
back from Ableton.

    python -m controller.main
"""

from __future__ import annotations

import argparse
import logging
import time

from .osc_client import AbletonClient


def main() -> None:
    parser = argparse.ArgumentParser(description="Voyo Phase A smoke test")
    parser.add_argument("--send-port", type=int, default=11000)
    parser.add_argument("--listen-port", type=int, default=11001)
    parser.add_argument(
        "-v", "--verbose", action="store_true", help="enable debug logging"
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    with AbletonClient(
        send_port=args.send_port, listen_port=args.listen_port
    ) as ableton:
        print("→ select_track(0)")
        ableton.select_track(0)
        time.sleep(1.5)

        print("→ select_track(1)")
        ableton.select_track(1)
        time.sleep(1.5)

        print("→ load_plugin('Operator')  (an Ableton stock device, safe to test)")
        ableton.load_plugin("Operator")
        time.sleep(2.0)

        print("→ set_parameter(device=0, param=1, value=0.75)")
        ableton.set_parameter(device_index=0, param_index=1, value=0.75)
        time.sleep(1.0)

        print("→ insert_midi_note(track=1, clip=0, pitch=60, start=0.0, dur=1.0)")
        ableton.insert_midi_note(
            track_index=1,
            clip_index=0,
            pitch=60,
            start_time=0.0,
            duration=1.0,
            velocity=100.0,
        )
        time.sleep(2.0)

        print("Done. Ctrl-C to exit (listener is still running in background).")
        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            print("\nBye.")


if __name__ == "__main__":
    main()
