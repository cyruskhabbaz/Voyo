

To handle the deep integration (loading VSTs, track names), you’ll want to build this as a **Python-based Ableton Remote Script** that communicates via **OSC (Open Sound Control)** to a standalone **Python CV/Voice Controller**.

---

## **Project Architecture: "Ableton Vision-Voice Bridge"**

### **1. The Directory Structure**
```text
/ableton-bridge
│
├── /remote_script        # Move to Ableton's Remote Scripts folder
│   ├── __init__.py
│   └── bridge_handler.py # Receives OSC, talks to Live API
│
├── /controller           # Run this in Cursor
│   ├── main.py           # Entry point (Multiprocessing for CV + Voice)
│   ├── cv_engine.py      # MediaPipe Hand Tracking
│   ├── voice_engine.py   # Speech-to-Intent (Whisper/Vosk)
│   ├── audio_to_midi.py  # Humming transcription (Librosa/CREPE)
│   └── osc_client.py     # Sends commands to Ableton
```

---

## **2. Implementation Prompts for Cursor**

### **Phase A: The OSC Bridge (The "Nervous System")**
> **Prompt for Cursor:**
> "Create a Python script using `python-osc` that acts as a bridge. It needs to send OSC messages to localhost:11000. Define a class `AbletonClient` with methods for:
> 1. `select_track(index)`
> 2. `load_plugin(name)`
> 3. `set_parameter(device_index, param_index, value)`
> 4. `insert_midi_note(pitch, start_time, duration)`
> Include a listener on a separate port to receive 'success' confirmations from Ableton to trigger Text-to-Speech."

### **Phase B: CV Gesture Mapping (The "Eyes")**
> **Prompt for Cursor:**
> "Use `mediapipe` and `opencv` to create a hand-tracking module. 
> - Map 'index finger tip' position to a normalized $0.0-1.0$ value.
> - Implement a 'Pinch' detection (distance between thumb and index).
> - When pinched, it should trigger the `set_parameter` method from our OSC bridge.
> - Map a fast left/right swipe to `select_track`."

### **Phase C: Voice Intent & VST Search (The "Ears")**
> **Prompt for Cursor:**
> "Build a voice command module using `Vosk` (for offline/low latency). 
> - It should listen for 'Load [Plugin Name]'. 
> - Use fuzzy string matching (`thefuzz` library) against a list of common VSTs (Serum, Vital, FabFilter).
> - Send the closest match to the Ableton bridge via OSC."

### **Phase D: The Humming-to-MIDI Engine (The "Killer Feature")**
> **Prompt for Cursor:**
> "Create an audio processing script that uses `pyaudio` to stream mic input and `librosa` or `aubio` for real-time pitch detection.
> 1. Track the fundamental frequency and convert it to the nearest MIDI note number.
> 2. Use a simple metronome click (audio file) to sync.
> 3. Buffer the notes and, every 1 bar, send a list of `(pitch, velocity, timestamp)` to the Ableton OSC bridge to populate a MIDI clip."

---

## **3. The Ableton Side (Remote Script Boilerplate)**
You need a file in `/Remote Scripts/Bridge/` to actually execute the commands.

```python
# bridge_handler.py snippet for Cursor to refine
import Live
from oscpy.server import OSCThreadServer

class BridgeHandler:
    def __init__(self, c_instance):
        self.c_instance = c_instance
        self.server = OSCThreadServer()
        self.server.listen(address='127.0.0.1', port=11000, default=True)
        self.server.bind(b'/live/select_track', self.select_track)

    def select_track(self, index):
        song = self.c_instance.song()
        song.view.selected_track = song.tracks[index]
        # Feedback for blind user
        self.c_instance.show_message(f"Selected Track {index}") 
```

---

## **4. Developer "Gotchas" for your Workflow**
1. **The Indexing Problem:** Since users are blind, `select_track` must trigger a TTS (Text-to-Speech) event saying the track name. In your Python controller, use `pyttsx3` for immediate local voice feedback.
2. **VST Loading:** Ableton's Python API is picky about loading VSTs via script. If `browser.load_item` is restricted, you may need to simulate a "Drag and Drop" or use a **Max for Live** helper patch as a middleman.
3. **Latency:** Ensure your CV and Audio-to-MIDI engines are running in separate **Processes**, not just Threads, to avoid Python's GIL (Global Interpreter Lock) slowing down the MIDI timing.

**Where do you want to start?** I can give you the full code for the **CV Hand-Tracking logic** or the **Pitch-to-MIDI humming script** first.