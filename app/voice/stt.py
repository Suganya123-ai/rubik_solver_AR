"""Push-to-talk speech input: record while the key/button is held, then transcribe locally
with faster-whisper (no cloud). The model downloads once (~145 MB for base.en)."""
from __future__ import annotations

import importlib.util
import threading

import numpy as np

RATE = 16_000
# biases recognition toward the words this app needs
VOCAB = ("Kelly hemostat, mosquito hemostat, Mayo-Hegar needle holder, Metzenbaum scissors, Mayo scissors, "
         "Adson forceps, Backhaus towel clamp, Army-Navy retractor, Minnesota retractor, Molt elevator, "
         "scalpel handle, dental mirror, explorer, case 4471, sign off, confirm, cancel, substitute, what's next")


class SpeechInput:
    def __init__(self, model_size: str = "base.en", enabled: bool = True):
        self.model_size = model_size
        self._model = None
        self._load_lock = threading.Lock()
        self._chunks: list[np.ndarray] = []
        self._stream = None
        # find_spec checks without importing: the model (and PyAV) load only when voice is used
        self.available = enabled and all(importlib.util.find_spec(m) for m in ("faster_whisper", "sounddevice"))

    def preload(self) -> None:
        """Load the model in the background so the first command isn't slow."""
        if self.available:
            threading.Thread(target=self._get_model, daemon=True).start()

    def _get_model(self):
        with self._load_lock:
            if self._model is None:
                from faster_whisper import WhisperModel
                self._model = WhisperModel(self.model_size, device="cpu", compute_type="int8")
            return self._model

    @property
    def listening(self) -> bool:
        return self._stream is not None

    def start(self) -> None:
        import sounddevice as sd

        if self._stream is not None:
            return
        self._chunks = []
        self._stream = sd.InputStream(samplerate=RATE, channels=1, dtype="float32",
                                      callback=lambda data, *_: self._chunks.append(data[:, 0].copy()))
        self._stream.start()

    def stop(self) -> np.ndarray:
        if self._stream is None:
            return np.zeros(0, np.float32)
        self._stream.stop()
        self._stream.close()
        self._stream = None
        return np.concatenate(self._chunks) if self._chunks else np.zeros(0, np.float32)

    def transcribe(self, audio: np.ndarray) -> str:
        if len(audio) < RATE * 0.3:  # under 0.3 s: nothing said
            return ""
        segments, _ = self._get_model().transcribe(audio, language="en", beam_size=1, vad_filter=True,
                                                   initial_prompt=VOCAB)
        return " ".join(s.text.strip() for s in segments).strip()
