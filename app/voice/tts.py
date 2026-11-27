"""Text-to-speech hook for spoken step instructions. Piper later; macOS `say` for now."""
from __future__ import annotations

import shutil
import subprocess


class Speaker:
    def __init__(self) -> None:
        self.enabled = False
        self._cmd = shutil.which("say")
        self._proc: subprocess.Popen | None = None

    @property
    def available(self) -> bool:
        return self._cmd is not None

    def speak(self, text: str) -> None:
        if not (self.enabled and self._cmd):
            return
        if self._proc and self._proc.poll() is None:
            self._proc.terminate()  # newest instruction wins
        self._proc = subprocess.Popen([self._cmd, text])
