"""Optional local speech recognition for the web page, using faster-whisper.

The core does not depend on this module. It needs the `faster-whisper` package and a Whisper model that is already in the
local cache: nothing is downloaded here and the audio never leaves this computer. A transcript is only ever *shown* to the
user, who sends it (or fixes it) themselves, because recognition errors can change an amount.
"""
import importlib.util
import io
import threading


class Recogniser:
    def __init__(self, model="base", language="en"):
        self.model_name, self.language = model, language
        self._model = None
        self._lock = threading.Lock()

    def available(self):
        return importlib.util.find_spec("faster_whisper") is not None

    def _load(self):
        if self._model is None:
            from faster_whisper import WhisperModel

            self._model = WhisperModel(self.model_name, device="cpu", compute_type="int8", local_files_only=True)
        return self._model

    def transcribe(self, audio):
        """The text of one recording (bytes in any container the browser produces: webm, ogg, mp4, wav)."""
        with self._lock:
            segments, _ = self._load().transcribe(io.BytesIO(audio), language=self.language, beam_size=5, vad_filter=True,
                                                  condition_on_previous_text=False)
            return " ".join(s.text.strip() for s in segments).strip()
