# -*- coding: utf-8 -*-
"""
Transcription Service - uses faster-whisper (works on Python 3.13 / Windows).
Falls back to the original openai-whisper if faster-whisper is unavailable.
"""
from __future__ import annotations
import os
import sys
import warnings

try:
    import static_ffmpeg
    static_ffmpeg.add_paths()
except ImportError:
    pass


class TranscriptionService:
    """Transcribes audio files using Faster-Whisper (CTranslate2 backend)."""

    def __init__(self, model_size: str = "base"):
        self._model_size = model_size
        self._backend    = None
        self._model      = None
        self._load_model()

    # ------------------------------------------------------------------
    def _load_model(self):
        # Try faster-whisper first (no DLL issues on Windows/Python 3.13)
        try:
            from faster_whisper import WhisperModel  # type: ignore
            self._log(f"[INFO] Loading faster-whisper model '{self._model_size}'...")
            self._model   = WhisperModel(
                self._model_size,
                device="cpu",
                compute_type="int8",   # lightest option, no GPU needed
            )
            self._backend = "faster_whisper"
            self._log(f"[OK]   faster-whisper '{self._model_size}' ready.")
            return
        except Exception as e:
            self._log(f"[WARN] faster-whisper unavailable ({e}), trying openai-whisper...")

        # Fallback to original openai-whisper
        try:
            import whisper  # type: ignore
            self._log(f"[INFO] Loading openai-whisper model '{self._model_size}'...")
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                self._model = whisper.load_model(self._model_size)
            self._backend = "openai_whisper"
            self._log(f"[OK]   openai-whisper '{self._model_size}' ready.")
        except Exception as e:
            raise RuntimeError(
                f"Could not load any Whisper backend: {e}. "
                "Run: pip install faster-whisper"
            ) from e

    # ------------------------------------------------------------------
    @staticmethod
    def _log(msg: str):
        """Safe print that handles Windows cp1252 encoding."""
        try:
            print(msg)
        except UnicodeEncodeError:
            print(msg.encode("ascii", errors="replace").decode())

    # ------------------------------------------------------------------
    def transcribe(self, audio_path: str) -> str:
        """
        Transcribe an audio file and return the full text.

        Parameters
        ----------
        audio_path : str
            Absolute / relative path to the audio file.

        Returns
        -------
        str
            Transcribed text.
        """
        if not os.path.exists(audio_path):
            raise FileNotFoundError(f"Audio file not found: {audio_path}")

        if self._backend == "faster_whisper":
            return self._transcribe_faster(audio_path)
        return self._transcribe_openai(audio_path)

    # ------------------------------------------------------------------
    def _transcribe_faster(self, path: str) -> str:
        segments, _info = self._model.transcribe(path, beam_size=5)
        return " ".join(seg.text for seg in segments).strip()

    def _transcribe_openai(self, path: str) -> str:
        result = self._model.transcribe(path, fp16=False)
        return result.get("text", "").strip()
