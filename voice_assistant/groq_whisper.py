"""
Groq Cloud Whisper Speech-to-Text (STT) Engine.
Uses Groq's high-speed Whisper Large-v3-Turbo Cloud API (Free Tier).
Supports both official 'groq' SDK and zero-dependency Python standard library (urllib.request).
Includes automatic fallback to local Moonshine ASR if network is offline.
"""

import io
import json
import os
import time
import urllib.error
import urllib.request
import uuid
import wave
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

try:
    from groq import Groq
    HAS_GROQ_SDK = True
except ImportError:
    HAS_GROQ_SDK = False


def _load_env_file():
    """Auto-loads .env file if GROQ_API_KEY is not already in environment."""
    if os.environ.get("GROQ_API_KEY"):
        return
    candidates = [
        Path.cwd() / ".env",
        Path(__file__).resolve().parent.parent / ".env"
    ]
    for p in candidates:
        if p.exists() and p.is_file():
            try:
                with open(p, "r", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if line and not line.startswith("#") and "=" in line:
                            k, v = line.split("=", 1)
                            k = k.strip()
                            v = v.strip().strip("'\"")
                            if k not in os.environ and v:
                                os.environ[k] = v
            except Exception:
                pass


_load_env_file()

GROQ_TRANSCRIPTION_ENDPOINT = "https://api.groq.com/openai/v1/audio/transcriptions"
DEFAULT_WHISPER_MODEL = os.environ.get("GROQ_WHISPER_MODEL", "whisper-large-v3-turbo")


def pcm16_to_wav_bytes(pcm_data: bytes, sample_rate: int = 16000, channels: int = 1) -> bytes:
    """Encodes raw 16-bit mono PCM bytes into in-memory WAV container bytes."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)  # 16-bit = 2 bytes
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_data)
    return buf.getvalue()


def _build_multipart_payload(fields: Dict[str, str], file_field: str, filename: str, file_bytes: bytes, mime_type: str) -> Tuple[bytes, str]:
    """Constructs multipart/form-data payload without any external dependencies."""
    boundary = f"----WebKitFormBoundary{uuid.uuid4().hex}"
    body = bytearray()

    # Form text fields
    for k, v in fields.items():
        body.extend(f"--{boundary}\r\n".encode("utf-8"))
        body.extend(f'Content-Disposition: form-data; name="{k}"\r\n\r\n'.encode("utf-8"))
        body.extend(f"{v}\r\n".encode("utf-8"))

    # File binary field
    body.extend(f"--{boundary}\r\n".encode("utf-8"))
    body.extend(f'Content-Disposition: form-data; name="{file_field}"; filename="{filename}"\r\n'.encode("utf-8"))
    body.extend(f'Content-Type: {mime_type}\r\n\r\n'.encode("utf-8"))
    body.extend(file_bytes)
    body.extend(b"\r\n")

    body.extend(f"--{boundary}--\r\n".encode("utf-8"))
    content_type = f"multipart/form-data; boundary={boundary}"
    return bytes(body), content_type


class GroqWhisperSTT:
    """
    Cloud Speech-to-Text Engine powered by Groq Cloud Whisper API.
    Designed exclusively for the Voice Assistant pipeline.
    """

    def __init__(self, api_key: Optional[str] = None, model: str = DEFAULT_WHISPER_MODEL):
        self.api_key = api_key or os.environ.get("GROQ_API_KEY", "")
        self.model = model
        self.client = None
        self._moonshine_fallback = None

        if HAS_GROQ_SDK and self.api_key:
            try:
                self.client = Groq(api_key=self.api_key)
            except Exception:
                self.client = None

    def _get_moonshine_fallback(self):
        """Lazy loader for local Moonshine ASR fallback."""
        if self._moonshine_fallback is None:
            try:
                from moonshine_streaming_engine import MoonshineStreamingEngine
                self._moonshine_fallback = MoonshineStreamingEngine(language="en")
            except Exception as e:
                print(f"[Groq Whisper] Could not initialize Moonshine fallback: {e}")
        return self._moonshine_fallback

    def transcribe(self, audio_data: bytes, sample_rate: int = 16000) -> Dict[str, Any]:
        """
        Transcribes raw PCM (or WAV) audio bytes using Groq Whisper Cloud API.

        Returns:
            dict with:
                - text: str (transcribed question)
                - latency_ms: float
                - model: str
                - engine: str
        """
        t0 = time.perf_counter()

        # Check if already WAV or raw PCM
        if audio_data.startswith(b"RIFF"):
            wav_bytes = audio_data
        else:
            wav_bytes = pcm16_to_wav_bytes(audio_data, sample_rate=sample_rate)

        # Check API key
        if not self.api_key:
            print("[Groq Whisper STT] GROQ_API_KEY not found in environment. Using local Moonshine fallback.")
            return self._fallback_transcribe(audio_data, t0)

        # Method 1: Try official Groq SDK
        if self.client is not None:
            try:
                file_tuple = ("speech.wav", wav_bytes, "audio/wav")
                transcription = self.client.audio.transcriptions.create(
                    file=file_tuple,
                    model=self.model,
                    response_format="json",
                    temperature=0.0,
                    language="en"
                )
                text = (transcription.text or "").strip()
                t1 = time.perf_counter()
                return {
                    "text": text,
                    "latency_ms": (t1 - t0) * 1000.0,
                    "model": self.model,
                    "engine": "Groq Cloud Whisper (SDK)"
                }
            except Exception as sdk_err:
                print(f"[Groq Whisper STT] SDK error: {sdk_err}. Trying standard HTTP request...")

        # Method 2: Python Standard Library urllib.request (Zero-dependency)
        fields = {
            "model": self.model,
            "response_format": "json",
            "temperature": "0.0",
            "language": "en"
        }
        body, content_type = _build_multipart_payload(
            fields=fields,
            file_field="file",
            filename="speech.wav",
            file_bytes=wav_bytes,
            mime_type="audio/wav"
        )

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": content_type,
            "User-Agent": "ESP32-Voice-Assistant-STT/1.0"
        }

        req = urllib.request.Request(
            GROQ_TRANSCRIPTION_ENDPOINT,
            data=body,
            headers=headers,
            method="POST"
        )

        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                resp_json = json.loads(resp.read().decode("utf-8"))
            text = (resp_json.get("text", "")).strip()
            t1 = time.perf_counter()
            return {
                "text": text,
                "latency_ms": (t1 - t0) * 1000.0,
                "model": self.model,
                "engine": "Groq Cloud Whisper (HTTP)"
            }
        except urllib.error.HTTPError as http_err:
            err_msg = http_err.read().decode("utf-8") if http_err.fp else str(http_err)
            print(f"[Groq Whisper STT] HTTP {http_err.code} error: {err_msg}")
            return self._fallback_transcribe(audio_data, t0)
        except Exception as net_err:
            print(f"[Groq Whisper STT] Network error: {net_err}")
            return self._fallback_transcribe(audio_data, t0)

    def _fallback_transcribe(self, audio_data: bytes, t0: float) -> Dict[str, Any]:
        """Fall back to local Moonshine if network/API fails."""
        fb = self._get_moonshine_fallback()
        if fb is not None:
            text = fb.transcribe_audio(audio_data)
            t1 = time.perf_counter()
            return {
                "text": text,
                "latency_ms": (t1 - t0) * 1000.0,
                "model": "moonshine-local-fallback",
                "engine": "Moonshine Edge (Offline Fallback)"
            }
        t1 = time.perf_counter()
        return {
            "text": "",
            "latency_ms": (t1 - t0) * 1000.0,
            "model": "none",
            "engine": "none"
        }
