"""
Interactive Standalone Laptop Microphone Test for Voice AI Assistant.
Runs directly on your laptop without requiring an ESP32 or external server.

Features:
1. Direct Voice Test: Speak a query (e.g. 'What is the weather in Delhi?') -> Transcribed -> Groq Brain -> TTS Audio Out.
2. Full KWS Wake Word Test: Say 'Khus Khus' into laptop mic -> Triggers Assistant -> Speaks answer.
3. Quick Diagnostic Check: Tests Weather API, Groq connection, and TTS speech output.
"""

import argparse
import os
import queue
import sys
import time
from datetime import datetime
from pathlib import Path

# Ensure UTF-8 output on Windows terminal
if hasattr(sys.stdout, 'reconfigure'):
    try:
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    except Exception:
        pass

import numpy as np
import sounddevice as sd
from scipy.signal import firwin, lfilter, lfilter_zi

# Project imports
sys.path.insert(0, str(Path(__file__).resolve().parent))
from voice_assistant import VoiceAssistant, GroqWhisperSTT
from voice_assistant.weather_tool import get_live_weather

TARGET_RATE = 16000
CHUNK_SAMPLES = 512
CANDIDATE_RATES = (16000, 48000, 32000, 96000)

audio_queue = queue.Queue()


def supported_rate(device):
    for rate in CANDIDATE_RATES:
        try:
            sd.check_input_settings(device=device, samplerate=rate, channels=1, dtype='int16')
            return rate
        except Exception:
            continue
    return None


def pick_input_device():
    """Returns (device_index, rate) of the active physical microphone."""
    devices = sd.query_devices()

    # 1. Prefer real microphone arrays or internal mics on stable APIs (MME, DirectSound, WASAPI)
    for idx, d in enumerate(devices):
        if d.get("max_input_channels", 0) > 0 and d.get("hostapi", -1) in (0, 1, 2):
            name_lower = d["name"].lower()
            if any(k in name_lower for k in ("microphone array", "smart sound", "realtek mic", "internal", "built-in")):
                rate = supported_rate(idx)
                if rate:
                    return idx, rate

    # 2. Prefer any real microphone (excluding speakers, stereo mix, midi)
    for idx, d in enumerate(devices):
        if d.get("max_input_channels", 0) > 0 and d.get("hostapi", -1) in (0, 1, 2):
            name_lower = d["name"].lower()
            if not any(b in name_lower for b in ("speaker", "output", "stereo mix", "wave", "midi", "mapper")):
                rate = supported_rate(idx)
                if rate:
                    return idx, rate

    # 3. Default input device if valid
    default_dev = sd.default.device[0]
    if default_dev is not None and default_dev >= 0:
        rate = supported_rate(default_dev)
        if rate:
            return default_dev, rate

    return None, None


class Decimator:
    """Anti-alias FIR filter + decimation to 16 kHz."""
    def __init__(self, factor):
        self.factor = factor
        if factor > 1:
            self.taps = firwin(97, 0.9 * (TARGET_RATE / 2), fs=TARGET_RATE * factor)
            self.zi = lfilter_zi(self.taps, 1.0) * 0.0

    def __call__(self, block):
        if self.factor == 1:
            return block
        filtered, self.zi = lfilter(self.taps, 1.0, block.astype(np.float32), zi=self.zi)
        return np.clip(filtered[::self.factor], -32768, 32767).astype(np.int16)


def audio_callback(indata, frames, time_info, status):
    audio_queue.put(indata[:, 0].copy())


def collect_speech_until_silence(
    decimate: Decimator,
    silence_duration: float = 0.85,
    min_speech_duration: float = 0.5,
    inactivity_timeout: float = 12.0,
    max_duration: float = 20.0
) -> bytes:
    """
    Dynamically captures speech from audio_queue and stops immediately when user stops speaking.
    Uses pre-roll buffer to prevent cutting off the first word, and silence threshold to detect end of speech.
    """
    # Flush any stale chunks
    while not audio_queue.empty():
        try:
            audio_queue.get_nowait()
        except queue.Empty:
            break

    speech_started = False
    last_speech_time = 0.0
    start_time = time.time()
    collected_pcm = bytearray()
    pre_roll = bytearray()
    MAX_PRE_ROLL = 16000 * 2 * 0.4  # 400ms pre-roll to avoid clipping first syllable

    while time.time() - start_time < max_duration:
        try:
            block = audio_queue.get(timeout=0.2)
        except queue.Empty:
            continue

        pcm16 = decimate(block)
        pcm_bytes = pcm16.tobytes()
        curr_time = time.time()

        samples_float = pcm16.astype(np.float32) / 32768.0
        rms = np.sqrt(np.mean(samples_float ** 2)) if len(samples_float) > 0 else 0.0

        # Visual audio meter
        bars = int(min(15, rms * 75))
        meter = '#' * bars + '-' * (15 - bars)
        elapsed = curr_time - start_time
        status_tag = "Speaking..." if speech_started else "Listening for speech..."
        print(f"  🎙️ [{meter}] {elapsed:4.1f}s | {status_tag}", end="\r", flush=True)

        if rms >= 0.007:  # User is speaking
            if not speech_started:
                speech_started = True
                collected_pcm.extend(pre_roll)
            last_speech_time = curr_time
            collected_pcm.extend(pcm_bytes)
        elif speech_started:
            collected_pcm.extend(pcm_bytes)
            # Check if user has paused/stopped speaking
            if (curr_time - last_speech_time >= silence_duration) and (len(collected_pcm) >= 16000 * 2 * min_speech_duration):
                print()
                return bytes(collected_pcm)
        else:
            # Maintain pre-roll buffer
            pre_roll.extend(pcm_bytes)
            if len(pre_roll) > MAX_PRE_ROLL:
                pre_roll = pre_roll[-int(MAX_PRE_ROLL):]

            # Inactivity timeout if nothing is said
            if elapsed >= inactivity_timeout:
                print()
                return b""

    print()
    return bytes(collected_pcm)


def run_quick_diagnostics(assistant: VoiceAssistant):
    """Verifies Weather API, Groq connection, and TTS speech."""
    print("\n" + "=" * 65)
    print("  🧪 RUNNING QUICK DIAGNOSTICS")
    print("=" * 65)

    print("\n[1/3] Testing Free Live Weather Tool (Open-Meteo)...")
    weather_res = get_live_weather("Delhi")
    print(f"      Result: {weather_res}")

    print("\n[2/3] Testing Groq Cloud Intelligence...")
    groq_res = assistant.brain.query("Give me a one-sentence motivation quote.")
    print(f"      Answer : \"{groq_res.get('response_text')}\"")
    print(f"      Latency: {groq_res.get('latency_ms', 0):.1f} ms")

    print("\n[3/3] Testing Speech Synthesis (TTS)...")
    assistant.tts.speak("Diagnostics complete. Your voice assistant is working properly.")
    time.sleep(3)
    print("      [+] Diagnostics Successful!\n")


def run_direct_voice_test(assistant: VoiceAssistant, device: int, rate: int, decimate: Decimator):
    """Directly records question from mic, transcribes with Groq Whisper, and outputs in text & speech."""
    print("[*] Initializing Groq Whisper Cloud STT Engine (Free Tier)...")
    stt_engine = GroqWhisperSTT()

    print("\n" + "=" * 65)
    print("  🎙️ DIRECT LAPTOP MIC VOICE ASSISTANT TEST (Groq Whisper + Brain)")
    print("=" * 65)
    print("Instructions:")
    print("  1. Press Enter when ready.")
    print("  2. Speak your question naturally into laptop mic.")
    print("     (Stops automatically when you finish speaking!)")
    print("  3. Assistant answers in BOTH TEXT AND SPEECH.")
    print("-" * 65)

    with sd.InputStream(samplerate=rate, blocksize=CHUNK_SAMPLES * decimate.factor, dtype='int16',
                        channels=1, device=device, callback=audio_callback):
        while True:
            try:
                input("\n👉 Press [Enter] to start speaking (or Ctrl+C to exit)... ")
            except (KeyboardInterrupt, EOFError):
                print("\nExiting.")
                break

            print("\n[*] 🔴 RECORDING NOW - Speak into your laptop microphone...")
            pcm_bytes = collect_speech_until_silence(decimate, silence_duration=0.85, inactivity_timeout=10.0)

            if not pcm_bytes:
                print("[-] No speech detected. Try speaking louder or closer to mic.\n")
                continue

            t_stt_0 = time.perf_counter()
            print("\n[*] Transcribing audio with Groq Whisper Cloud API...")
            stt_res = stt_engine.transcribe(pcm_bytes)
            query = stt_res.get("text", "").strip()
            stt_ms = stt_res.get("latency_ms", (time.perf_counter() - t_stt_0) * 1000.0)
            stt_engine_name = stt_res.get("engine", "Groq Cloud Whisper")
            print(f"[*] Transcription completed in {stt_ms:.1f} ms via {stt_engine_name}!")

            if not query:
                print("[-] No speech detected.\n")
                continue

            print(f"\n[+] 📝 Transcribed Question: \"{query}\"")
            assistant.process_command_text(query, block_speech=True)
            time.sleep(0.3)


def run_wake_word_test(assistant: VoiceAssistant, device: int, rate: int, decimate: Decimator):
    """Full end-to-end test including 'Khus Khus' wake-word detection & continuous multi-turn conversation."""
    import torch
    import torch.nn.functional as F
    from kws.config import AUDIO_CFG, MODEL_CFG
    from kws.features import LogMelFeatureExtractor
    from kws.model import KhusKhusKWS
    from moonshine_streaming_engine import MoonshineStreamingEngine

    print("\n[*] Loading KWS Wake Word Model ('Khus Khus')...")
    device_torch = torch.device('cpu')
    kws_model = KhusKhusKWS(MODEL_CFG).to(device_torch)
    feat_extractor = LogMelFeatureExtractor(AUDIO_CFG).to(device_torch)
    feat_extractor.eval()

    kws_path = 'models/kws/best_model.pth'
    if os.path.exists(kws_path):
        ckpt = torch.load(kws_path, map_location=device_torch)
        kws_model.load_state_dict(ckpt.get('model_state_dict', ckpt))
        kws_model.eval()
        print(f"[+] Loaded KWS model from {kws_path}")
    else:
        print(f"[-] KWS checkpoint not found at {kws_path}")
        return

    print("[*] Initializing Groq Whisper Cloud STT Engine (Free Tier)...")
    stt_engine = GroqWhisperSTT()

    print("\n" + "=" * 65)
    print("  ⚡ FULL WAKE-WORD ('Khus Khus') + MULTI-TURN VOICE ASSISTANT")
    print("=" * 65)
    print("Say 'Khus Khus' once to activate.")
    print("Then ask questions continuously — no need to repeat 'Khus Khus'!")
    print("Say 'shutdown' or 'stop' at any time to exit the conversation.\n")

    audio_buf = bytearray()
    MAX_BUF = 16000 * 2  # 1-second rolling buffer
    last_check = 0.0

    while not audio_queue.empty():
        audio_queue.get_nowait()

    print("  [Standby - Say 'Khus Khus'] Mic: [------------] Wake Conf:  0.0%", end="\r", flush=True)

    with sd.InputStream(samplerate=rate, blocksize=CHUNK_SAMPLES * decimate.factor, dtype='int16',
                        channels=1, device=device, callback=audio_callback):
        while True:
            try:
                block = audio_queue.get(timeout=2.0)
            except queue.Empty:
                continue
            pcm16 = decimate(block)
            audio_buf.extend(pcm16.tobytes())
            if len(audio_buf) > MAX_BUF:
                audio_buf = audio_buf[-MAX_BUF:]

            now = time.time()
            if len(audio_buf) == MAX_BUF and (now - last_check >= 0.06):
                last_check = now
                raw = np.frombuffer(audio_buf, dtype=np.int16).astype(np.float32) / 32768.0
                raw = raw - np.mean(raw)
                tensor = torch.from_numpy(raw).unsqueeze(0).to(device_torch)

                with torch.no_grad():
                    mels = feat_extractor(tensor)
                    logits = kws_model(mels)
                    kw_conf = float(F.softmax(logits, dim=-1)[0][0])

                rms = np.sqrt(np.mean(raw ** 2))
                bars = int(min(12, rms * 60))
                meter = '#' * bars + '-' * (12 - bars)
                print(f"  [Standby - Say 'Khus Khus'] Mic: [{meter}] Wake Conf: {kw_conf*100:4.1f}%", end="\r", flush=True)

                if kw_conf >= 0.40:
                    print('\n\n' + '#' * 65)
                    print(f'  ⚡ [WAKE DETECTED!] "KHUS KHUS" (Confidence: {kw_conf*100:.1f}%)')
                    print('  💬 Voice Assistant Active! (Say "shutdown" to stop)')
                    print('#' * 65)
                    assistant.tts.speak("Yes, I am listening.", block=True)
                    time.sleep(0.1)

                    # Flush mic queue after greeting so mic doesn't hear greeting
                    while not audio_queue.empty():
                        try:
                            audio_queue.get_nowait()
                        except Exception:
                            pass

                    # --- MULTI-TURN CONVERSATION LOOP ---
                    # Keeps listening for questions without asking for 'Khus Khus' again until 'shutdown' is said!
                    while True:
                        print("\n[*] 🔴 Listening for question (stops automatically when you finish speaking)...")
                        q_pcm = collect_speech_until_silence(decimate, silence_duration=0.85, inactivity_timeout=12.0)

                        if not q_pcm or len(q_pcm) < 6000:
                            print("\n[⏱️] Inactivity timeout: No speech detected for 12 seconds.")
                            assistant.tts.speak("No speech heard. Returning to standby mode. Say Khus Khus to wake me.", block=True)
                            break

                        t_stt_0 = time.perf_counter()
                        print("\n[*] Transcribing your question with Groq Whisper Cloud API...")
                        stt_res = stt_engine.transcribe(q_pcm)
                        q_text = stt_res.get("text", "").strip()
                        stt_ms = stt_res.get("latency_ms", (time.perf_counter() - t_stt_0) * 1000.0)
                        stt_engine_name = stt_res.get("engine", "Groq Cloud Whisper")
                        print(f"[*] Transcribed in {stt_ms:.1f} ms via {stt_engine_name}!")

                        if not q_text:
                            print("[-] No question heard.")
                            assistant.tts.speak("I didn't catch that. Please ask again, or say shutdown to exit.", block=True)
                            continue

                        print(f"\n[🎙️ Question]: \"{q_text}\"")

                        # Check for shutdown phrase
                        q_clean = q_text.lower().replace(".", "").replace("!", "").strip()
                        shutdown_words = ("shutdown", "shut down", "exit", "turn off", "power off", "go to sleep", "sleep now", "stop listening", "goodbye", "bye", "quit")
                        if any(sw in q_clean for sw in shutdown_words):
                            print("\n" + "=" * 65)
                            print("  🛑 [SHUTDOWN DETECTED] Ending Voice Assistant conversation.")
                            print("=" * 65)
                            farewell = "Shutting down voice assistant. Say Khus Khus to wake me again. Goodbye!"
                            print(f"  📝 [TEXT] Assistant Reply: \"{farewell}\"")
                            print(f"  🔊 [SPEECH] Spoken aloud via TTS")
                            print("=" * 65 + "\n")
                            assistant.tts.speak(farewell, block=True)
                            break

                        # Process command: display TEXT and speak SPEECH
                        assistant.process_command_text(q_text, block_speech=True)

                        # Flush mic queue so assistant does not hear its own TTS output
                        while not audio_queue.empty():
                            try:
                                audio_queue.get_nowait()
                            except Exception:
                                pass

                        print("\n[💬 Assistant Ready]: Still listening for your next question... (Say 'shutdown' to exit)")

                    print("\n[+] Resuming standby listening for 'Khus Khus'...\n")
                    audio_buf.clear()
                    while not audio_queue.empty():
                        try:
                            audio_queue.get_nowait()
                        except Exception:
                            pass


def main():
    parser = argparse.ArgumentParser(description="Test Voice Assistant on Laptop Microphone")
    parser.add_argument("--mode", choices=["wake", "direct", "diag"], default="wake",
                        help="'wake' (first wake word 'Khus Khus', then voice assistant), 'direct' (press enter and speak), or 'diag' (quick diagnostic test)")
    parser.add_argument("--device", type=int, default=None, help="Input microphone device index")
    args = parser.parse_args()

    # Detect laptop mic
    if args.device is None:
        device, rate = pick_input_device()
        if device is None:
            print("[-] No working microphone found. Check sound settings.")
            return
    else:
        device, rate = args.device, supported_rate(args.device)

    dev_name = sd.query_devices(device)['name']
    decimate = Decimator(rate // TARGET_RATE)
    print("=" * 65)
    print("  🎤 LAPTOP MICROPHONE INITIALIZED")
    print("=" * 65)
    print(f"  Device   : [{device}] {dev_name}")
    print(f"  Rate     : {rate} Hz -> Resampled to {TARGET_RATE} Hz")
    print(f"  Test Mode: {args.mode.upper()}")
    print("=" * 65)

    assistant = VoiceAssistant()

    if args.mode == "diag":
        run_quick_diagnostics(assistant)
    elif args.mode == "wake":
        run_wake_word_test(assistant, device, rate, decimate)
    else:
        run_direct_voice_test(assistant, device, rate, decimate)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nTest terminated.")
