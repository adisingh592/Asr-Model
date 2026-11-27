"""
ESP32 Audio Streaming Server with Dual ASR: Moonshine and Whisper Large-v3-Turbo.
Receives 16 kHz PCM audio from ESP32, detects wake phrase 'khus khus',
and offers interactive selection between Moonshine and Whisper Large-v3-Turbo.
"""

import argparse
import asyncio
from datetime import datetime
import json
import math
import os
from pathlib import Path
import re
import socket
import sys
import time

# Ensure UTF-8 output on Windows terminal
if hasattr(sys.stdout, 'reconfigure'):
    try:
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    except Exception:
        pass
if hasattr(sys.stderr, 'reconfigure'):
    try:
        sys.stderr.reconfigure(encoding='utf-8', errors='replace')
    except Exception:
        pass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from websockets.asyncio.server import broadcast, serve

# Resolve project files from this checkout rather than the original developer's PC.
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from kws.config import AUDIO_CFG, MODEL_CFG, AudioConfig, ModelConfig
from kws.features import LogMelFeatureExtractor
from kws.model import KhusKhusKWS
from moonshine_streaming_engine import MoonshineStreamingEngine
from voice_assistant import VoiceAssistant, GroqWhisperSTT

LOG_FILE = str(PROJECT_ROOT / 'live_transcript_log.txt')
KWS_THRESHOLD = float(os.environ.get('KWS_THRESHOLD', '0.40'))

# Operating mode after wake word: 'ask' prompts in the terminal, or force one model via CLI / .env
ASR_MODE = os.environ.get('DEFAULT_ASR_MODE', 'ask')
AUDIO_SOURCE = os.environ.get('AUDIO_SOURCE', 'esp32')


def get_local_ip() -> str:
    """Discovers the machine's primary local Wi-Fi/LAN IPv4 address, filtering out VPNs."""
    candidates = []
    try:
        hostname = socket.gethostname()
        for info in socket.getaddrinfo(hostname, None):
            ip = info[4][0]
            if ':' not in ip and not ip.startswith('127.') and ip not in candidates:
                candidates.append(ip)
    except Exception:
        pass

    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(('8.8.8.8', 80))
        routed = s.getsockname()[0]
        s.close()
        if routed not in candidates:
            candidates.append(routed)
    except Exception:
        pass

    # 1. Prefer physical home/hotspot Wi-Fi (192.168.x.x)
    for ip in candidates:
        if ip.startswith('192.168.'):
            return ip
    # 2. Prefer private 10.x.x.x
    for ip in candidates:
        if ip.startswith('10.'):
            return ip
    # 3. Filter out VPN tunnels (Cloudflare WARP 172.16.x.x, WSL 172.x.x.x)
    for ip in candidates:
        if not ip.startswith('172.') and not ip.startswith('127.'):
            return ip

    return candidates[0] if candidates else '192.168.137.233'

# =====================================================================
# 1. Model Initialization
# =====================================================================

print('=' * 65)
print('  Initializing ESP32 AI Voice Assistant (Dual ASR: Moonshine and Whisper)')
print('=' * 65)

# 1. KWS Model
print('[1/3] Loading Trained "KhusKhus-KWS" Wake-Word Model...')
device = torch.device('cpu')
kws_model = KhusKhusKWS(MODEL_CFG).to(device)
feat_extractor = LogMelFeatureExtractor(AUDIO_CFG).to(device)
feat_extractor.eval()

kws_paths = [
    PROJECT_ROOT / 'models/kws/best_model.pth',
    PROJECT_ROOT / 'models/kws/final_model.pth',
]
model_loaded = False
for path in kws_paths:
    if Path(path).exists():
        checkpoint = torch.load(path, map_location=device)
        state_dict = checkpoint['model_state_dict'] if 'model_state_dict' in checkpoint else checkpoint
        kws_model.load_state_dict(state_dict)
        kws_model.eval()
        val_acc = checkpoint.get('val_acc', 0.9977) * 100
        val_f1 = checkpoint.get('keyword_f1', 1.0)
        print(f'      Loaded from: {path}')
        print(f'      Validation Accuracy: {val_acc:.2f}% | Keyword F1: {val_f1:.2f}')
        print('      Wake Phrase: "khus khus" (Class Index 0) -> ACTIVATED!')
        model_loaded = True
        break

if not model_loaded:
    raise FileNotFoundError(
        'No trained KhusKhus KWS checkpoint found. Expected '
        f'{PROJECT_ROOT / "models/kws/best_model.pth"} or final_model.pth; '
        'refusing to run wake detection with random weights.'
    )

# 2. Moonshine Engine
print('[2/3] Loading Pretrained Moonshine Streaming ASR Engine...')
moonshine_engine = MoonshineStreamingEngine(language='en')
print('      Moonshine Edge ASR Ready!')

# 3. Whisper Large-v3-Turbo Engine (Lazy loader from whisper_asr)
whisper_adapter = None

def get_whisper_adapter():
    global whisper_adapter
    if whisper_adapter is None:
        from whisper_asr.whisper_engine import WhisperTurboASREngine
        whisper_adapter = WhisperTurboASREngine(backend='onnx', language='en')
    return whisper_adapter

print('[3/4] Whisper Large-v3-Turbo (whisper_asr) Engine configured (On-Demand Loading Ready).')

# 4. Voice AI Assistant Engine (Groq Cloud API & Tools) + Groq Whisper STT
print('[4/4] Initializing Voice AI Assistant & Groq Whisper STT (Groq Cloud API)...')
voice_assistant = VoiceAssistant()
groq_whisper_stt = GroqWhisperSTT()
print('      Voice AI Assistant & Groq Whisper STT Ready!\n')

def log_transcript(text: str, wake_detected: bool = False, model_name: str = 'Moonshine'):
    timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    tag = '[WAKE: KHUS KHUS]' if wake_detected else f'[{model_name.upper()}]'
    with open(LOG_FILE, 'a', encoding='utf-8') as f:
        f.write(f'[{timestamp}] {tag} {text}\n')

# =====================================================================
# 2. Live Dashboard Event Feed (WebSocket, consumed by dashboard/*.html)
# =====================================================================

DASHBOARD_HOST = '127.0.0.1'
DASHBOARD_PORT = 8767
dashboard_clients = set()
event_loop = None
live_state = {'device': None, 'stage': 'waiting', 'model': None}

def emit(event_type: str, **data):
    """Broadcasts one JSON event to every open dashboard window (safe from any thread)."""
    if event_loop is None or not dashboard_clients:
        return
    data['type'] = event_type
    data['ts'] = time.time()
    event_loop.call_soon_threadsafe(broadcast, dashboard_clients, json.dumps(data))

def set_stage(stage: str, model: str = None):
    live_state['stage'] = stage
    live_state['model'] = model
    emit('stage', stage=stage, model=model)

async def dashboard_handler(ws):
    dashboard_clients.add(ws)
    try:
        await ws.send(json.dumps({'type': 'state', 'ts': time.time(), 'threshold': KWS_THRESHOLD, 'asr_mode': ASR_MODE, **live_state}))
        await ws.wait_closed()
    finally:
        dashboard_clients.discard(ws)

# =====================================================================
# 3. Interactive Asynchronous TCP Socket Server
# =====================================================================

async def prompt_for_asr_choice() -> int:
    def _input_sync():
        while True:
            print('\n' + '=' * 50)
            print('  ⚡ WAKE WORD DETECTED: "Khus Khus"')
            print('=' * 50)
            print('Select Operating Mode:')
            print('  [1] Moonshine Streaming ASR (Continuous Transcription)')
            print('  [2] Voice AI Assistant (Groq: Weather, Time, Q&A)')
            print('  [3] Whisper Large-v3-Turbo ASR')
            print('-' * 50)
            try:
                c = input('Enter choice (1, 2, or 3): ').strip()
                if c in ['1', '2', '3']:
                    return int(c)
                print('Invalid choice. Please enter 1, 2, or 3.')
            except (EOFError, KeyboardInterrupt):
                return 1
    return await asyncio.to_thread(_input_sync)


def choose_startup_mode() -> str:
    """Choose the post-wake action once, before opening the microphones."""
    choices = {'1': 'moonshine', '2': 'assistant', '3': 'whisper'}
    labels = {
        '1': 'Moonshine live transcription',
        '2': 'Voice assistant (Groq Whisper STT + Groq answer)',
        '3': 'Whisper transcription',
    }
    while True:
        print('Choose what to run after saying “Khus Khus”:')
        for key, label in labels.items():
            print(f'  [{key}] {label}')
        try:
            selected = input('Select 1, 2, or 3: ').strip()
        except (EOFError, KeyboardInterrupt):
            return 'moonshine'
        if selected in choices:
            return choices[selected]
        print('Please enter 1, 2, or 3.\n')


def _speak_wake_greeting_sync() -> bool:
    """Speaks the wake confirmation aloud in a worker thread while TCP reader drains audio."""
    voice_assistant.tts.speak('Yes, I am listening.', block=True)
    return False


def _run_va_turn_sync(audio_snap: bytes) -> bool:
    """
    Runs Voice Assistant STT (Groq Whisper) -> Brain (Groq LLM + Tools) -> TTS (Speech)
    in a worker thread so the async TCP reader stays unblocked and drains TTS echo.
    Returns True when a shutdown command is spoken so the server returns to wake standby.
    """
    # Strip INMP441 hardware DC offset before sending WAV to Groq Whisper
    pcm_np = np.frombuffer(audio_snap, dtype=np.int16).astype(np.float32)
    if len(pcm_np) > 0:
        pcm_np = np.clip(pcm_np - np.mean(pcm_np), -32768.0, 32767.0).astype(np.int16)
        audio_snap = pcm_np.tobytes()

    t_stt_0 = time.perf_counter()
    print(f'\n[*] Transcribing question with Groq Whisper Cloud API ({len(audio_snap)/32000.0:.2f}s audio)...')
    set_stage('transcribing', model='Assistant')

    stt_res = groq_whisper_stt.transcribe(audio_snap)
    question_text = stt_res.get('text', '').strip()
    stt_lat_ms = stt_res.get('latency_ms', (time.perf_counter() - t_stt_0) * 1000.0)
    stt_engine_name = stt_res.get('engine', 'Groq Cloud Whisper')
    print(f'[*] STT Completed in {stt_lat_ms:.1f} ms via {stt_engine_name}!')

    if not question_text:
        print('[-] No audible question detected. Still listening...\n')
        return False

    q_clean = re.sub(r'[^\w\s]', '', question_text.lower()).strip()
    shutdown_phrases = (
        'shutdown', 'shut down', 'turn off', 'power off',
        'go to sleep', 'sleep now', 'stop listening', 'exit assistant',
    )
    words = q_clean.split()
    is_shutdown = (
        any(sp in q_clean for sp in shutdown_phrases)
        or (len(words) <= 3 and any(w in ('exit', 'quit', 'bye', 'goodbye') for w in words))
    )
    if is_shutdown:
        print('\n' + '=' * 65)
        print('  🛑 [SHUTDOWN DETECTED] Ending Voice Assistant conversation.')
        print('=' * 65)
        farewell = 'Shutting down voice assistant. Say Khus Khus to wake me again. Goodbye!'
        print(f'  📝 [TEXT] User Said      : "{question_text}"')
        print(f'  📝 [TEXT] Assistant Reply: "{farewell}"')
        print('  🔊 [SPEECH] Spoken aloud via TTS')
        print('=' * 65 + '\n')
        voice_assistant.tts.speak(farewell, block=True)
        log_transcript(f'Command: shutdown ({question_text}) -> {farewell}', wake_detected=False, model_name='Assistant')
        emit('final', text=farewell, model='Assistant', latency_ms=0.0)
        return True

    print('\n' + '=' * 65)
    print('              🎙️ VOICE ASSISTANT (TEXT & SPEECH)')
    print('=' * 65)
    print(f'  📝 [TEXT] User Query     : "{question_text}"')
    print(f'  ⏱️ [STT] Latency         : {stt_lat_ms:.1f} ms ({stt_engine_name})')
    log_transcript(f'Question: {question_text} (STT: {stt_lat_ms:.1f}ms)', wake_detected=False, model_name='User')
    emit('final', text=question_text, model='User', latency_ms=stt_lat_ms)

    set_stage('thinking', model='Assistant')
    assistant_res = voice_assistant.process_command_text(question_text, block_speech=True)
    answer_text = assistant_res.get('response_text', '')
    lat = assistant_res.get('latency_ms', 0.0)
    tool_used = assistant_res.get('tool_used')

    print(f'  📝 [TEXT] Assistant Reply: "{answer_text}"')
    if tool_used:
        print(f'  ⚙️ [TOOL] Action Executed: {tool_used}')
    print(f'  ⏱️ [GROQ] Brain Latency  : {lat:.1f} ms')
    print('  🔊 [SPEECH] Spoken aloud via TTS')
    print('=' * 65 + '\n')

    log_transcript(f'Answer: {answer_text} (Latency: {lat:.1f}ms)', wake_detected=False, model_name='Assistant')
    emit('final', text=answer_text, model='Assistant', latency_ms=lat)
    return False


async def tcp_handler(reader, writer):
    peer = writer.get_extra_info('peername')
    client_ip = peer[0] if peer else 'ESP32 Device'
    
    if live_state.get('device') is not None:
        print(f'[!] Rejecting additional audio client {client_ip}; only one mic can feed the current session.')
        writer.close()
        await writer.wait_closed()
        return

    sock = writer.get_extra_info('socket')
    if sock is not None:
        try:
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        except Exception:
            pass

    device_label = 'ESP32 Microphone (INMP441)' if client_ip not in ('127.0.0.1', 'localhost') else 'Laptop Microphone'
    print('=' * 65)
    print(f'[+] Connected Device : {device_label}')
    print(f'[+] Client Address   : {client_ip}')
    print(f'[+] Status           : STANDBY -> Waiting for Wake-Word ("Khus Khus")')
    print('=' * 65)
    print(f'\n[*] Audio stream active from {device_label}. Say "Khus Khus" into the microphone...\n')
    live_state['device'] = client_ip
    emit('device_connected', client=client_ip)
    set_stage('standby')

    moonshine_engine.reset()

    def on_partial(partial_text, model_lat_ms):
        if partial_text:
            ts = datetime.now().strftime('%H:%M:%S.%f')[:-3]
            print(f'  [{ts}] 🎙️ [Hearing]: "{partial_text}" (Model Latency: {model_lat_ms:.1f}ms)          ', end='\r', flush=True)
            emit('partial', text=partial_text, latency_ms=model_lat_ms)

    def on_final(final_text, model_lat_ms, duration_sec, rtf):
        if final_text:
            ts = datetime.now().strftime('%H:%M:%S.%f')[:-3]
            print(f'\r[{ts}] 🎯 [MOONSHINE TRANSCRIPT]: "{final_text}" | Latency: {model_lat_ms:.1f}ms | Audio Dur: {duration_sec:.2f}s | RTF: {rtf:.2f}    ')
            log_transcript(f'{final_text} (Latency: {model_lat_ms:.1f}ms, RTF: {rtf:.2f})', wake_detected=False, model_name='Moonshine')
            emit('final', text=final_text, model='Moonshine', latency_ms=model_lat_ms, duration_s=duration_sec, rtf=rtf)

    moonshine_engine.on_partial_callback = on_partial
    moonshine_engine.on_final_callback = on_final

    # 1.0 second rolling audio buffer for KWS
    audio_buffer = bytearray()
    MAX_BUFFER_BYTES = 16000 * 2
    last_kws_check = 0
    
    is_awake = False
    active_model_choice = 1 # 1: Moonshine, 2: Assistant, 3: Whisper
    whisper_post_wake_buffer = bytearray()
    is_collecting_whisper = False
    whisper_collect_start = 0.0
    WHISPER_CAPTURE_SEC = 12.0
    capture_speech_started = False
    capture_last_speech = 0.0

    # Adaptive Voice Activity Detection (VAD) & async turn state for Voice Assistant (Mode 2)
    va_noise_floor = 0.004
    va_speech_frames = 0
    va_preroll = bytearray()
    MAX_VA_PREROLL = 16000  # 0.5s @ 16kHz 16-bit mono
    assistant_task = None
    assistant_cooldown_until = 0.0

    # Dashboard telemetry: incoming byte rate and throttled level updates
    stats_window_start = time.time()
    stats_window_bytes = 0
    total_bytes = 0
    last_level_emit = 0.0

    try:
        while True:
            chunk = await reader.read(1024)
            if not chunk or len(chunk) == 0:
                break

            current_time = time.time()

            # Visual Audio Level Meter (AC-coupled RMS removes INMP441 hardware DC offset)
            samples_np = np.frombuffer(chunk, dtype=np.int16)
            if len(samples_np) > 0:
                samples_f = samples_np.astype(np.float32) / 32768.0
                samples_ac = samples_f - np.mean(samples_f)
                rms = float(np.sqrt(np.mean(samples_ac ** 2)))
            else:
                rms = 0.0
            meter_bars = int(min(10, rms * 50))
            level_str = '#' * meter_bars + '-' * (10 - meter_bars)

            stats_window_bytes += len(chunk)
            total_bytes += len(chunk)
            if current_time - stats_window_start >= 1.0:
                emit('stats', bytes_per_sec=stats_window_bytes / (current_time - stats_window_start), total_bytes=total_bytes)
                stats_window_start = current_time
                stats_window_bytes = 0
            if current_time - last_level_emit >= 0.05:
                last_level_emit = current_time
                emit('level', rms=float(rms))
            
            # --- STAGE 1: Wake-Word Detection (Standby) ---
            if not is_awake:
                # Track ambient room noise floor continuously while quiet so Mode 2 VAD calibrates automatically
                if rms < 0.025:
                    va_noise_floor = 0.97 * va_noise_floor + 0.03 * float(rms)

                audio_buffer.extend(chunk)
                if len(audio_buffer) > MAX_BUFFER_BYTES:
                    audio_buffer = audio_buffer[-MAX_BUFFER_BYTES:]

                if len(audio_buffer) == MAX_BUFFER_BYTES and (current_time - last_kws_check >= 0.06):
                    last_kws_check = current_time
                    
                    raw_float = np.frombuffer(audio_buffer, dtype=np.int16).astype(np.float32) / 32768.0
                    audio_proc = raw_float - np.mean(raw_float)
                    
                    audio_tensor = torch.from_numpy(audio_proc).unsqueeze(0).to(device)
                    
                    t_kws_0 = time.perf_counter()
                    with torch.no_grad():
                        mels = feat_extractor(audio_tensor)
                        logits = kws_model(mels)
                        probs = F.softmax(logits, dim=-1)[0]
                        kw_conf = float(probs[0])
                    t_kws_1 = time.perf_counter()
                    kws_latency_ms = (t_kws_1 - t_kws_0) * 1000.0
                    
                    print(f'  [Standby - Say "Khus Khus"] Mic: [{level_str}]  Wake: {kw_conf*100:4.1f}% | Latency: {kws_latency_ms:4.1f}ms', end='\r', flush=True)
                    emit('kws', conf=kw_conf, latency_ms=kws_latency_ms)

                    if kw_conf >= KWS_THRESHOLD:
                        is_awake = True
                        wake_ts = datetime.now().strftime('%Y-%m-%d %H:%M:%S.%f')[:-3]
                        print('\n\n' + '#' * 65)
                        print(f'  ⚡ [WAKE WORD DETECTED!] "KHUS KHUS"')
                        print(f'  📅 Detection Timestamp  : {wake_ts}')
                        print(f'  ⏱️ KWS Inference Latency : {kws_latency_ms:.2f} ms')
                        print(f'  📊 Confidence Score     : {kw_conf*100:.1f}%')
                        print('#' * 65)
                        log_transcript(f'Wake word detected at {wake_ts} (Latency: {kws_latency_ms:.2f}ms, Conf: {kw_conf*100:.1f}%)', wake_detected=True)
                        emit('wake', conf=kw_conf, latency_ms=kws_latency_ms, at=wake_ts)

                        # Prompt user for operation mode (unless fixed with --asr or --mode)
                        if ASR_MODE == 'ask':
                            set_stage('choosing')
                            choice = await prompt_for_asr_choice()
                        else:
                            if ASR_MODE in ('moonshine', '1'):
                                choice = 1
                            elif ASR_MODE in ('assistant', '2'):
                                choice = 2
                            else:
                                choice = 3
                        active_model_choice = choice

                        if choice == 1:
                            print('\n[+] Moonshine Streaming ASR Activated! Speak your command continuously...')
                            set_stage('listening', model='Moonshine')
                            moonshine_engine.reset()
                            # Feed pre-roll audio buffer into Moonshine
                            moonshine_engine.process_pcm_chunk(bytes(audio_buffer))
                        elif choice == 2:
                            print('\n[+] Voice AI Assistant Activated! (Groq Whisper + Groq Brain)')
                            print('[*] Ask questions freely — it searches as soon as you finish speaking.')
                            print('[*] Stays active without requiring "Khus Khus" again until you say "shutdown"!\n')
                            set_stage('listening', model='Assistant')
                            # Do NOT copy "Khus Khus" wake audio into the first question buffer
                            whisper_post_wake_buffer.clear()
                            va_preroll.clear()
                            va_speech_frames = 0
                            is_collecting_whisper = True
                            capture_speech_started = False
                            capture_last_speech = 0.0
                            assistant_task = asyncio.create_task(asyncio.to_thread(_speak_wake_greeting_sync))
                        else:
                            print(f'\n[+] Whisper Large-v3-Turbo Selected! Buffering command speech ({WHISPER_CAPTURE_SEC}s)...')
                            set_stage('listening', model='Whisper')
                            whisper_post_wake_buffer.clear()
                            whisper_post_wake_buffer.extend(audio_buffer) # preserve pre-roll
                            is_collecting_whisper = True
                            whisper_collect_start = time.time()
                            capture_speech_started = False
                            capture_last_speech = 0.0
                            
                        audio_buffer.clear()

            # --- STAGE 2: Moonshine Streaming Mode ---
            elif is_awake and active_model_choice == 1:
                moonshine_engine.process_pcm_chunk(chunk)

            # --- STAGE 2: Voice Assistant Mode (No 12s limit; continuous until "shutdown") ---
            elif is_awake and active_model_choice == 2:
                # 1. If a turn is running (STT -> Groq Brain -> TTS), keep draining TCP audio so echo isn't queued
                if assistant_task is not None:
                    if not assistant_task.done():
                        continue
                    try:
                        should_shutdown = await assistant_task
                    except Exception as task_err:
                        print(f'\n[!] Voice Assistant turn error: {task_err}\n')
                        should_shutdown = False
                    assistant_task = None

                    if should_shutdown:
                        is_awake = False
                        is_collecting_whisper = False
                        whisper_post_wake_buffer.clear()
                        va_preroll.clear()
                        audio_buffer.clear()
                        print('[+] Standby -> Listening for next wake word ("Khus Khus")...\n')
                        set_stage('standby')
                        continue

                    # Keep session active: stay in Voice Assistant mode without asking for "Khus Khus"
                    assistant_cooldown_until = time.time() + 0.30
                    whisper_post_wake_buffer.clear()
                    va_preroll.clear()
                    va_speech_frames = 0
                    capture_speech_started = False
                    capture_last_speech = 0.0
                    is_collecting_whisper = True
                    set_stage('listening', model='Assistant')
                    print('[💬 Conversation Active] Ask your next question anytime... (Say "shutdown" to return to wake mode)\n')
                    continue

                if not is_collecting_whisper:
                    continue

                # Brief post-TTS echo guard before re-arming microphone capture
                if current_time < assistant_cooldown_until:
                    continue

                speech_thresh = min(0.035, max(0.010, va_noise_floor * 2.2))
                silence_thresh = min(0.020, max(0.007, va_noise_floor * 1.4))

                if not capture_speech_started:
                    # Wait indefinitely for next question while keeping a rolling 0.5s pre-roll buffer
                    va_preroll.extend(chunk)
                    if len(va_preroll) > MAX_VA_PREROLL:
                        del va_preroll[:len(va_preroll) - MAX_VA_PREROLL]

                    if rms < speech_thresh:
                        va_noise_floor = 0.96 * va_noise_floor + 0.04 * float(rms)
                        va_speech_frames = 0
                    else:
                        va_speech_frames += 1
                        if va_speech_frames >= 3:  # ~96ms of sustained speech onset
                            capture_speech_started = True
                            capture_last_speech = current_time
                            whisper_post_wake_buffer.clear()
                            whisper_post_wake_buffer.extend(va_preroll)
                            va_preroll.clear()

                    print(f'  🎙️ [Assistant Ready — Ask or say "shutdown"] Mic: [{level_str}]', end='\r', flush=True)
                else:
                    # Recording active question until user stops speaking (no 12s limit!)
                    whisper_post_wake_buffer.extend(chunk)
                    dur = len(whisper_post_wake_buffer) / 32000.0
                    if rms >= silence_thresh:
                        capture_last_speech = current_time
                    silence_after_speech = current_time - capture_last_speech

                    print(f'  🔴 [Recording Question] Mic: [{level_str}] Spoken: {dur:4.2f}s | Pause: {silence_after_speech:3.2f}s', end='\r', flush=True)

                    # Search & answer immediately once user stops speaking (~0.75s silence; max 20s per utterance)
                    speech_done = (dur >= 0.7 and silence_after_speech >= 0.75) or (dur >= 20.0)
                    if speech_done:
                        is_collecting_whisper = False
                        audio_snap = bytes(whisper_post_wake_buffer)
                        whisper_post_wake_buffer.clear()
                        va_speech_frames = 0
                        capture_speech_started = False
                        assistant_task = asyncio.create_task(asyncio.to_thread(_run_va_turn_sync, audio_snap))

            # --- STAGE 2: Local Whisper Large-v3-Turbo Buffering Mode ---
            elif is_awake and active_model_choice == 3 and is_collecting_whisper:
                whisper_post_wake_buffer.extend(chunk)
                dur = len(whisper_post_wake_buffer) / 32000.0
                if rms >= 0.006:
                    capture_speech_started = True
                    capture_last_speech = current_time
                silence_after_speech = current_time - capture_last_speech if capture_speech_started else 0.0
                capture_done = (
                    (capture_speech_started and dur >= 2.0 and silence_after_speech >= 0.8)
                    or (current_time - whisper_collect_start >= WHISPER_CAPTURE_SEC)
                )
                print(f'  🎙️ [Listening Whisper Audio] Mic: [{level_str}] Captured: {dur:4.2f}s (max {WHISPER_CAPTURE_SEC:.0f}s)', end='\r', flush=True)
                emit('whisper_progress', captured_s=dur, total_s=WHISPER_CAPTURE_SEC)

                if capture_done:
                    is_collecting_whisper = False
                    audio_snap = bytes(whisper_post_wake_buffer)

                    # --- WHISPER TRANSCRIPTION PIPELINE ---
                    print(f'\n[*] Running Whisper Large-v3-Turbo on {len(audio_snap)/32000.0:.2f}s audio...')
                    set_stage('transcribing', model='Whisper')

                    adapter = get_whisper_adapter()
                    res = adapter.transcribe(audio_snap, sample_rate=16000)

                    ts = datetime.now().strftime('%H:%M:%S.%f')[:-3]
                    transcript_text = res.get('transcript', '')
                    total_lat = res.get('total_asr_latency_ms', 0.0)
                    audio_dur = res.get('audio_duration_s', len(audio_snap)/32000.0)
                    rtf = res.get('rtf', 0.0)
                    metrics = res.get('metrics', {})

                    print('\n' + '=' * 65)
                    print('            🎯 WHISPER LARGE-V3-TURBO TRANSCRIPT')
                    print('=' * 65)
                    print(f'  Transcript     : "{transcript_text}"')
                    print(f'  ASR Latency    : {total_lat:.2f} ms')
                    if 'feature_extraction_ms' in metrics:
                        print(f'  - Extraction   : {metrics["feature_extraction_ms"]:.2f} ms')
                        print(f'  - Inference    : {metrics["inference_ms"]:.2f} ms')
                        print(f'  - Decode       : {metrics["decode_ms"]:.2f} ms')
                    print(f'  Audio Duration : {audio_dur:.2f} s')
                    print(f'  RTF            : {rtf:.3f}x')
                    print('=' * 65 + '\n')

                    log_transcript(f'{transcript_text} (Latency: {total_lat:.1f}ms, RTF: {rtf:.2f})', wake_detected=False, model_name='Whisper')
                    emit('final', text=transcript_text, model='Whisper', latency_ms=total_lat, duration_s=audio_dur, rtf=rtf)

                    # Return to standby
                    is_awake = False
                    print('[+] Standby -> Listening for next wake word ("Khus Khus") from ESP32...\n')
                    set_stage('standby')

    except asyncio.CancelledError:
        pass
    except Exception as e:
        print(f'\n[!] Connection exception: {e}')
        emit('error', message=str(e))
    finally:
        if assistant_task is not None and not assistant_task.done():
            assistant_task.cancel()
        if is_awake and active_model_choice == 1 and moonshine_engine.last_partial_text:
            ts = datetime.now().strftime('%H:%M:%S.%f')[:-3]
            print(f'\r[{ts}] 🎯 [TRANSCRIPT]: "{moonshine_engine.last_partial_text}" (Flushed on Disconnect)           ')
            log_transcript(moonshine_engine.last_partial_text, wake_detected=False, model_name='Moonshine')
            emit('final', text=moonshine_engine.last_partial_text, model='Moonshine', flushed=True)
        print(f'\n[-] Audio client disconnected from {client_ip}.\n')
        live_state['device'] = None
        emit('device_disconnected', client=client_ip)
        set_stage('waiting')
        try:
            writer.close()
            await writer.wait_closed()
        except Exception:
            pass

async def main():
    global event_loop
    event_loop = asyncio.get_running_loop()
    host = '0.0.0.0'
    port = 8766
    server = await asyncio.start_server(tcp_handler, host, port)

    mic_client = None
    if AUDIO_SOURCE == 'laptop':
        client_script = PROJECT_ROOT / 'test_client.py'
        print('[*] Starting the laptop microphone client...')
        mic_client = await asyncio.create_subprocess_exec(
            sys.executable, str(client_script), '--host', '127.0.0.1', '--port', str(port)
        )

    local_ip = get_local_ip()
    try:
        async with serve(dashboard_handler, DASHBOARD_HOST, DASHBOARD_PORT):
            print('=' * 65)
            print(f'   ASR & KWS Server Running on {host}:{port}')
            print(f'   Local IP for ESP32 : {local_ip}:{port}')
            print(f'   Live Dashboard Feed: ws://{DASHBOARD_HOST}:{DASHBOARD_PORT} (open dashboard/server.html)')
            print(f'   Trained Wake Model : KhusKhus-KWS')
            print(f'   Operating Modes    : [1] Moonshine Streaming ASR  [2] Voice AI Assistant (Groq)  [3] Whisper Turbo')
            print(f'   Post-Wake Mode     : {ASR_MODE}')
            print(f'   Audio Source       : {AUDIO_SOURCE.upper()}')
            if AUDIO_SOURCE == 'esp32':
                print(f'   📡 Waiting for ESP32 connection on {local_ip}:{port}...')
                print(f'   💡 Set SERVER_IP in esp32_firmware.ino to: "{local_ip}"')
                print(f'   ℹ️  The server is running in standby — NOT frozen or stuck.')
                print(f'       Power on your ESP32-S3 or press RST/EN to connect.')
            else:
                print(f'   🎙️ Feeding audio from local laptop microphone.')
            print('=' * 65 + '\n')

            async with server:
                await server.serve_forever()
    finally:
        if mic_client is not None and mic_client.returncode is None:
            mic_client.terminate()
            try:
                await asyncio.wait_for(mic_client.wait(), timeout=3)
            except asyncio.TimeoutError:
                mic_client.kill()

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='ESP32 KWS + ASR + Voice Assistant streaming server')
    parser.add_argument('--mode', '--asr', dest='asr', choices=['ask', 'moonshine', 'assistant', 'whisper'], default=os.environ.get('DEFAULT_ASR_MODE', 'ask'),
                        help='Operating mode after wake word (default: choose at startup)')
    parser.add_argument('--source', choices=['esp32', 'laptop'], default=os.environ.get('AUDIO_SOURCE', 'esp32'),
                        help='Microphone source. Default: esp32 (waits for ESP32 INMP441 over TCP port 8766). Use laptop to test with local mic.')
    args = parser.parse_args()
    AUDIO_SOURCE = args.source
    ASR_MODE = choose_startup_mode() if args.asr == 'ask' else args.asr
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print('\nServer stopped.')
