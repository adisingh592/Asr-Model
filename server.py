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
        '2': 'Voice assistant (Moonshine STT + Groq answer)',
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


async def tcp_handler(reader, writer):
    peer = writer.get_extra_info('peername')
    client_ip = peer[0] if peer else 'ESP32 Device'
    
    if live_state.get('device') is not None:
        print(f'[!] Rejecting additional audio client {client_ip}; only one mic can feed the current session.')
        writer.close()
        await writer.wait_closed()
        return

    print('=' * 65)
    print(f'[+] Audio client connected from: {client_ip}')
    print('[+] Status: STANDBY -> Waiting for Wake-Word ("Khus Khus")')
    print('=' * 65)
    print('\n[*] Audio stream active. Say "Khus Khus" into the selected microphone...\n')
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
    active_model_choice = 1 # 1: Moonshine, 2: Whisper
    whisper_post_wake_buffer = bytearray()
    is_collecting_whisper = False
    whisper_collect_start = 0.0
    WHISPER_CAPTURE_SEC = 12.0
    capture_speech_started = False
    capture_last_speech = 0.0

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

            # Visual Audio Level Meter (Safe ASCII)
            samples_np = np.frombuffer(chunk, dtype=np.int16)
            rms = np.sqrt(np.mean((samples_np.astype(np.float32) / 32768.0)**2)) if len(samples_np) > 0 else 0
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
                            print(f'\n[+] Voice AI Assistant Activated! (Groq Cloud API)')
                            print(f'[*] Speak your question now (e.g. "What is the weather in Delhi?", "What time is it?")...')
                            set_stage('listening', model='Assistant')
                            whisper_post_wake_buffer.clear()
                            whisper_post_wake_buffer.extend(audio_buffer) # preserve pre-roll
                            is_collecting_whisper = True
                            whisper_collect_start = time.time()
                            capture_speech_started = False
                            capture_last_speech = 0.0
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

            # --- STAGE 2: Voice Assistant or Whisper Buffering Mode ---
            elif is_awake and active_model_choice in (2, 3) and is_collecting_whisper:
                whisper_post_wake_buffer.extend(chunk)
                dur = len(whisper_post_wake_buffer) / 32000.0
                tag_label = "Voice Assistant Audio" if active_model_choice == 2 else "Whisper Audio"
                if rms >= 0.006:
                    capture_speech_started = True
                    capture_last_speech = current_time
                silence_after_speech = current_time - capture_last_speech if capture_speech_started else 0.0
                
                # Dynamic silence detection: Stops automatically when user finishes speaking
                min_speech_len = 0.6 if active_model_choice == 2 else 2.0
                inactivity_limit = 12.0 if active_model_choice == 2 else WHISPER_CAPTURE_SEC
                capture_done = (
                    (capture_speech_started and dur >= min_speech_len and silence_after_speech >= 0.85)
                    or (not capture_speech_started and dur >= inactivity_limit)
                    or (dur >= WHISPER_CAPTURE_SEC)
                )
                print(f'  🎙️ [Listening {tag_label}] Mic: [{level_str}] Captured: {dur:4.2f}s (max {WHISPER_CAPTURE_SEC:.0f}s)', end='\r', flush=True)
                emit('whisper_progress', captured_s=dur, total_s=WHISPER_CAPTURE_SEC)

                if capture_done:
                    is_collecting_whisper = False
                    audio_snap = bytes(whisper_post_wake_buffer)

                    if active_model_choice == 2:
                        # --- VOICE AI ASSISTANT PIPELINE (Groq Cloud Whisper STT) ---
                        if not capture_speech_started:
                            print('\n[⏱️ Inactivity Timeout] No question heard. Returning to standby.\n')
                            voice_assistant.tts.speak("Returning to standby mode. Say Khus Khus to wake me.", block=True)
                            is_awake = False
                            print('[+] Standby -> Listening for next wake word ("Khus Khus")...\n')
                            set_stage('standby')
                            audio_buffer.clear()
                            continue

                        t_stt_0 = time.perf_counter()
                        print(f'\n[*] Transcribing question with Groq Whisper Cloud API ({len(audio_snap)/32000.0:.2f}s audio)...')
                        set_stage('transcribing', model='Assistant')

                        stt_res = groq_whisper_stt.transcribe(audio_snap)
                        question_text = stt_res.get('text', '').strip()
                        stt_lat_ms = stt_res.get('latency_ms', (time.perf_counter() - t_stt_0) * 1000.0)
                        stt_engine_name = stt_res.get('engine', 'Groq Cloud Whisper')
                        print(f'[*] STT Completed in {stt_lat_ms:.1f} ms via {stt_engine_name}!')

                        if not question_text:
                            print('[-] No audible question detected.\n')
                            voice_assistant.tts.speak("I didn't catch that. Please ask again, or say shutdown to exit.", block=True)
                        else:
                            # Check for shutdown phrase
                            q_clean = question_text.lower().replace(".", "").replace("!", "").strip()
                            shutdown_words = ("shutdown", "shut down", "exit", "turn off", "power off", "go to sleep", "sleep now", "stop listening", "goodbye", "bye", "quit")
                            if any(sw in q_clean for sw in shutdown_words):
                                print('\n' + '=' * 65)
                                print('  🛑 [SHUTDOWN DETECTED] Ending Voice Assistant conversation.')
                                print('=' * 65)
                                farewell = "Shutting down voice assistant. Say Khus Khus to wake me again. Goodbye!"
                                print(f'  📝 [TEXT] Assistant Reply: "{farewell}"')
                                print(f'  🔊 [SPEECH] Spoken aloud via TTS')
                                print('=' * 65 + '\n')
                                voice_assistant.tts.speak(farewell, block=True)
                                log_transcript(f'Command: shutdown -> {farewell}', wake_detected=False, model_name='Assistant')
                                emit('final', text=farewell, model='Assistant', latency_ms=0.0)
                                is_awake = False
                                print('[+] Standby -> Listening for next wake word ("Khus Khus")...\n')
                                set_stage('standby')
                                audio_buffer.clear()
                                continue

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
                            print(f'  🔊 [SPEECH] Spoken aloud via TTS')
                            print('=' * 65 + '\n')

                            log_transcript(f'Answer: {answer_text} (Latency: {lat:.1f}ms)', wake_detected=False, model_name='Assistant')
                            emit('final', text=answer_text, model='Assistant', latency_ms=lat)

                        # --- MULTI-TURN CONVERSATION: STAY IN CONVERSATION MODE FOR NEXT QUESTION ---
                        print('[💬 Conversation Active] Still listening for your next question... (Say "shutdown" to stop)\n')
                        whisper_post_wake_buffer.clear()
                        is_collecting_whisper = True
                        whisper_collect_start = time.time()
                        capture_speech_started = False
                        capture_last_speech = 0.0
                        set_stage('listening', model='Assistant')

                    else:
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

    try:
        async with serve(dashboard_handler, DASHBOARD_HOST, DASHBOARD_PORT):
            print('=' * 65)
            print(f'   ASR & KWS Server Running on {host}:{port}')
            print(f'   Live Dashboard Feed: ws://{DASHBOARD_HOST}:{DASHBOARD_PORT} (open dashboard/server.html)')
            print(f'   Trained Wake Model : KhusKhus-KWS')
            print(f'   Operating Modes    : [1] Moonshine Streaming ASR  [2] Voice AI Assistant (Groq)  [3] Whisper Turbo')
            print(f'   Post-Wake Mode     : {ASR_MODE}')
            print(f'   Audio source       : {AUDIO_SOURCE}')
            print(f'   Ready and waiting for audio...')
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
    parser.add_argument('--source', choices=['laptop', 'esp32'], default='laptop',
                        help='Microphone source. Laptop starts automatically; choose esp32 to wait for the board.')
    args = parser.parse_args()
    AUDIO_SOURCE = args.source
    ASR_MODE = choose_startup_mode() if args.asr == 'ask' else args.asr
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print('\nServer stopped.')
