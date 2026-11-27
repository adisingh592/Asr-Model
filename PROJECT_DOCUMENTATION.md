# ESP32-S3 AI Voice Assistant — Complete Project Documentation

An end-to-end **Edge-to-Cloud Voice AI System** combining an **ESP32-S3 + INMP441 I2S MEMS Microphone** with ultra-fast local **Keyword Spotting (`Khus Khus`)**, **Triple-Engine Speech Recognition** (Moonshine Streaming, Groq Cloud Whisper, and Local Whisper Large-v3-Turbo), **Groq LLM Intelligence**, live **Weather & Time Tools**, and **Dual Text + Spoken TTS Output**.

---

## 1. System Architecture

![System Architecture](docs/images/system_architecture.jpg)

The system intelligently splits computation between the microcontroller edge and the host workstation:

1. **Edge Layer (`esp32_firmware/esp32_firmware.ino`)**:
   - Captures 24-bit audio in 32-bit I2S DMA slots at **16 kHz** from the INMP441 MEMS microphone.
   - Downshifts 32-bit samples (`sample >> 14`) to 16-bit signed PCM with a `2x` digital gain multiplier and `[-32768, 32767]` hard-clipping protection.
   - Streams raw 16-bit PCM packets over Wi-Fi TCP to port **`8766`**.
2. **Wake-Word Layer (`kws/`)**:
   - Evaluates a 1.0-second rolling circular audio buffer every **60 ms**.
   - Extracts **40 Log-Mel spectrogram bins** (25 ms window, 10 ms hop) and runs a **1D Depthwise-Separable CNN** (`KhusKhusKWS`).
   - Triggers wake detection when confidence exceeds **`0.40`** (~**0.09 ms** inference latency, **99.77%** validation accuracy, **1.00** keyword F1).
3. **Triple-Engine Dispatch (`server.py`)**:
   - **Mode 1 — Moonshine Streaming ASR (`moonshine_streaming_engine.py`)**: Continuous real-time edge transcription (~38 ms latency).
   - **Mode 2 — Voice AI Assistant (`voice_assistant/`)**:
     - **STT**: Groq Cloud Whisper (`whisper-large-v3-turbo`, free tier, ~150–250 ms) with automatic local Moonshine fallback if offline.
     - **Brain**: Groq LLM (`qwen/qwen3.8-27b`) with single round-trip live prompt injection for real-time **Open-Meteo Weather** and **System Time/Date**.
     - **Output**: Dual **Text** (formatted console banner + `live_transcript_log.txt` + WebSocket dashboard) and **Speech** (`TTSEngine` via `pyttsx3` / Windows `System.Speech` with blocking lock to prevent mic echo).
   - **Mode 3 — Whisper Large-v3-Turbo (`whisper_asr/`)**: Local ONNX hardware-accelerated transcription with 4th-order Butterworth DSP filtering.

---

## 2. Hardware Wiring & Pinout (ESP32-S3 + INMP441)

![ESP32-S3 & INMP441 Hardware Wiring](docs/images/hardware_wiring.jpg)

| INMP441 Pin | ESP32-S3 GPIO / Pin | Wire Color | Function |
| :--- | :--- | :--- | :--- |
| **VDD** | **3V3** | Red | 3.3V Power Supply *(Do NOT connect to 5V)* |
| **GND** | **GND** | Black | Ground Reference |
| **L/R** | **GND** | Black | Selects Left Channel (`I2S_CHANNEL_FMT_ONLY_LEFT`) |
| **WS** | **GPIO 5** | Blue | Word Select / LRCLK (`I2S_WS`) |
| **SD** | **GPIO 4** | Green | Serial Data Out (`I2S_SD`) |
| **SCK** | **GPIO 6** | Orange | Serial Bit Clock (`I2S_SCK`) |

### Firmware Configuration (`esp32_firmware/esp32_firmware.ino`)
Update your Wi-Fi credentials and the host laptop's **real Wi-Fi IPv4 address** (port `8766`):
```cpp
const char *WIFI_SSID = "YOUR_WIFI_SSID";
const char *WIFI_PASSWORD = "YOUR_WIFI_PASSWORD";

const char *SERVER_IP = "192.168.137.233"; // Laptop's physical Wi-Fi IPv4
const uint16_t SERVER_PORT = 8766;
```

---

## 3. Multi-Turn Voice Assistant Conversation Flow

![Multi-Turn Voice Assistant Conversation Flow](docs/images/voice_assistant_flow.jpg)

Both `server.py` (`--mode assistant`) and `test_voice_assistant.py` (`--mode wake`) implement a natural, hands-free multi-turn conversation loop:

1. **Standby**: Listens continuously for the wake phrase **"Khus Khus"**.
2. **Wake Triggered**: Greets the user (*"Yes, I am listening."*) and enters active conversation mode.
3. **Dynamic Voice Activity Detection (VAD)**:
   - Fixed 4-second timers are removed.
   - Uses a **400 ms pre-roll buffer** so the first word is never cut off.
   - Automatically stops recording **~0.85 seconds after you finish speaking** (with a 12-second inactivity timeout).
4. **Groq Whisper STT (`voice_assistant/groq_whisper.py`)**:
   - Wraps captured 16-bit PCM into an in-memory WAV buffer and sends it to `https://api.groq.com/openai/v1/audio/transcriptions` (`whisper-large-v3-turbo`).
5. **Shutdown Check**:
   - If you say `"shutdown"`, `"shut down"`, `"exit"`, `"turn off"`, `"power off"`, `"stop listening"`, `"quit"`, or `"goodbye"`, it speaks a farewell and returns to Standby.
6. **Dual Text + Speech Output & Loop**:
   - Otherwise, queries Groq Brain + live tools, prints the formatted **Text** output, and speaks the **Speech** reply aloud (blocking mic ingestion until TTS completes).
   - Immediately waits for your **next question without requiring "Khus Khus" again**.

---

## 4. Repository Structure

```text
├── esp32_firmware/
│   └── esp32_firmware.ino          # ESP32-S3 I2S DMA + Wi-Fi TCP audio streamer
├── kws/
│   ├── config.py                   # Audio & 1D-CNN model hyperparameters
│   ├── features.py                 # 40-bin Log-Mel spectrogram extractor
│   └── model.py                    # KhusKhusKWS Depthwise-Separable CNN
├── voice_assistant/
│   ├── __init__.py                 # Exports VoiceAssistant, GroqVoiceBrain, GroqWhisperSTT, TTSEngine
│   ├── assistant_engine.py         # Orchestrates query -> Groq -> Dual Text & Speech output
│   ├── groq_client.py              # Groq LLM Brain (qwen/qwen3.8-27b) + offline router
│   ├── groq_whisper.py             # Groq Cloud Whisper STT + Moonshine offline fallback
│   ├── tts.py                      # Non-blocking & synchronous TTS (pyttsx3 / Windows SAPI)
│   └── weather_tool.py             # Live weather & forecast via Open-Meteo (no key needed)
├── whisper_asr/                    # Local ONNX Whisper Large-v3-Turbo runtime
├── dashboard/
│   └── server.html                 # Live WebSocket telemetry dashboard (ws://127.0.0.1:8767)
├── docs/images/                    # Architecture, wiring, and flowchart diagrams
├── moonshine_streaming_engine.py   # Ultra-fast local Moonshine streaming ASR
├── server.py                       # Main ESP32 TCP Server (:8766) & Triple-Engine Dispatcher
├── test_voice_assistant.py         # Standalone laptop microphone test (Wake + VAD + Groq)
├── .env.example                    # Environment template (GROQ_API_KEY, KWS_THRESHOLD)
└── .gitignore                      # Excludes .env, .venv, and large ONNX weights
```

---

## 5. Setup & Usage

### 1. Environment Configuration (`.env`)
Copy `.env.example` to `.env` and add your free Groq API key from [console.groq.com](https://console.groq.com):
```env
GROQ_API_KEY=gsk_your_actual_groq_api_key_here
DEFAULT_WEATHER_CITY=Delhi
KWS_THRESHOLD=0.40
```

### 2. Run with ESP32-S3 Hardware (`server.py`)
`server.py` defaults to `--source esp32`, automatically filters out VPN virtual adapters (such as Cloudflare WARP `172.16.0.2` or WSL `172.x.x.x`), and prints your laptop's physical Wi-Fi IP:
```powershell
python server.py --mode assistant
```
Power on your ESP32-S3 (or press **RST/EN**). Once connected, you will see:
```text
[+] Connected Device : ESP32 Microphone (INMP441)
[*] Audio stream active from ESP32 Microphone (INMP441). Say "Khus Khus" into the microphone...
```

### 3. Test Directly on Laptop Microphone (`test_voice_assistant.py`)
No ESP32 required:
```powershell
# Wake-word ("Khus Khus") + Multi-turn Voice Assistant (Default)
python test_voice_assistant.py --mode wake

# Direct press-Enter voice test
python test_voice_assistant.py --mode direct

# Quick Weather + Groq + TTS diagnostic check
python test_voice_assistant.py --mode diag
```

---

## 6. Key Fixes & Optimizations Implemented

1. **ESP32 Default Source & VPN IP Filtering (`server.py`)**:
   - Changed `--source` default from `laptop` to `esp32` so `server.py` no longer hijacks port `8766` with `test_client.py`.
   - Updated `get_local_ip()` to ignore virtual/VPN interfaces (like Cloudflare WARP `172.16.0.2`) and select the reachable `192.168.x.x` Wi-Fi IP.
2. **Windows Microphone Selection (`test_voice_assistant.py`)**:
   - Updated `pick_input_device()` to reject output/speaker/WDM-KS devices (which caused PortAudio `-9996` hangs) and prefer physical `Microphone Array` inputs.
3. **Groq Whisper STT Integration (`voice_assistant/groq_whisper.py`)**:
   - Switched Voice Assistant STT to Groq's free `whisper-large-v3-turbo` endpoint while leaving standalone Mode 1 (Moonshine) and Mode 3 (Local Whisper) untouched.
4. **Echo-Free Multi-Turn Conversation**:
   - Added `TTSEngine.wait_until_done()` (`block=True`) and queue flushing so the microphone never records the assistant's own spoken reply.
5. **Large Model Exclusion (`.gitignore`)**:
   - Excluded `*.onnx.data` and `models/whisper/` from Git tracking so pushes stay fast and lightweight.
