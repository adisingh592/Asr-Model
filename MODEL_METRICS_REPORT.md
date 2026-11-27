# KhusKhus-KWS & ASR Model Metrics Report

All metrics, architecture specifications, training logs, and latency benchmarks verified directly from workspace files, checkpoints, and telemetry logs in this repository. Items not stored inside this workspace (such as raw/processed dataset reports configured under `E:\kwas\results\` or unlogged physical hardware measurements) are explicitly noted.

---

## 1. Dataset Details

*Verified from [kws/config.py](kws/config.py) and git history (`f237a9e7^:kws/prepare_dataset.py`); raw/processed audio files are not stored inside this workspace.*

* **Number of Classes:** **`3`**
  * Index `0`: `keyword` (`"khus khus"`)
  * Index `1`: `other_speech` (raw folder aliases: `other_speech`, `speech`, `unknown`)
  * Index `2`: `noise` (raw folder aliases: `noise`, `noice`)
* **Train / Validation / Test Split Ratio:** **`70%` / `15%` / `15%`** (deterministic `random_seed = 42`, standardized to 16 kHz mono 16-bit PCM WAV).
* **Total Audio Clips & Per-Class Clip Counts (`khus_khus`, `unknown`, `noise/silence`):** **Not present in this workspace.** [kws/config.py](kws/config.py) points to `E:\kwas\dataset`, `E:\kwas\processed_dataset`, and `E:\kwas\results\dataset\dataset_report.json`, which are outside this repository.
  * *(Mathematically inferred from `final_model.pth` accuracy denominators)*: Across all 25 epochs, `train_acc` has an exact integer denominator of **`175,488`** training windows (`batch_size = 32` with `drop_last = True` = `5,484` batches; matches the comment `"25 epochs on 175k samples"` in [kws/config.py](kws/config.py)), and `val_acc` has an exact denominator that is a multiple of **`14,933`** validation windows. Per-class counts cannot be extracted from `.pth` files alone.

---

## 2. Model Details (`KhusKhusKWS`)

*Verified from [kws/model.py](kws/model.py), [model_config.json](models/kws/model_config.json), and [model_summary.txt](models/kws/model_summary.txt).*

* **Input Shape:** `(Batch, 40, 98)` — 40 Log-Mel bins, 98 time frames (`1.0 s` @ 16 kHz, `n_fft = 400` / 25 ms, `hop_length = 160` / 10 ms, `center = False`).
* **Layer-by-Layer Architecture:**
  1. **Stem:** `Conv1d(40 -> 32, kernel=5, stride=1, padding=2, bias=False)` + `BatchNorm1d(32)` + `ReLU6` — `6,464` params, `627,200` MACs, output `(1, 32, 98)`
  2. **DS Block 1:** Depthwise `Conv1d(32 -> 32, kernel=5, stride=2, padding=2, groups=32, bias=False)` + `BN(32)` + `ReLU6` -> Pointwise `Conv1d(32 -> 48, kernel=1, stride=1, bias=False)` + `BN(48)` + `ReLU6` — `1,856` params, `83,104` MACs, output `(1, 48, 49)`
  3. **DS Block 2:** Depthwise `Conv1d(48 -> 48, kernel=5, stride=2, padding=2, groups=48, bias=False)` + `BN(48)` + `ReLU6` -> Pointwise `Conv1d(48 -> 64, kernel=1, stride=1, bias=False)` + `BN(64)` + `ReLU6` — `3,536` params, `82,800` MACs, output `(1, 64, 25)`
  4. **DS Block 3 (Residual):** Depthwise `Conv1d(64 -> 64, kernel=3, stride=1, padding=1, groups=64, bias=False)` + `BN(64)` + `ReLU6` -> Pointwise `Conv1d(64 -> 64, kernel=1, stride=1, bias=False)` + `BN(64)` + Residual Skip Add (`out + residual`) + `ReLU6` — `4,544` params, `107,200` MACs, output `(1, 64, 25)`
  5. **Global Average Pooling:** `AdaptiveAvgPool1d(1)` — `0` params, `1,600` MACs, output `(1, 64, 1)` -> flattened `(1, 64)`
  6. **Classifier Head:** `Dropout(p=0.10)` + `Linear(64 -> 3, bias=True)` — `195` params, `192` MACs, output `(1, 3)`
* **Total Parameters:** **`16,595`** (`16,595` trainable) | **Estimated MACs:** `902,096`
* **Saved Model Sizes:**
  * Theoretical footprint ([model_summary.txt](models/kws/model_summary.txt)): **`64.82 KB`** FP32 weights, **`16.21 KB`** INT8 weights, **`12.25 KB`** max activation tensor.
  * Saved files on disk:
    * [models/kws/best_model.pth](models/kws/best_model.pth): **`83.18 KB`** (`85,173` bytes)
    * [models/kws/final_model.pth](models/kws/final_model.pth): **`85.10 KB`** (`87,143` bytes)
    * [models/kws/checkpoints/latest_checkpoint.pth](models/kws/checkpoints/latest_checkpoint.pth): **`234.82 KB`** (`240,451` bytes)
    * [models/kws/kws_model_fp32.tflite](models/kws/kws_model_fp32.tflite): **`77.69 KB`** (`79,552` bytes)
    * [models/kws/kws_model_int8.tflite](models/kws/kws_model_int8.tflite) / [esp32_firmware/extracted_model.tflite](esp32_firmware/extracted_model.tflite): **`40.88 KB`** (`41,856` bytes)
    * [models/kws/kws_model_dynamic_int8.tflite](models/kws/kws_model_dynamic_int8.tflite): **`35.99 KB`** (`36,856` bytes)
    * [models/kws/kws_model.onnx](models/kws/kws_model.onnx) + `kws_model.onnx.data`: **`91.05 KB`** (`29,682 + 63,552` bytes)
    * [models/kws/kws_model.keras](models/kws/kws_model.keras): **`168.57 KB`** (`172,617` bytes)

---

## 3. Training Settings

*Verified from [kws/config.py](kws/config.py), [latest_checkpoint.pth](models/kws/checkpoints/latest_checkpoint.pth), and git history (`f237a9e7^:kws/train.py`, `f237a9e7^:kws/dataset.py`).*

* **Epochs:** **`25`** configured and all **`25`** executed (best checkpoint saved at **Epoch 17**; early stopping `patience = 8`).
* **Batch Size:** **`32`**
* **Optimizer:** **`AdamW`** (`betas=(0.9, 0.999)`, `eps=1e-8`, `weight_decay=1e-4`), gradient norm clipping **`1.0`**.
* **Learning Rate & Scheduler:** Initial LR = **`0.001` (`1e-3`)**, **`CosineAnnealingLR`** (`T_max=25`, `eta_min=1e-5` / `0.00001`).
* **Loss Function:** **`CrossEntropyLoss`** (`torch.nn.CrossEntropyLoss`).
* **Data Augmentations (training-only):**
  1. **Random Time Shift (roll):** `+/-0.10 s` (+/-100 ms), plus random 1.0s crop / zero-padding placement.
  2. **Random Gain:** `(-6.0 dB, +6.0 dB)`.
  3. **Background Noise Mixing:** `60%` probability (`noise_prob = 0.60`) on non-noise clips at random SNR in `5.0–20.0 dB`.
  4. **SpecAugment (Log-Mel):** Frequency masking (up to `4` Mel bins, `p=0.5`) and Time masking (up to `8` frames, `p=0.5`).
  *(Note: `speed_perturbation_range = (0.95, 1.05)` exists in `AugmentationConfig`, but was not invoked in `AudioAugmenter` inside historical `kws/dataset.py`.)*

---

## 4. Training Metrics

*Verified from `history` in [models/kws/final_model.pth](models/kws/final_model.pth).*

* **At Best Checkpoint (Epoch 17):**
  * **Training Accuracy:** **`99.84%`** (`0.998410`)
  * **Training Loss:** **`0.006948`**
* **At Final Epoch (Epoch 25):**
  * **Training Accuracy:** **`99.85%`** (`0.998490`; peak was `99.8524%` at Epoch 23)
  * **Training Loss:** **`0.006431`** (minimum was `0.006264` at Epoch 23)
* **Training Precision (%) & Training F1-Score:** **Not recorded.** Historical `train_one_epoch()` in `kws/train.py` only logged training loss and overall accuracy, never computing per-class precision or F1 on the training split.

---

## 5. Validation Metrics

*Verified from [models/kws/best_model.pth](models/kws/best_model.pth) and [models/kws/final_model.pth](models/kws/final_model.pth).*

* **Best Checkpoint ([best_model.pth](models/kws/best_model.pth), Epoch 17):**
  * **Validation Accuracy:** **`99.77%`** (`99.7656%`)
  * **Validation Loss:** **`0.008582`** (`0.00858185`)
  * **Keyword Precision:** **`100.00%`** (`1.0000`)
  * **Keyword Recall:** **`100.00%`** (`1.0000`)
  * **Keyword F1-Score:** **`1.0000`**
* *(At Epoch 25: Validation Accuracy `99.7723%`, Loss `0.008961`, Keyword Precision `83.33%`, Recall `100.00%`, F1 `0.9091`; peak Val Accuracy was `99.7857%` at Epoch 18.)*

---

## 6. Test Metrics (Clean & Noisy)

* **Not available in this workspace:** `test_report.txt` and `test_metrics.json` were configured to write to `E:\kwas\results\testing\` (outside this workspace). In addition, historical `kws/test.py` evaluated a single held-out `test` split (no separate Clean vs. Noisy split script exists in `kws/`).

---

## 7. Confusion & Error Rates (`TP`, `FP`, `TN`, `FN`, `FAR %`, `FRR %`)

* **Not available in this workspace:** Per-class confusion matrix counts (`TP`, `FP`, `TN`, `FN`) and threshold sweep tables are not stored inside `.pth` checkpoints; they were written to `E:\kwas\results\validation\` and `E:\kwas\results\testing\`, which are outside this workspace. Separate Quiet vs. Noisy confusion matrices also do not exist in the codebase.

---

## 8. Field Testing Info

* **Distances tested, total hours of non-wake testing, live wake-word accuracy (%), and false accepts/hour:** **Not recorded in this workspace.** No file logs physical speaker-to-mic distances or controlled hours of non-wake ground-truth testing.
  * *(Observed field logs in [live_transcript_log.txt](live_transcript_log.txt))*: Contains **`77`** live `[WAKE: KHUS KHUS]` trigger entries across Sep–Nov 2026 (confidences `42.1%–99.8%`), without true/false labels or total listening hours.

---

## 9. End-to-End Latency

*Measured from [live_transcript_log.txt](live_transcript_log.txt) & pipeline code.*

*(Note: KWS Wake Check across 77 logged triggers: median **`1.56 ms`**, recent runs **`0.09 ms`** [Nov 19] and **`1.67–2.58 ms`** [Nov 25 ESP32], peak `99.00 ms`.)*

| Mode | Logged Samples | Typical (Median) | Peak (Max) | Notes from Logs & Code |
| :--- | :---: | :---: | :---: | :--- |
| **Moonshine Streaming** | 103 `[MOONSHINE]` entries | **`1,159.0 ms`** *(min `229.0 ms`)* | **`7,636.0 ms`** *(P95 `2,824.9 ms`)* | Measured `moonshine_voice` line completion latency logged in `live_transcript_log.txt`. |
| **Voice AI Assistant** *(Groq Whisper STT + Groq LLM + TTS)* | 8 `[USER]` + 8 `[ASSISTANT]` turns (Nov 25) | **STT:** `600.8 ms`<br>**LLM:** `443.3 ms`<br>**VAD pause:** `850 ms` | **STT:** `2,366.4 ms`<br>**LLM:** `4,183.8 ms` *(weather stall; non-stall peak `1,587.4 ms`)* | **TTS playback duration is not logged** by [voice_assistant/tts.py](voice_assistant/tts.py). Measured **STT + LLM** compute on Nov 25: **`770.7 – 4,720.6 ms`** (typical ~`1,044 ms`), plus `850 ms` silence VAD wait ([server.py](server.py)) + spoken TTS time. |
| **Local Whisper Large-v3-Turbo** | 2 `[WHISPER]` runs (Sep 16) | **`6,591.6 ms`** *(avg of 2)* | **`6,998.2 ms`** *(run 1: `6,185.0 ms`)* | Actual logged CPU ONNX runs in `live_transcript_log.txt` (RTF `0.53` and `0.89`). *(Note: `README.md` cites `150–250 ms`, which conflicts with the actual logged CPU runs.)* |

---

## 10. ESP32-S3 Hardware Stats

* **Compiled firmware RAM usage (KB), Flash usage (KB), and active current draw (mA):** **Not available in this workspace.** No compiled Arduino/ESP-IDF build logs, `.elf`/`.bin`/`.map` binaries, or physical power/current measurements exist in this repository.
  * *(Code observation)*: [esp32_firmware/esp32_firmware.ino](esp32_firmware/esp32_firmware.ino) currently runs Wi-Fi + I2S DMA + TCP streaming only (it does not yet compile/run `khuskhus_kws_tflite_model.h`, whose INT8 weight array is `41,856` bytes / **`40.88 KB`**, and [models/kws/model_summary.txt](models/kws/model_summary.txt) estimates `< 30 KB` internal SRAM for on-device TFLite Micro execution).

---

## 11. Images

* **Training & Validation Accuracy, Loss & Keyword F1 Curves** *(Generated from [models/kws/final_model.pth](models/kws/final_model.pth) 25-epoch history)*:

![KhusKhus-KWS Training & Validation Curves](docs/images/kws_training_curves.png)

* **Confusion Matrix Image:** **Not available in this workspace** (confusion matrix counts were saved outside this workspace under `E:\kwas\results\`).
