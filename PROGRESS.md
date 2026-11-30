# Progress log

Measured numbers only. Hardware: MacBook Pro, Apple M1 (8-core CPU, 8-core GPU), 8 GB RAM, macOS 27.2, no NVIDIA GPU.

## 30 Nov, 16:20 (Dubai)

### Works
- Repo skeleton, pinned requirements (Python 3.12), Chaplin pinned as submodule (7aee1f8), model download script with SHA-256.
- Lip reader (Auto-AVSR LRS3 via Chaplin) wrapped with n-best output; Chaplin's Ollama step and its legacy
  `mp.solutions` face detector are bypassed (the latter no longer exists in MediaPipe 1.2.3).
- Face Landmarker per frame during capture: 6.4 ms/frame on M1 at 640x480 (camera 28 fps).
- Capture: camera + mic ring buffers, 25 fps resampling, utterance saving (video.mp4, audio.wav, face.npz, meta.json, ref.txt).
- AssemblyAI v3 client written against current docs (manual endpointing, ForceEndpoint, keyterms, near-field voice focus);
  **not yet tested live (no API key yet)**.
- Fusion: confusion network, quality/AV-sync weights, grounded LLM decoding (OpenAI-compatible or Anthropic SDK),
  consensus fallback, phrase snapping, deterministic tic guard. **LLM path not yet tested live (no key yet).**
- Server (`/ws`, `/debug`, `/health`), CLI, calibration flow, eval replay. Server boots and handles a full
  push-to-talk with no face / no ASR without errors; `live` messages at 10 Hz.
- 46 unit tests passing; ruff clean.

### Measured: lip-reading latency (kill-switch test, step 1)
Synthetic 3.0 s input (75 frames), post-release time = encoder + beam search, median of 3 (eval/results/vsr_bench.jsonl):

| Placement | Beam | RNN-LM | Encoder | Beam search | Total |
|---|---|---|---|---|---|
| all CPU | 12 | 0.3 | 0.99 s | 1.76 s | 2.75 s |
| all CPU | 5 | off | 0.64 s | 0.66 s | 1.30 s |
| **encoder MPS, beam CPU** | **5** | **off** | **0.14 s** | **0.60 s** | **0.73 s** (default) |
| encoder MPS, beam CPU | 8 | off | 0.14 s | 0.81 s | 0.95 s |
| encoder MPS, beam CPU | 5 | 0.3 | 0.14 s | 0.97 s | 1.11 s |
| encoder MPS, beam CPU | 12 | 0.3 | 0.20 s | 1.63 s | 1.82 s |

Encoder output on MPS vs CPU: max abs difference 4e-5 (fp32). fp16 saved only ~30 ms and changed outputs by 4e-2, so fp32 is kept.
**Kill switch passed (< 1.5 s) on this laptop; no cloud GPU needed.** Real-clip confirmation pending camera permission.

### Tic detector (synthetic, unit tests)
False alarms on simulated normal talking (10 seeds x 30 s, 12 s calibration): 0.0/min at 0.2-0.3° landmark jitter, 0.2/min at 0.5°.

### Blockers
- Camera frames are black: macOS camera permission for VS Code / terminal.
- Need `ASSEMBLYAI_API_KEY` and LLM key(s) in `.env`.

### Next
- Real-clip VSR latency + top-5 quality on recorded clips; ASR live test; LLM provider benchmark.
- Record test set, run eval, tune thresholds.
