# Progress log

Measured numbers only. Hardware: MacBook Pro, Apple M1 (8-core CPU, 8-core GPU), 8 GB RAM, macOS 27.2, no NVIDIA GPU.

## 30 Nov, 23:59 (Dubai): first accuracy number, real end-to-end latency, TTS

- **Voice pathway (ASR) word accuracy: 95.5%** on 10 in-domain Dubai Metro sentences (the calibration set), one speaker,
  quiet room, typical (not impaired) speech. Errors: dropped "the" twice, "This trip" -> "The trip". Lip and full-system
  accuracy not yet measured (these clips were recorded with the wrong camera, so they have no lip data).
- **End-to-end latency (release -> first sound), 33 real turns:** short sentences (<= 4.5 s of speech) median 2.0 s,
  best 1.2 s, p90 6.7 s (free-tier API delays); longer sentences (6-8 s) median 3.5 s (lip reading scales with length).
- TTS: Gemini `gemini-3.8-flash-lite-tts` streamed, first audio ~0.7 s; playback fixed to a 24 kHz context with merged
  sample-contiguous blocks (was clicking at every 50 ms chunk join).

## 30 Nov, 17:00 (Dubai): first real end-to-end runs (camera working)

Camera: OpenCV index 1 is the FaceTime HD camera (index 0 is the iPhone Continuity Camera, which delivers black frames when
idle); set `CAMERA_INDEX=1`. Face tracking 9.5-10.3 ms/frame at 30 fps.

### Latency engineering on real push-to-talk (release -> sentence, measured in the live server)
| Step | Lip reading | Total backend | Finding |
|---|---|---|---|
| first real run | 1,897 ms | 3,930 ms | LLM hit the 2 s timeout (free-tier tail latency); MPS compiles per new clip length |
| + length buckets pre-compiled, hedged LLM requests | 1,158-1,270 ms | 2,106-2,212 ms | no LLM timeouts; lip reading still slow in-server |
| + face tracking paused while decoding | 1,152-1,283 ms | 2,045-2,170 ms | A/B in-process: tracking running 1.2-2.1 s vs paused 0.85-1.07 s |
| + GPU kept warm while the key is held | **729-791 ms** | **1,318-2,196 ms** | encoder after 3 s idle 306 ms vs 140-147 ms with pings |

Breakdown of the last runs: ASR final 222-285 ms (parallel with lip reading), lip reading crop 62-85 / encoder 129-170 /
beam 472-561 ms, LLM 535-1,345 ms (Gemini free tier, variable). Estimated end-to-end with a 0.5 s first TTS chunk: about 1.8-2.7 s
(target <= 3.5 s); real end-to-end is logged once the frontend sends `audio_started`.

### Motor-tic defaults
Uncalibrated defaults produced 3 false tics in 4 s of normal behaviour (real yaw speed up to 69 deg/s). Defaults were reset from that
recording (head sigma 18 deg/s, face sigma 0.9/s), giving 0 false tics in the following runs. Calibration replaces them per person.

## 30 Nov, 16:35 (Dubai)

### Speech recognition: live test (AssemblyAI)
Synthesised speech (macOS `say`) streamed at real-time pace in 50 ms chunks through `StreamingSession`, then `ForceEndpoint`:
- Server confirmed `model=assemblyai-stt-3-7-realtime-agent`, `mode=manual`, `voice_focus=near-field`.
- Release -> final transcript: **204, 485, 276, 446, 218 ms** (5 utterances; budget 500 ms).
- Transcripts exact, including keyterm "BurJuman": "Change at BurJuman for the Green Line, then get off at Burj Khalifa Dubai Mall."
- Bugs found and fixed: a chunk shorter than 20 ms (file tail) made the server close the session (error 3007), so chunks
  are now padded; the first word of later turns was time-stamped across the push-to-talk gap, so it is now clamped. Both have regression tests.

### Fusion LLM: Gemini (free tier), real fusion prompt (~1,620 prompt tokens, ~35 output tokens)
| Model | p50 | valid JSON | note |
|---|---|---|---|
| gemini-3.5-flash-lite | 762 ms | 5/5 | **chosen** |
| gemini-flash-lite-latest | 768 ms | 5/5 | fallback 1 |
| gemini-3.1-flash-lite | - | 2/5 | 503 "high demand" |
| gemini-3.8-flash / flash-latest | - | 0/5 | 503 / timeouts |
| gemini-2.5-flash-lite | - | 0/5 | 404 retired |
- Prompt size barely matters (k=12 phrases: 839 ms on 2 samples vs 773 ms at k=25), so latency is mostly fixed overhead.
- Free tier allows about 10 requests per minute per model (hit 429 at about 8 calls in a minute). Mitigations: fallback chain on 429/503
  (quotas are per model), consensus fallback when everything fails, `--rpm` pacing in eval replay, LLM connection kept warm.
- End-to-end `decide()` with real Gemini: ASR "Platform tree, next train in 5 minutes" + lip n-best -> **"Platform three, next train
  in five minutes."** (provenance of "three" = lips, confidence 0.89, auto-spoken); fusion 0.9-1.1 s on cold connections.

### Blockers
- Camera frames still black (macOS camera permission for VS Code); lip reading on real clips is untested until this is fixed.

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
