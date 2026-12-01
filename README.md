# EquiVox

**Track: Accessibility · HAH26, BITS Pilani Dubai Campus · Team Sietch Tabr**

People with speech impairments (dysarthria, stuttering, Tourette syndrome, loss of voice) are often fully qualified for
customer-facing counter jobs, at a metro ticket desk, a bank or a reception, but are not understood instantly.
EquiVox lets them speak, or **silently mouth**, a sentence; it reads their **lips and voice together**, removes
involuntary tic words, reconstructs the sentence they meant, and speaks it clearly through the counter speaker in a
voice and tone they choose.

Demo setting: a Dubai Metro ticket counter (Nol cards, fares, zones, Red/Green Line, stations, timings).

## Submission and judging criteria

| Requirement | Evidence in this repository |
|---|---|
| **Problem and track** | Accessibility and Inclusive Tech: assistive communication for people with speech impairments; see the introduction. |
| **Solution and architecture** | Audio and visual recognition, adaptive fusion, transcript review and speech output; see [How it works](#how-it-works). |
| **Meaningful AI / data component** | Parallel speech recognition and LRS3-pretrained lip reading provide evidence for signal-weighted, LLM-assisted reconstruction. Word accuracy and end-to-end latency are measured; see [AI / data components](#ai--data-components) and [Evaluation](#evaluation). |
| **Runnable prototype and setup** | The backend and browser workstation have setup instructions in [Setup](#setup) and [Browser frontend](#browser-frontend). |
| **Datasets, models, libraries and APIs** | Sources, credits and license information are listed in [Credits](#credits). |
| **Team members and roles** | Contributions are listed in [Team](#team). |
| **Pitch deck** | [Final presentation PDF](pitch/EQUIVOX_FINAL.pdf). |
| **Event development** | The repository history records project commits after the event kickoff; third-party components are attributed in [Credits](#credits). |
| **Secrets** | Credentials use the ignored `.env` file; `.env.example` documents configuration without keys. |

The public team repository is [hah26-sietch_tabr](https://github.com/Cymiee/hah26-sietch_tabr).

---

## How it works

```
Laptop camera ─> Face Landmarker (478 landmarks, head pose, 52 blendshapes) ─ every frame, during speech
                   ├─> mouth crops ─> Auto-AVSR lip reader (LRS3) ─> top-5 sentences + posteriors
                   └─> head + upper-face speed z-scores ─> motor-tic intervals (live)
Employee mic ─> AssemblyAI streaming (manual endpointing, near-field voice focus, domain keyterms) ─> words + times + confidences
Customer mic ─> AssemblyAI streaming (auto turns, echo rejection) ─> customer's last question
                                     │
   signal quality: SNR · audio-visual sync · face coverage · tic time · lip confidence ─> modality weights
                                     ▼
   cross-modal word confusion network (ROVER-style alignment of ASR + 5 lip hypotheses, weighted votes)
                                     ▼
   grounded LLM decoding (JSON): confusion network + customer question + retrieved phrase-bank sentences
        └─ timeout / bad JSON ─> network consensus (no LLM)
                                     ▼
   grounding check (unsupported words → unsure) ─> phrase snapping ─> deterministic tic/stutter clean-up
                                     ▼
   confidence gate: ≥ 0.7 auto-speak, else employee confirms ─> websocket "sentence" ─> TTS + caption
```

### What makes it different

1. **Two senses, one sentence.** Audio and lip reading offer complementary evidence for recognition.
   We align both into a **word confusion network** (the NIST ROVER idea,
   across modalities) so the decoder sees, per word slot, which alternatives each modality supports and how strongly.
2. **"Is the voice we hear coming from the lips we see?"** An **audio-visual synchrony** score (lagged correlation
   between mouth opening and the mic loudness envelope) lowers the audio weight when the mic is hearing someone else,
   e.g. crowd noise, and the system detects **silent mouthing** automatically and switches to lips.
3. **The LLM never deletes or invents.** Tic-word removal is deterministic and unit-tested, applied before the LLM
   (tic words never reach it) and again after it (a guard that re-maps timestamps). A grounding check marks every
   output word that no modality, phrase-bank sentence or vocabulary term supports as *unsure*, which lowers confidence
   and routes the sentence to the employee for confirmation.
4. **Confidence the employee can trust.** The gate uses the mean of the LLM's self-report and the *evidence agreement*
   of the output words in the confusion network, not the LLM's opinion alone.
5. **Personal in two minutes.** Calibration (10 sentences) measures each pathway's word error rate for *this* employee
   and sets the trust weights from it, and fits the tic detector's baseline to their own expressive motion
   (robust median/MAD/P99 statistics), so normal gestures are never flagged.
6. **Built for latency.** Face tracking, head pose, blendshapes and tic detection run per frame *while* the employee
   speaks. On release, ASR finalisation (manual `ForceEndpoint`, no silence wait) and lip reading run concurrently.
   The lip reader's visual encoder runs on the Apple-Silicon GPU (MPS) and the beam search on CPU.

### AI / data components

AI is central to EquiVox: speech recognition analyses audio while Auto-AVSR interprets lip movements using a model pretrained on LRS3. Signal quality and calibrated profile weights determine how much evidence each pathway contributes to LLM-assisted reconstruction. Evaluation measures word accuracy and the time from releasing push-to-talk to first speech output; see the measurements below for the test conditions.

| Component | Model / method | Training |
|---|---|---|
| Lip reading | Auto-AVSR visual speech recognition, LRS3 checkpoint (19.1% WER), via Chaplin; n-best beam search | pretrained, no fine-tuning |
| Face analysis | MediaPipe Face Landmarker (landmarks, transformation matrix, blendshapes) | pretrained |
| Speech recognition | AssemblyAI streaming (`assemblyai-stt-3-7-realtime-agent`), keyterm prompting | hosted API |
| Fusion | Cross-modal confusion network + hosted LLM in JSON mode, retrieval over a 150-sentence domain phrase bank | prompt only |
| Tic detection | Robust z-scores of head-pose and upper-face blendshape speeds, blink gating | per-user calibration, no training |
| Clean-up | Deterministic lexicon + disfluency rules | rules, unit-tested |

No model was trained or fine-tuned. All adaptation is calibration (weights, baselines) and prompting.

---

## Feasibility and potential impact

EquiVox combines an ordinary laptop, webcam and microphone with pretrained models and hosted APIs. The prototype was run on a MacBook Pro with an Apple M1 and 8 GB of RAM; no dedicated NVIDIA GPU was used. The visual encoder runs locally on the Apple GPU, while the speech-recognition, language-model and speech-output services use configured online providers. See [Setup](#setup) for the required software and credentials.

In 33 recorded live turns, median release-to-first-audio latency was **2.0 seconds for 16 short sentences** and **3.5 seconds for 17 longer sentences**. The audio pathway achieved **95.5% word accuracy** on ten in-domain sentences from one speaker with typical speech in a quiet room. See [Evaluation](#evaluation) and [PROGRESS.md](PROGRESS.md) for the measurements and test conditions.

Potential settings include metro information desks, banks, public service counters, reception, hospitality, and customer support. EquiVox supports communication in these settings and expands the tools available to qualified candidates with speech impairments.

Globally, clerical support, service and sales occupations accounted for **20.6% of employment in 2023**, according to the ILO. Applying that share to the ILO's estimate of 3.48 billion employed people gives **approximately 717 million existing roles** across these broad occupational groups. Sources: [ILO occupation shares](https://www.ilo.org/sites/default/files/2025-05/WESOUpdate_May2025_1.pdf#page=9) and [ILO employment estimate](https://www.ilo.org/sites/default/files/wcmsp5/groups/public/%40dgreports/%40inst/documents/publication/wcms_908142.pdf#page=86).

---

## Evaluation

Run on recorded clips (`utterances/`, captured through the app with consent and never committed). `eval/replay.py`
replays **identical captured input** through the same decision code the server uses, with layers switched on one at a
time: audio only → lips only → confusion-network consensus → + LLM fusion → + customer context → + phrase snapping.

* Word accuracy = 1 − WER (jiwer) after normalisation (lowercase, no punctuation, numbers spelled out: "3" = "three").
* In-domain (Dubai Metro sentences) and open-domain sentences are reported separately.
* Conditions: voiced quiet · silent mouthing · voiced with crowd noise · scripted tic · scripted stutter.
* Safety: intended words wrongly deleted by clean-up. Decision: gate hold rate. Tics: scripted tics caught and false
  alarms per minute of normal speech. Latency: p50/p90 release → sentence, and release → first TTS audio.

**Measured results:**

| Measure | Result |
|---|---|
| Voice pathway (speech recognition) word accuracy, 10 in-domain sentences, one speaker with typical speech, quiet room | **95.5%** |
| Release → first sound (end-to-end), short sentences, 16 live turns | median **2.0 s** (best 1.2 s, p90 6.7 s) |
| Release → first sound, longer sentences (6–8 s of speech), 17 live turns | median **3.5 s** |
| Speech recognition final after release | median 0.27 s |
| Text-to-speech first audio (streamed) | ~0.7 s |

Lip-reading-only and full-system accuracy by condition (quiet, silent mouthing, noise, tics) are measured with
`eval/replay.py` on recorded clips; **Full results:** see [`eval/results/eval_table.md`](eval/results/eval_table.md) and
[`eval/results/latency_summary.md`](eval/results/latency_summary.md) (generated by `python -m eval.replay`).
Measured component numbers so far are in [PROGRESS.md](PROGRESS.md).

Unit tests (`pytest`) cover the clean-up rules, the tic detector, and pipeline safety properties with a fake LLM
(a tic word re-introduced by the LLM is removed, hallucinated words are flagged, timeouts fall back to consensus).

---

## Setup

Requirements: macOS on Apple Silicon (tested on an M1, 8 GB) or Linux with CUDA, Python 3.12, `ffmpeg`, a webcam
and a microphone.

```bash
git clone --recurse-submodules https://github.com/Cymiee/hah26-sietch_tabr.git
cd hah26-sietch_tabr
python3.12 -m venv .venv && source .venv/bin/activate     # or: uv venv --python 3.12
pip install -r requirements.txt
python scripts/download_models.py                          # ~1.2 GB, SHA-256 verified
cp .env.example .env                                       # add ASSEMBLYAI_API_KEY and LLM_* keys
python -m backend.capture --list-devices                   # pick EMPLOYEE_MIC / CUSTOMER_MIC / CAMERA_NAME
python -m pytest                                           # unit tests
python -m backend.server                                   # open http://127.0.0.1:8000/debug, hold Space to talk
```

The laptop camera is opened by name (`CAMERA_NAME=FaceTime`, via ffmpeg), so an iPhone Continuity Camera can never
be picked by mistake. On macOS, allow camera and microphone access for the terminal or editor that runs the server (System Settings →
Privacy & Security). Without camera permission frames are black; `/health` reports this.

Other entry points:

| Command | Purpose |
|---|---|
| `python -m backend.cli` | terminal mode: Enter to start/stop, prints the full result and timings |
| `python -m backend.mock_server` | mock backend for frontend development (same contract, scripted data) |
| `python -m backend.cli --script eval/test_sentences.txt --condition voiced_quiet --speaker A` | record the evaluation set |
| `python -m eval.replay` | evaluation table from recorded clips |
| `python scripts/bench_vsr.py --video utterances/0001/video.mp4` | lip-reading latency per stage |
| `python scripts/bench_llm.py --candidates groq:<model> anthropic:<model>` | fusion-LLM latency shoot-out |

### Browser frontend

To run the browser workstation, install Node.js 20+, npm and [uv](https://docs.astral.sh/uv/). From the repository root, with `.env` configured as above, run:

```bash
cd frontend
./start
```

Open http://127.0.0.1:8787/. The launcher starts the backend as well, so stop a separately running backend first. Press Ctrl-C in the terminal to stop the application and release the camera and microphone. For voice output, configure `GEMINI_API_KEY` or `TTS_API_KEY` in `.env`; the optional IndexTTS worker on Modal also requires access to the deployed worker and Modal credentials. See [frontend/README.md](frontend/README.md) for details.

### Frontend integration

Frontend and TTS developers: see **[docs/FRONTEND.md](docs/FRONTEND.md)**. `python -m backend.mock_server` serves the same
websocket contract with scripted demo data, so the UI can be built on any laptop without a camera, models or API keys.

### Websocket contract (`ws://localhost:8000/ws`)

Frontend → backend: `ptt_down`, `ptt_up`, `confirm {id}`, `retry {id}`, `profile {data}`, `audio_started {id, t}`,
`calib_start`.
Backend → frontend: `live` (~10 Hz: `weights`, `face`), `customer {text}`, `tic {t0, t1, severity, source}`,
`sentence {id, text, deleted, unsure, confidence, auto_speak, timings}`, `calib_prompt {index, total, text}`,
`calib_done {weights}`.
Additive fields that clients may ignore: `sentence.weights`, `sentence.mode`, `sentence.provenance`, `live.level`,
`live.av_sync`, `live.ptt`, `calib_done.audio_wer`, `calib_done.lips_wer`.

### Repository layout

```
backend/   server, engine, capture, face, vsr, asr, tics, align, quality, fusion, cleanup, pipeline, calibration
data/      phrase_bank.txt, vocab.txt (keyterms), calibration_sentences.txt
eval/      test_sentences.txt, replay.py, results/
scripts/   download_models.py, bench_vsr.py, bench_llm.py
tests/     test_cleanup.py, test_tics.py, test_pipeline.py
third_party/chaplin   pinned git submodule (Auto-AVSR inference code)
```

---

## Credits

* **Auto-AVSR** - P. Ma, A. Haliassos, A. Fernandez-Lopez, H. Chen, S. Petridis, M. Pantic, *"Auto-AVSR: Audio-Visual
  Speech Recognition with Automatic Labels"*, ICASSP 2023 (github.com/mpc001/auto_avsr), Apache-2.0.
* **Chaplin** by Amanvir Parhar (github.com/amanvirparhar/chaplin), MIT, packaging of the Auto-AVSR VSR model,
  includes ESPnet components (Apache-2.0).
* **LRS3** dataset (training data of the lip-reading model; not redistributed here).
* **MediaPipe** Face Landmarker (Google), Apache-2.0.
* **AssemblyAI** streaming speech-to-text API.
* **Google Gemini**: `gemini-3.5-flash-lite` (OpenAI-compatible endpoint) as the fusion LLM, and `gemini-3.8-flash-lite-tts` streamed
  as the fast voice (`backend/tts.py`, first audio ~0.7 s). **IndexTTS 2.5** on Modal as the expressive voice (`frontend/server/app.py`).
* **jiwer** (WER), Apache-2.0; **RapidFuzz** (fuzzy matching and alignment), MIT.
* **FastAPI**, MIT; **OpenCV**, Apache-2.0 (OpenCV 4.5.0 and later).
* **PyTorch**, BSD-3-Clause (project license); **NumPy** and **SciPy**, BSD-3-Clause. Distributions may include third-party components under additional licenses.
* **React**, **Vite**, **TypeScript** and **Lucide**, MIT.
* **AssemblyAI**, **Google Gemini**, **OpenRouter** and **Modal** are hosted services governed by their respective provider terms. Model checkpoints and datasets may have separate usage terms.
* The Dubai Metro phrase bank is a demo dataset written for this project; fares and timings in it are
  illustrative, not official RTA information.

## Team

* **Avyukt Chamria** - backend: capture, face tracking, lip reading, speech recognition, tic detection, fusion,
  calibration, evaluation
* **Armaan Mhate** and **Atiyah Sajith** - frontend (employee panel, customer caption window), text-to-speech, pitch

## User controls and privacy

* **Filters are the employee's choice.** The tic lexicon and the stutter filter are set by the employee; the stutter
  filter is **off by default**, because removing disfluencies changes how someone speaks.
* **Nothing is deleted on the LLM's say-so.** Deletions are rule-based and tested; uncertain sentences are held for
  the employee to confirm instead of being spoken.
* **Privacy.** Audio and video are processed per sentence. Recordings for evaluation are made only with consent, stay
  on the device and are excluded from git. Audio is sent to the ASR provider and text to the LLM provider; no video
  leaves the laptop.
