# EquiVox

**Accessibility & Inclusive Tech · Hack After Hours 2026 · BITS Pilani Dubai Campus · Team Sietch Tabr**

EquiVox is an assistive communication workstation for people with speech impairments. It uses a laptop’s camera and microphone to interpret spoken or silently mouthed words, then produces captions and synthesized speech in the user’s chosen voice. It’s designed for customer-facing work, from metro counters to reception desks.

[Run the prototype](#setup) · [See the benchmark results](#evaluation) · [Download the pitch deck](pitch/EQUIVOX_FINAL.pdf)

## Judging criteria

| Criterion | Points | What the judges can inspect |
|---|---:|---|
| Innovation and problem fit | 25 | Two recognition pathways, personalized signal weighting and a review step designed around a live service conversation. [Innovation and problem fit](#innovation-and-problem-fit) |
| AI and data component | 25 | LRS3-pretrained lip reading, speech recognition, word-level fusion and a Dubai Metro phrase bank. [AI and data](#ai-and-data) · [Evaluation](#evaluation) |
| Technical execution | 20 | A runnable browser workstation, a Python backend, device setup, regression tests and timing from button release to playback. [Architecture](#architecture) · [Setup](#setup) |
| Impact and feasibility | 15 | Live prototype runs on an Apple M1 laptop with 8 GB of RAM. The same workstation design fits metro, banking, reception and public service counters. [Feasibility and impact](#feasibility-and-impact) |
| Pitch and demo | 15 | A PDF pitch deck and a walkthrough covering a spoken reply, a silently mouthed reply, review and playback. [Pitch deck](pitch/EQUIVOX_FINAL.pdf) · [Demo walkthrough](#demo-walkthrough) |

Team Sietch Tabr’s submission lives in one repository. The project’s first commit is dated November 30, 2026 at 15:36 Dubai time, after the Day 1 kickoff. [Team repository](https://github.com/Cymiee/hah26-sietch_tabr) · [Commit history](https://github.com/Cymiee/hah26-sietch_tabr/commits/main/)

## Innovation and problem fit

At a metro counter, a customer needs an answer about a fare, a platform or a transfer. An employee with a speech impairment needs a way to give that answer in the moment and decide exactly what the customer hears. EquiVox puts recognition, review, captions and speech output in the same workstation.

**Audio and lip reading contribute separate evidence for each word.** EquiVox adjusts their relative weight using the quality of the current signals and the employee’s calibrated profile. It can use visual evidence for a silently mouthed reply and use the customer’s question to help resolve terms such as station names and platform numbers.

**The employee controls the reply.** Every sentence is spoken straight away, with no confirmation step to slow the conversation, and words the system is unsure of are highlighted on screen. The employee can select a voice and tone, configure disfluency filters or type a reply directly.

## Architecture

```mermaid
flowchart LR
    A["Employee mic"] --> B["Speech recognition"]
    C["Webcam"] --> D["MediaPipe face tracking"]
    D --> E["Auto-AVSR lip reading"]
    D --> F["Signal quality and movement markers"]
    G["10-sentence calibration"] --> F
    B --> H["Weighted word alignment"]
    E --> H
    F --> H
    I["Customer question and phrase bank"] --> J["LLM reconstruction"]
    H --> J
    J --> K["Evidence check and employee review"]
    K --> L["Caption and speech playback"]
```

- **Capture and recognition.** Face tracking runs while the employee speaks or mouths words. With AssemblyAI streaming, audio is sent during capture and finalized at button release. The backend runs audio finalization and visual decoding concurrently. [Capture and recognition engine](backend/engine.py)
- **Fusion and review.** A word confusion network aligns the audio transcript and up to five lip-reading hypotheses. Signal quality and profile weights score the alternatives. The language model receives those alternatives, the latest customer question when available and relevant phrases. Word consensus provides a second decoding route. Evidence checks stop the language model from replacing the sentence, configurable cleanup removes tic words, and unsupported words are marked as unsure and highlighted before the sentence is spoken. [Pipeline](backend/pipeline.py) · [Fusion](backend/fusion.py) · [Signal quality](backend/quality.py)
- **Output and instrumentation.** A WebSocket carries live microphone and camera weights, transcripts, movement events and review actions. The browser sends an event when audio starts so the backend can measure the complete turn. Camera frames and face analysis run on the workstation. The backend stores captured turns locally and sends audio or text to the configured providers for their respective processing steps. [Browser workstation](frontend/src/App.tsx) · [Frontend integration](docs/FRONTEND.md)

## AI and data

| Component | Role in EquiVox |
|---|---|
| AssemblyAI and OpenRouter | AssemblyAI streams the employee’s microphone audio and returns words, timestamps and confidence. OpenRouter provides a configurable route for transcription of completed turns. A separate microphone can supply customer context through AssemblyAI. |
| MediaPipe Face Landmarker | Tracks facial landmarks, head pose and blendshapes. The backend uses these measurements for mouth crops, movement markers and expression cues. |
| Auto-AVSR via Chaplin | Decodes mouth movements into ranked text candidates using a pretrained LRS3 visual speech checkpoint. |
| Gemini 3.5 Flash-Lite | Reconstructs the reply from ranked word alternatives, quality scores, customer context and retrieved phrases. |
| IndexTTS 2.5, ElevenLabs Flash v2.5 (via OpenRouter), Gemini TTS and browser speech | Speak the reply in one of five voices. The IndexTTS route maps the employee’s selected tone to an emotion vector; the streamed ElevenLabs route (first audio in ~0.7–1.1 s) adjusts pace to the tone. Gemini TTS and the browser voice are fallbacks, and finished clips are cached. |

The system personalizes recognition through a [10-sentence calibration set](data/calibration_sentences.txt) that measures each recognition pathway’s word error rate and builds a baseline for facial movement. The team’s [Dubai Metro phrase bank](data/phrase_bank.txt) and [vocabulary](data/vocab.txt) supply station names, fare terms and example replies for retrieval and speech recognition context.

## Evaluation

| Measurement | Result | Test conditions |
|---|---:|---|
| Audio pathway word accuracy | **95.5%** | Ten Dubai Metro calibration sentences from one speaker using typical speech in a quiet room. Word accuracy is calculated as one minus word error rate. |
| Release to first sound, short turns | **2.0 s median** | 16 live turns with up to 4.5 s of speech. Best 1.2 s, 90th percentile 6.7 s. |
| Release to first sound, longer turns | **3.5 s median** | 17 live turns with 6–8 s of speech. |
| Streaming audio recognition finalization | **0.27 s median** | Five utterances streamed to AssemblyAI with manual endpointing. |
| Visual decoding | **0.73 s median** | Three runs on 3 s of synthetic input, with the encoder on the Apple GPU and beam search on the CPU. |

Measurement notes and component timings are in the [benchmark log](PROGRESS.md). Raw component benchmark records are in [eval/results](eval/results/).

The [replay harness](eval/replay.py) runs identical recorded inputs through audio alone, lip reading alone, weighted consensus and successive fusion stages. It reports word error rate, confidence, review routing, cleanup and timing. The [regression suite](tests/) covers streaming audio, calibration, expression signals, cleanup, tic markers and fusion.

Run these commands from the configured repository root to record labeled turns with participant consent and generate the reports.

```bash
python -m backend.cli --script eval/test_sentences.txt --condition voiced_quiet --speaker A
python -m eval.replay
```

## Feasibility and impact

**The prototype runs on an Apple M1 laptop with 8 GB of RAM.** It uses a webcam and microphone, runs visual recognition on the laptop and connects to hosted speech recognition, language and speech synthesis services. The same capture, review and playback workflow applies to metro information desks, branches, reception desks and public service counters. [Hardware and timing records](PROGRESS.md)

For workers, the workstation adds a way to answer customers using spoken or silently mouthed input. For employers, it adds a communication accommodation to familiar service workflows. For customers, it provides both a spoken answer and a caption.

In 2023, clerical support, service and sales accounted for **20.6% of global employment**. Applying that share to the ILO’s estimate of 3.48 billion employed people gives **approximately 717 million existing roles** across those broad occupational groups. [ILO occupation shares](https://www.ilo.org/sites/default/files/2025-05/WESOUpdate_May2025_1.pdf#page=9) · [ILO global employment estimate](https://www.ilo.org/sites/default/files/wcmsp5/groups/public/%40dgreports/%40inst/documents/publication/wcms_908142.pdf#page=86)

## Setup

Clone the submission with its pinned lip-reading dependency and create your local configuration.

```bash
git clone --recurse-submodules https://github.com/Cymiee/hah26-sietch_tabr.git
cd hah26-sietch_tabr
cp .env.example .env
```

Use a webcam, microphone and `ffmpeg`. On macOS, grant your terminal camera and microphone access in System Settings. Store provider credentials in the gitignored `.env` file. Use `ASSEMBLYAI_API_KEY` for streaming speech recognition and configure fusion with `LLM_API_KEY` and the provider settings. An `OPENROUTER_API_KEY` also configures OpenRouter transcription and fusion. `OPENROUTER_API_KEY` also enables streamed ElevenLabs speech; `GEMINI_API_KEY` or `TTS_API_KEY` enables Gemini speech as a fallback. For expressive IndexTTS, authenticate with the Modal workspace that hosts the worker. [Configuration template](.env.example)

### Browser frontend

Install Node.js 20+, npm and uv. The launcher builds the frontend, sets up Python 3.12, downloads model files and starts the backend and browser server.

```bash
cd frontend
./start
```

Open [localhost:8787](http://127.0.0.1:8787/). Press Ctrl-C in the terminal to stop the application and release its devices.

### Backend and debug page

Run from the repository root with Python 3.12 installed.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/download_models.py
python -m backend.capture --list-devices
python -m pytest
python -m backend.server
```

Use the device list to set `CAMERA_NAME`, `EMPLOYEE_MIC` and `CUSTOMER_MIC` in `.env`. Open the [backend debug page](http://127.0.0.1:8000/debug). Run `python -m backend.mock_server` for scripted scenarios. The browser launcher includes the backend, so use it or the standalone server for each session. [WebSocket and frontend integration](docs/FRONTEND.md)

## Demo walkthrough

1. **Set the scene.** At a Dubai Metro counter, the customer asks which platform to use.
2. **Speak a reply.** Hold Space, say “Platform three, next train in five minutes,” and release. Follow the transcript through to caption and playback.
3. **Try visual input.** With your face in view, hold Space and silently mouth a short reply. Release and watch the audio and lip-reading weights.
4. **Show employee control.** Use the voice and tone settings (or the tone word under the caption) to demonstrate control over playback.

The [final pitch deck](pitch/EQUIVOX_FINAL.pdf) is in the submission’s `/pitch` directory.

## Credits and licenses

| Component | Attribution and terms |
|---|---|
| Visual speech recognition | [Auto-AVSR by Ma et al.](https://github.com/mpc001/auto_avsr) (Apache-2.0 code) via [Chaplin by Amanvir Parhar](https://github.com/amanvirparhar/chaplin) (MIT), including ESPnet components (Apache-2.0). The pretrained weights are installed by the [model download script](scripts/download_models.py). |
| Training dataset | [LRS3-TED by Afouras, Chung and Zisserman](https://arxiv.org/abs/1809.00496) supplies training data for the lip-reading checkpoint. Dataset and source media are credited through the authors and the [TED usage policy](https://www.ted.com/about/our-organization/our-policies-terms/ted-talks-usage-policy). |
| Face analysis | [MediaPipe](https://github.com/google-ai-edge/mediapipe) (Apache-2.0). |
| Hosted models and APIs | AssemblyAI, Google Gemini, ElevenLabs, OpenRouter and Modal operate under their provider terms. [IndexTTS 2.5 by IndexTeam](https://huggingface.co/IndexTeam/IndexTTS-2.5/tree/main) uses the Bilibili Model License. |
| Voice references | [Kokoro samples packaged by Danny-Dasilva](https://huggingface.co/Danny-Dasilva/inflect-kokoro-voices/tree/ae721e8/samples), with the [Apache-2.0 notice in the repository](frontend/server/voices/LICENSE.txt). |
| Processing and evaluation | jiwer and modern OpenCV (Apache-2.0), RapidFuzz and FastAPI (MIT), and PyTorch, NumPy and SciPy (BSD-3-Clause project licenses). |
| Browser stack | React, Vite and TypeScript (MIT), [Lucide](https://lucide.dev/license/) (ISC, with MIT attribution for Feather-derived icons), and [Big Shoulders Display](https://fontsource.org/fonts/big-shoulders-display) and [Martian Mono](https://fontsource.org/fonts/martian-mono) (OFL-1.1). |

The Metro phrase bank, vocabulary and scripted evaluation sentences were written for this project. The phrases use illustrative fares and timetables.

## Team

| Member | Role |
|---|---|
| **Avyukt Chamria** | Backend, capture, face tracking, lip reading, speech recognition, fusion, calibration and evaluation |
| **Armaan Mhate and Atiyah Sajith** | Browser workstation, speech output and pitch |
