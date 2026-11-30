# Equivox

Equivox is a browser workstation for the [VoiceBridge recognition backend](https://github.com/Cymiee/hah26-sietch_tabr) and IndexTTS 2.5 on Modal. The backend owns the camera and microphone. Its preview, lip and head contours, signal weights, tic notices, customer text, recognition transcript and confidence review appear in the workstation.

## Start

Install Node.js 20+, npm, uv and ffmpeg. The first run downloads the recognition dependencies and models. Set `OPENROUTER_API_KEY` in `../.env` using the included `.env.example`. OpenRouter transcribes the employee's audio after push-to-talk release and runs Gemini fusion. The optional customer microphone uses direct AssemblyAI streaming when `ASSEMBLYAI_API_KEY` is configured. IndexTTS on Modal needs a local authenticated profile or `MODAL_TOKEN_ID` and `MODAL_TOKEN_SECRET`.

```sh
./start
```

Open http://127.0.0.1:8787/. Hold **Space** or the on-screen button, speak or mouth a sentence, then release. Uncertain sentences wait for confirmation. The camera filter is optional and applies at 10% strength. End with Ctrl-C in the terminal.

Camera and microphone permissions are needed for the Python server in macOS System Settings. The backend defaults to the built-in camera and default microphone. Set `CAMERA_NAME`, `EMPLOYEE_MIC`, or `CUSTOMER_MIC` in the backend's `.env` to choose devices.

The supplied backend saves each captured turn under `../utterances/`, including its video, audio, and tracking data.

To connect a separately running recognition server, set `VITE_RECOGNITION_URL` before running the frontend build. Its `/ws`, `/health`, and `/video` endpoints must be reachable by the browser. The upstream backend copy adds `/video` and tracking coordinates to its `live` messages.

The frontend sends finalized speech to the local Modal bridge. The TTS worker returns a complete WAV, and the application reports audio start to the recognition backend. Cold GPU startup adds latency. The selected voice and eight emotion controls are passed to IndexTTS. The provided stock voice references come from the [Kokoro sample collection](https://huggingface.co/Danny-Dasilva/inflect-kokoro-voices/tree/ae721e8/samples).

The supplied Equivox artwork provides the logo and three-color palette. The Three.js waveform reacts to speech output. The filter, tracking and model outputs are intended for a live demonstration and their accuracy depends on the supplied backend and device conditions.
