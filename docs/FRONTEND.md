# Frontend + TTS integration guide

For whoever builds the employee panel, the customer caption window and text-to-speech.
The backend owns cameras, microphones and all the AI. The frontend talks to it over **one websocket**
and turns `sentence` messages into speech and captions.

## 1. Run a backend to develop against

**Option A: mock backend (any laptop, no camera, models or API keys).** Same contract, scripted data that
cycles through the six demo scenarios.

```bash
git clone --recurse-submodules https://github.com/Cymiee/hah26-sietch_tabr.git
cd hah26-sietch_tabr
python3 -m venv .venv && source .venv/bin/activate
pip install fastapi "uvicorn[standard]" python-dotenv
python -m backend.mock_server          # ws://localhost:8000/ws   (debug page: http://localhost:8000/debug)
```

Every push-to-talk returns the next scenario: normal → silent mouthing → crowd noise → tic word →
stutter filter → low confidence (unsure words highlighted). The backend debug page at `/debug` is a working
reference client: it does push-to-talk, browser TTS and `audio_started`, so read its ~100 lines of JS
(`backend/static/debug.html`) first.

**Option B: the real backend** (the demo MacBook, or any Mac with the models). See the README Setup section;
start with `python -m backend.server`. The contract is identical.

## 2. Websocket contract: `ws://localhost:8000/ws`

All messages are JSON objects with a `type`. Ignore unknown fields and unknown types; fields may be added.

### Frontend → backend

| Message | When |
|---|---|
| `{"type":"ptt_down"}` | push-to-talk pressed (hold Space or a big button; ignore key auto-repeat: `if (e.repeat) return`) |
| `{"type":"ptt_up"}` | released |
| `{"type":"confirm","id":7}` | employee confirms a held sentence (then speak it) |
| `{"type":"retry","id":7}` | employee rejects it and will say it again |
| `{"type":"audio_started","id":7,"t":1733000000000}` | **the moment TTS audio actually starts playing**, `t = Date.now()`. This is how we measure end-to-end latency, so send it from the audio element's `playing` event, not when you request TTS |
| `{"type":"profile","data":{...}}` | settings changed (see below) |
| `{"type":"calib_start"}` | start the 10-sentence calibration |

`profile.data` (send only what changed):
```json
{"lexicon":[{"word":"hey","mode":"always"},{"word":"oh my god","mode":"tic_only"}],
 "stutter_filter":false, "tic_sensitivity":4, "voice":"<voice id>", "tone":"professional"}
```
`mode`: `always` = delete every occurrence; `tic_only` = delete only when said during a detected motor tic.
`tic_sensitivity` 2-10 (higher = fewer tic detections). `voice` and `tone` are stored for TTS.

### Backend → frontend

**`live`**, about 10 times per second: show a lips-versus-voice meter and a face indicator.
```json
{"type":"live","weights":{"audio":0.6,"lips":0.4},"face":true,"level":0.03,"av_sync":0.48,"ptt":true}
```
`face:false` should show a clear warning ("Face the camera"). `level`, `av_sync`, `ptt` are optional extras.

**`customer`**: the customer's last question (customer window and employee panel).
```json
{"type":"customer","text":"Which platform for Union?"}
```

**`tic`**: a motor tic was detected while the employee was talking (small marker on the panel).
```json
{"type":"tic","t0":12.31,"t1":12.52,"severity":1.8,"source":"head"}
```

**`sentence`**: the result for one push-to-talk.
```json
{"type":"sentence","id":7,"text":"Platform three, next train in five minutes.",
 "deleted":["hey"],"unsure":[1],"confidence":0.82,"auto_speak":true,
 "timings":{"asr":420,"vsr":780,"llm":610,"fusion":625,"total_backend":1650},
 "weights":{"audio":0.6,"lips":0.4},"mode":"voiced","provenance":["both","lips","both","both","both","both","both"]}
```
* The Equivox frontend speaks every sentence immediately, with no confirmation step (a confirmation step slowed
  down the conversation). `auto_speak` (confidence ≥ 0.7) is still reported, and `unsure` words are highlighted.
  The backend still accepts `confirm` / `retry` for clients that want a review step.
* `unsure`: indices into `text.split(" ")` → highlight those words (employee panel only).
* `deleted`: tic words that were removed → show struck through after the sentence (employee panel only;
  never on the customer window).
* `provenance` (optional, one per word): `audio` | `lips` | `both` | `bank` | `none`, a nice touch for the
  employee panel / pitch ("this word came from your lips").
* `mode`: `voiced` | `silent` | `noisy`. `text` can be `""` if nothing was captured; then show nothing.

**Calibration**: `calib_start` → `calib_prompt` (show the sentence large; the employee holds push-to-talk
and reads it) × 10 → `calib_done`.
```json
{"type":"calib_prompt","index":3,"total":10,"text":"Your Nol card has twelve dirhams left."}
{"type":"calib_done","weights":{"audio":0.55,"lips":0.45},"audio_wer":0.08,"lips_wer":0.31}
```

Reconnect automatically if the socket closes (the debug page retries every second).

## 3. Text-to-speech: `backend/tts.py`

Keep TTS keys on the backend: browser code is public, so a key in the frontend leaks. Create
`backend/tts.py` exposing a FastAPI router; the server mounts it automatically at startup:

```python
# backend/tts.py
import os
from fastapi import APIRouter
from fastapi.responses import StreamingResponse

router = APIRouter(prefix="/tts")
TTS_API_KEY = os.environ.get("TTS_API_KEY", "")   # put the key in .env (gitignored), never in code

@router.post("")
async def speak(body: dict):                       # {"text": "...", "voice": "...", "tone": "professional"}
    audio_chunks = ...                             # call your TTS provider; stream for low latency
    return StreamingResponse(audio_chunks, media_type="audio/mpeg")
```

The frontend then does `POST http://localhost:8000/tts` with the sentence text, plays the response, and sends
`audio_started` on the audio element's `playing` event. Streaming the first chunk fast matters: our budget is
about 0.5 s from `sentence` to first audio. CORS is already enabled for `http://localhost:*`, so a dev server on
any local port can call it. Add any new Python packages to `requirements.txt`.

## 4. Where the code goes and how to ship it

* Put the frontend in `frontend/` (any framework). `node_modules/` and `frontend/dist/` are gitignored.
* For the demo, build with base path `/app/` (Vite: `base: "/app/"`) into `frontend/dist`; the backend then
  serves it at **http://localhost:8000/app**, one process and one origin on stage.
* Push to a branch and open a pull request, or push small commits to `main`; don't commit `.env` or keys.
