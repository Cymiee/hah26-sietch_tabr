"""Download and verify all model files into models/ (gitignored).

    python scripts/download_models.py

* Auto-AVSR visual speech recognition model trained on LRS3 (WER 19.1%) and the
  subword RNN language model, as packaged by Chaplin on Hugging Face.
* MediaPipe Face Landmarker (float16) task bundle.

Files are verified by SHA-256 so every machine runs identical weights.
"""

from __future__ import annotations

import hashlib
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"

FILES = [
    ("vsr/LRS3_V_WER19.1/model.pth", "https://huggingface.co/Amanvir/LRS3_V_WER19.1/resolve/main/model.pth",
     "e740cef369abeabd0ba2c18e37a0661342e1d94d432d6caa77755a11821d8fe3"),
    ("vsr/LRS3_V_WER19.1/model.json", "https://huggingface.co/Amanvir/LRS3_V_WER19.1/resolve/main/model.json",
     "e062e8c58579f54cb51087e639e674781189809905db4162efe0fe1325356d4f"),
    ("lm/lm_en_subword/model.pth", "https://huggingface.co/Amanvir/lm_en_subword/resolve/main/model.pth",
     "c75aa39020dec98f432c8689b145d3f4cc407d4daa90a0c64202386c34f83c18"),
    ("lm/lm_en_subword/model.json", "https://huggingface.co/Amanvir/lm_en_subword/resolve/main/model.json",
     "6e2d2004e4066af3e5a3d74c53b0d648fd53904da07178671d1cbe28a206d548"),
    ("mediapipe/face_landmarker.task",
     "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
     "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff"),
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ok = True
    for rel, url, digest in FILES:
        dest = MODELS / rel
        if dest.exists() and sha256(dest) == digest:
            print(f"ok       {rel}")
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        print(f"download {rel} ...", flush=True)
        tmp = dest.with_suffix(dest.suffix + ".part")
        urllib.request.urlretrieve(url, tmp)
        if sha256(tmp) != digest:
            print(f"!! checksum mismatch for {rel}; keeping {tmp.name} for inspection")
            ok = False
            continue
        tmp.replace(dest)
        print(f"ok       {rel}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
