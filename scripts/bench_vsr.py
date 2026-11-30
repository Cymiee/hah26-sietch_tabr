"""Lip-reading latency benchmark (kill-switch test).

    python scripts/bench_vsr.py --video utterances/0001/video.mp4 --device cpu --beam 12
    python scripts/bench_vsr.py --synthetic 75 --device mps --beam 12

Times face tracking, mouth cropping, the visual encoder and beam search
separately, so we know which stage to optimise. Results are appended to
eval/results/vsr_bench.jsonl.
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from backend.config import SETTINGS  # noqa: E402
from backend.vsr import LipReader  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", type=Path)
    ap.add_argument("--synthetic", type=int, default=0, help="frames of synthetic input (75 = 3 s)")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--beam", type=int, default=SETTINGS.vsr_beam_size)
    ap.add_argument("--lm-weight", type=float, default=SETTINGS.vsr_lm_weight)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--threads", type=int, default=0)
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)

    reader = LipReader(device=args.device, beam_size=args.beam, lm_weight=args.lm_weight).load()
    warm = reader.warmup()
    print(f"load {reader.load_seconds:.1f}s  warmup {warm:.2f}s  device={reader.device} beam={args.beam} "
          f"lm={args.lm_weight} threads={torch.get_num_threads()}")

    if args.video:
        from backend.capture import read_video
        from backend.face import track_frames

        frames, times = read_video(args.video)
        t = time.perf_counter()
        faces = track_frames(frames, times)
        t_face = time.perf_counter() - t
        t = time.perf_counter()
        x = reader.preprocess(frames, [f.keypoints if f.found else None for f in faces])
        t_crop = time.perf_counter() - t
        clip_s = len(frames) / SETTINGS.video_fps
        print(f"clip {clip_s:.2f}s ({len(frames)} frames)  face-track(offline) {t_face:.2f}s  crop {t_crop:.3f}s  "
              f"faces found {sum(f.found for f in faces)}/{len(faces)}")
    else:
        n = args.synthetic or 75
        x = torch.randn(1, n, 88, 88) * 0.5
        t_crop, clip_s = 0.0, n / SETTINGS.video_fps

    enc_times, beam_times, hyps = [], [], []
    for _ in range(args.runs):
        with torch.inference_mode():
            t = time.perf_counter()
            enc = reader._encode(x)  # includes the device -> CPU copy
            enc_times.append(time.perf_counter() - t)
            t = time.perf_counter()
            raw = reader._beam(enc)
            beam_times.append(time.perf_counter() - t)
        hyps = reader._decode(x)
    enc_s, beam_s = statistics.median(enc_times), statistics.median(beam_times)
    total = t_crop + enc_s + beam_s
    print(f"encoder {enc_s:.3f}s  beam {beam_s:.3f}s  -> post-release VSR {total:.3f}s for a {clip_s:.1f}s clip")
    for h in hyps[:5]:
        print(f"   {h.prob:5.2f}  conf={h.token_conf:4.2f}  {h.text!r}")
    out = SETTINGS.results_dir / "vsr_bench.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("a") as f:
        f.write(json.dumps({
            "time": time.strftime("%Y-%m-%d %H:%M:%S"), "machine": platform.machine(), "device": str(reader.device),
            "beam": args.beam, "lm_weight": args.lm_weight, "threads": torch.get_num_threads(),
            "input": str(args.video) if args.video else f"synthetic:{x.shape[1]}", "clip_s": round(clip_s, 2),
            "crop_s": round(t_crop, 3), "encoder_s": round(enc_s, 3), "beam_s": round(beam_s, 3),
            "total_s": round(total, 3), "top1": hyps[0].text if hyps else "", "raw_hyps": len(raw),
        }) + "\n")


if __name__ == "__main__":
    main()
