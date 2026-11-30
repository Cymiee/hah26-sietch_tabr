"""Offline evaluation: replay saved utterances through the pipeline with layers on/off.

    python -m eval.replay                    # all utterances with a non-empty ref.txt
    python -m eval.replay --rerun-vsr        # re-run lip reading instead of using saved n-best
    python -m eval.replay --no-llm           # skip LLM layers (offline)

Every configuration sees identical input (the ASR words, lip hypotheses, face
track, audio and tic intervals captured live), so differences between rows
are caused by the layer alone. Writes eval/results/eval.csv, eval_table.md and
latency_summary.md. Numbers are computed, never estimated.

Metrics
  * word accuracy = 1 - WER (jiwer) after normalisation (lowercase, no
    punctuation, numbers as words: "3" == "three")
  * safety: reference words wrongly removed by the tic/clean-up stage
  * gate hold rate: share of sentences held for confirmation (confidence < threshold)
  * tic detection: scripted-tic clips with >= 1 detected tic; tics per minute in non-tic clips
  * latency p50/p90: backend (release -> sentence) and end-to-end (release -> first TTS audio)
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import jiwer  # noqa: E402

from backend.capture import load_face_track, read_wav  # noqa: E402
from backend.config import SETTINGS  # noqa: E402
from backend.fusion import LLMClient, phrase_bank  # noqa: E402
from backend.pipeline import Layers, TurnInputs, decide  # noqa: E402
from backend.profile import Profile  # noqa: E402
from backend.schema import Hypothesis, TicInterval, Word  # noqa: E402
from backend.textnorm import normalize, tokens  # noqa: E402

LAYERS = [
    Layers(lips=False),                                   # audio only
    Layers(audio=False),                                  # lips only
    Layers(llm=False, context=False, snap=False),         # confusion-network consensus
    Layers(context=False, snap=False),                    # + LLM fusion
    Layers(snap=False),                                   # + customer context
    Layers(),                                             # + phrase snapping
]
LAYER_LABELS = {
    "audio_only": "Audio only (ASR)",
    "lips_only": "Lips only (VSR top-1)",
    "consensus": "Confusion-network consensus (no LLM)",
    "fusion": "+ LLM fusion",
    "fusion+context": "+ customer context",
    "fusion+context+snap": "+ phrase snapping (full system)",
}
CONDITION_ORDER = ["voiced_quiet", "silent", "voiced_noise", "tic", "stutter", "other"]


def wer(ref: str, hyp: str) -> float:
    r, h = normalize(ref), normalize(hyp)
    return float(jiwer.wer(r, h if h else "<empty>")) if r else 0.0


def load(udir: Path, rerun_vsr) -> tuple[TurnInputs, dict, str] | None:
    ref = (udir / "ref.txt").read_text().strip() if (udir / "ref.txt").exists() else ""
    meta_path = udir / "meta.json"
    if not ref or not meta_path.exists():
        return None
    meta = json.loads(meta_path.read_text())
    if meta.get("calibration"):
        return None
    faces = load_face_track(udir / "face.npz") if (udir / "face.npz").exists() else []
    audio, sr = read_wav(udir / "audio.wav")
    hyps = [Hypothesis(**h) for h in meta.get("lip_hyps", [])]
    if rerun_vsr is not None and (udir / "video.mp4").exists():
        from backend.capture import read_video

        frames, _ = read_video(udir / "video.mp4")
        kps = [f.keypoints if f.found else None for f in faces]
        if frames and len(kps) == len(frames) and any(k is not None for k in kps):
            hyps = rerun_vsr.infer(frames, kps)
    inp = TurnInputs(
        id=int(meta["id"]), t0=float(meta["t0"]), t1=float(meta["t1"]),
        asr_words=[Word(**w) for w in meta.get("asr_words", [])], lip_hyps=hyps, faces=faces, audio=audio,
        sample_rate=sr, tics=[TicInterval(**t) for t in meta.get("tics", [])],
        customer_question=meta.get("customer_question", ""),
    )
    return inp, meta, ref


def profile_from(meta: dict) -> Profile:
    p = Profile()
    snap = meta.get("profile", {})
    for key in ("lexicon", "stutter_filter", "tic_sensitivity", "weights", "auto_speak_threshold"):
        if key in snap:
            setattr(p, key, snap[key])
    return p


def pct(xs: list[float], q: float) -> float:
    if not xs:
        return float("nan")
    xs = sorted(xs)
    k = (len(xs) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


async def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", type=Path, default=SETTINGS.utterances_dir)
    ap.add_argument("--rerun-vsr", action="store_true")
    ap.add_argument("--no-llm", action="store_true")
    ap.add_argument("--out", type=Path, default=SETTINGS.results_dir)
    ap.add_argument("--rpm", type=float, default=0, help="max LLM requests per minute (free-tier pacing); 0 = no limit")
    args = ap.parse_args()

    reader = None
    if args.rerun_vsr:
        from backend.vsr import LipReader

        reader = LipReader().load()
    llm = None if args.no_llm else LLMClient()
    if llm is not None and not llm.configured:
        print("LLM not configured -> LLM layers will use the consensus fallback")
    bank = {normalize(p) for p in phrase_bank()}
    layers = [lay for lay in LAYERS if not (args.no_llm and lay.llm and lay.audio and lay.lips)]

    rows = []
    udirs = sorted(d for d in args.dir.iterdir() if d.is_dir() and d.name.isdigit()) if args.dir.exists() else []
    for udir in udirs:
        loaded = load(udir, reader)
        if loaded is None:
            continue
        inp, meta, ref = loaded
        profile = profile_from(meta)
        domain = "in" if normalize(ref) in bank else "open"
        for lay in layers:
            if args.rpm and lay.llm and lay.audio and lay.lips and llm is not None and llm.configured:
                await asyncio.sleep(60.0 / args.rpm)
            res = await decide(inp, profile, llm, lay)
            ref_counts = Counter(tokens(ref))
            wrongly_deleted = sum((Counter(res.deleted) & ref_counts).values())
            rows.append({
                "id": inp.id, "speaker": meta.get("speaker", ""), "condition": meta.get("condition", "other"),
                "domain": domain, "layer": res.layers, "ref": ref, "hyp": res.text,
                "wer": round(wer(ref, res.text), 4), "confidence": res.confidence, "auto_speak": res.auto_speak,
                "deleted": " ".join(res.deleted), "wrongly_deleted": wrongly_deleted, "w_audio": res.weights["audio"],
                "w_lips": res.weights["lips"], "mode": res.mode, "fallback": res.fusion.get("fallback_reason") or "",
                "llm_ms": res.fusion.get("llm_ms", 0), "n_tics": len(inp.tics), "duration_s": round(inp.t1 - inp.t0, 2),
            })
        print(f"{udir.name}: {meta.get('condition', '?'):13s} {ref[:50]!r}")

    args.out.mkdir(parents=True, exist_ok=True)
    if not rows:
        print("No utterances with ref.txt found. Record some with: python -m backend.cli --script eval/test_sentences.txt")
        return
    with (args.out / "eval.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    (args.out / "eval_table.md").write_text(render_tables(rows))
    (args.out / "latency_summary.md").write_text(render_latency())
    print((args.out / "eval_table.md").read_text())
    print((args.out / "latency_summary.md").read_text())
    if llm is not None:
        await llm.aclose()


def _table(rows: list[dict], title: str) -> str:
    conds = [c for c in CONDITION_ORDER if any(r["condition"] == c for r in rows)]
    layer_names = [n for n in LAYER_LABELS if any(r["layer"] == n for r in rows)]
    out = [f"### {title}", "", "| Layer | " + " | ".join(conds) + " | **All** |",
           "|---|" + "---:|" * (len(conds) + 1)]
    for name in layer_names:
        cells = []
        for c in conds + [None]:
            sel = [r for r in rows if r["layer"] == name and (c is None or r["condition"] == c)]
            if sel:
                acc = 100 * (1 - statistics.mean(min(1.0, r["wer"]) for r in sel))
                cells.append(f"{acc:.1f}% (n={len(sel)})")
            else:
                cells.append("–")
        out.append(f"| {LAYER_LABELS[name]} | " + " | ".join(cells) + " |")
    return "\n".join(out) + "\n"


def render_tables(rows: list[dict]) -> str:
    full = [r for r in rows if r["layer"] == "fusion+context+snap"] or [r for r in rows if r["layer"] == "consensus"]
    tic_clips = {r["id"]: r for r in rows if r["condition"] == "tic"}
    clean_clips = {r["id"]: r for r in rows if r["condition"] != "tic"}
    clean_minutes = sum(r["duration_s"] for r in clean_clips.values()) / 60
    parts = [
        "# VoiceBridge evaluation", "",
        "Word accuracy = 1 − WER (jiwer), after lowercasing, removing punctuation and spelling out numbers. "
        "Each cell is the mean over utterances (per-utterance WER capped at 1). All rows replay identical captured input.", "",
        _table([r for r in rows if r["domain"] == "in"], "In-domain (Dubai Metro counter sentences)"),
        _table([r for r in rows if r["domain"] == "open"], "Open-domain (reported separately)"),
        "### Safety and decision layer (full system)", "",
        f"* Intended words wrongly deleted by tic/clean-up: **{sum(r['wrongly_deleted'] for r in full)}** "
        f"across {len(full)} sentences",
        f"* Tic words deleted: {sum(len(r['deleted'].split()) for r in full if r['deleted'])}",
        f"* Gate hold rate (confidence < threshold): {100 * statistics.mean(0 if r['auto_speak'] else 1 for r in full):.1f}%",
        f"* LLM fallbacks: {sum(1 for r in full if r['fallback'])} / {len(full)}",
        "", "### Motor-tic detector", "",
        f"* Scripted-tic clips with ≥ 1 detected tic: {sum(1 for r in tic_clips.values() if r['n_tics'] > 0)} / {len(tic_clips)}",
        f"* Detections during non-tic clips: {sum(r['n_tics'] for r in clean_clips.values())} in {clean_minutes:.1f} min "
        f"({sum(r['n_tics'] for r in clean_clips.values()) / clean_minutes if clean_minutes else 0:.2f} / min)",
        "",
    ]
    return "\n".join(parts)


def render_latency() -> str:
    path = SETTINGS.results_dir / "latency.jsonl"
    if not path.exists():
        return "# Latency\n\nNo latency log yet (eval/results/latency.jsonl is written by the live server).\n"
    backend, e2e, stages = [], [], defaultdict(list)
    for line in path.read_text().splitlines():
        row = json.loads(line)
        if row.get("event") == "audio_started":
            e2e.append(row["e2e_ms"])
        elif "total_backend" in row and not row.get("event"):
            backend.append(row["total_backend"])
            for k in ("asr", "vsr", "llm", "fusion"):
                if k in row:
                    stages[k].append(row[k])
    lines = ["# Latency (live sessions)", "", "| Measure | n | p50 ms | p90 ms |", "|---|---:|---:|---:|"]
    for name, xs in [("release → sentence (backend)", backend), ("release → first TTS audio (end-to-end)", e2e)] + \
            [(f"stage: {k}", v) for k, v in stages.items()]:
        if xs:
            lines.append(f"| {name} | {len(xs)} | {pct(xs, .5):.0f} | {pct(xs, .9):.0f} |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    asyncio.run(main())
