"""Terminal mode: Enter to start an utterance, Enter to stop; prints the full pipeline result.

    python -m backend.cli
    python -m backend.cli --script eval/test_sentences.txt --condition voiced_quiet --speaker A

With ``--script`` it records the evaluation set: each sentence is shown, the
recording is saved under utterances/ with ref.txt filled in and the condition /
speaker tagged in meta.json (used by eval/replay.py).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging

from backend.config import SETTINGS

CONDITIONS = ("voiced_quiet", "silent", "voiced_noise", "tic", "stutter", "other")


def _print_result(msg: dict | None) -> None:
    if not msg:
        print("  (nothing captured)")
        return
    if msg.get("type") != "sentence":
        print("  ", json.dumps(msg))
        return
    flag = "AUTO-SPEAK" if msg["auto_speak"] else "HOLD (confirm)"
    print(f"\n  >>> {msg['text']!r}")
    print(f"      confidence {msg['confidence']}  [{flag}]  mode={msg.get('mode')}  weights={msg.get('weights')}")
    if msg["deleted"]:
        print(f"      deleted (tics): {msg['deleted']}")
    if msg["unsure"]:
        words = msg["text"].split()
        print(f"      unsure: {[words[i] for i in msg['unsure'] if i < len(words)]}")
    print(f"      timings ms: {msg['timings']}\n")


async def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--script", help="file with one reference sentence per line")
    ap.add_argument("--condition", choices=CONDITIONS, default="other")
    ap.add_argument("--speaker", default="A")
    ap.add_argument("--start", type=int, default=1, help="1-based line of the script to start at")
    ap.add_argument("--no-customer", action="store_true", help="don't open the customer mic")
    args = ap.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")

    from backend.engine import Engine

    def emit(msg: dict) -> None:
        if msg.get("type") in ("tic", "customer", "calib_prompt", "calib_done"):
            print("  [event]", json.dumps(msg))

    engine = Engine(emit=emit, use_customer_mic=not args.no_customer)
    print("Loading models and devices…")
    await engine.start()
    status = engine.status()
    print(json.dumps(status, indent=2))
    if not status["camera"]["ok"]:
        print("!! camera not available – lip reading disabled for this session")

    refs: list[str] = []
    if args.script:
        with open(args.script) as f:
            refs = [ln.strip() for ln in f if ln.strip() and not ln.startswith("#")][args.start - 1 :]
    loop = asyncio.get_running_loop()
    i = 0
    try:
        while True:
            ref = refs[i] if i < len(refs) else ""
            if refs and i >= len(refs):
                print("Script finished.")
                break
            prompt = f"[{args.start + i}/{args.start + len(refs) - 1}] Say: {ref!r}\n" if ref else ""
            cmd = await loop.run_in_executor(None, input, prompt + "Enter = start recording (q = quit, s = skip): ")
            if cmd.strip().lower() == "q":
                break
            if cmd.strip().lower() == "s":
                i += 1
                continue
            engine.ptt_down()
            await loop.run_in_executor(None, input, "  recording… Enter = stop")
            meta = {"condition": args.condition, "speaker": args.speaker, "script": args.script} if ref else {}
            _print_result(await engine.ptt_up(ref=ref, extra_meta=meta))
            i += 1
    finally:
        await asyncio.sleep(0.5)  # let the utterance writer finish
        await engine.stop()
    print(f"Saved utterances are in {SETTINGS.utterances_dir}")


if __name__ == "__main__":
    asyncio.run(main())
