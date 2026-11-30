"""Fusion-LLM provider latency benchmark (picks the fastest model that returns valid JSON).

    python scripts/bench_llm.py                       # the provider configured in .env
    python scripts/bench_llm.py --candidates groq:llama-3.3-70b-versatile anthropic:claude-haiku-5-5
    python scripts/bench_llm.py --list-models groq    # what an OpenAI-compatible provider serves

Uses the real fusion prompt for a realistic utterance (confusion network,
retrieved phrases, vocabulary), runs N calls per candidate, reports p50/p90
latency and JSON validity, and appends results to eval/results/llm_bench.jsonl.
Keys come from .env: <PROVIDER>_API_KEY (e.g. GROQ_API_KEY), or LLM_API_KEY for the configured one.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backend.align import build_network  # noqa: E402
from backend.config import SETTINGS  # noqa: E402
from backend.fusion import Evidence, LLMClient, build_messages, parse_llm_json  # noqa: E402

PROVIDERS = {  # name -> (provider kind, base url)
    "groq": ("openai_compat", "https://api.groq.com/openai/v1"),
    "cerebras": ("openai_compat", "https://api.cerebras.ai/v1"),
    "openai": ("openai_compat", "https://api.openai.com/v1"),
    "gemini": ("openai_compat", "https://generativelanguage.googleapis.com/v1beta/openai"),
    "openrouter": ("openai_compat", "https://openrouter.ai/api/v1"),
    "anthropic": ("anthropic", ""),
}


def sample_evidence() -> Evidence:
    asr = [("platform", 0.95), ("tree", 0.41), ("next", 0.9), ("train", 0.92), ("in", 0.8), ("five", 0.85), ("minutes", 0.9)]
    lips = [("platform three next train in five minutes", 0.55), ("platform three text train in five minutes", 0.3),
            ("platform free next rain in five minute", 0.15)]
    net = build_network(asr, [(t.split(), p) for t, p in lips], 0.55, 0.45)
    return Evidence(asr_words=asr, lip_hyps=lips, network=net, w_audio=0.55, w_lips=0.45,
                    quality={"asr_conf": 0.82, "snr_db": 14.2, "av_sync": 0.46, "face_frac": 1.0, "tic_frac": 0.0,
                             "lip_conf": 0.61, "mode": "voiced"},
                    customer_question="Which platform for Union?")


def candidate(spec: str) -> LLMClient:
    name, model = spec.split(":", 1)
    kind, base = PROVIDERS[name]
    key = os.environ.get(f"{name.upper()}_API_KEY", "")
    if not key and kind == SETTINGS.llm_provider and (not base or base == SETTINGS.llm_base_url):
        key = SETTINGS.llm_api_key
    return LLMClient(provider=kind, model=model, api_key=key, base_url=base or "https://api.anthropic.com",
                     timeout_s=10.0, fallback_models=[])


async def bench(client: LLMClient, label: str, runs: int) -> dict:
    system, user = build_messages(sample_evidence())
    times, valid, texts, errors = [], 0, [], []
    for _ in range(runs):
        t = time.perf_counter()
        try:
            raw = await client.complete_json(system, user)
            times.append((time.perf_counter() - t) * 1000)
            texts.append(parse_llm_json(raw)["text"])
            valid += 1
        except Exception as exc:
            errors.append(f"{type(exc).__name__}: {str(exc)[:120]}")
    await client.aclose()
    row = {
        "time": time.strftime("%Y-%m-%d %H:%M:%S"), "candidate": label, "runs": runs, "valid_json": valid,
        "p50_ms": round(statistics.median(times)) if times else None,
        "p90_ms": round(statistics.quantiles(times, n=10, method="inclusive")[-1]) if len(times) > 1 else
        (round(times[0]) if times else None),
        "prompt_chars": len(system) + len(user), "example": texts[0] if texts else None,
        "errors": errors[:2],
    }
    return row


async def main() -> None:
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--candidates", nargs="*", default=[])
    ap.add_argument("--runs", type=int, default=8)
    ap.add_argument("--list-models")
    args = ap.parse_args()

    if args.list_models:
        import httpx

        _, base = PROVIDERS[args.list_models]
        key = os.environ.get(f"{args.list_models.upper()}_API_KEY") or SETTINGS.llm_api_key
        r = httpx.get(f"{base}/models", headers={"Authorization": f"Bearer {key}"}, timeout=10)
        print("\n".join(sorted(m["id"] for m in r.json().get("data", []))))
        return

    clients = [(c, candidate(c)) for c in args.candidates] or [
        (f"{SETTINGS.llm_provider}:{SETTINGS.llm_model}", LLMClient(timeout_s=10.0))]
    out = SETTINGS.results_dir / "llm_bench.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    for label, client in clients:
        if not client.configured:
            print(f"{label:45s} skipped (no API key)")
            continue
        row = await bench(client, label, args.runs)
        print(f"{label:45s} p50 {row['p50_ms']} ms  p90 {row['p90_ms']} ms  "
              f"valid {row['valid_json']}/{row['runs']}  -> {row['example']!r}"
              + (f"  errors: {row['errors']}" if row["errors"] else ""))
        with out.open("a") as f:
            f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    asyncio.run(main())
