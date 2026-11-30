"""ASR session bookkeeping (no network): timeline mapping, chunk padding, customer-context filters."""

import asyncio

from backend.asr import CustomerContext, StreamingSession, Turn, _Segment
from backend.schema import Word


def session() -> StreamingSession:
    return StreamingSession("test", {}, api_key="x")


def test_word_times_map_through_push_to_talk_gaps():
    s = session()
    # two push-to-talk segments: stream 0-2000 ms recorded at wall 100.0 s, stream 2000+ ms at wall 200.0 s
    s._segments = [_Segment(stream_ms=0, wall_t=100.0), _Segment(stream_ms=2000, wall_t=200.0)]
    words = s._words([{"text": "next", "start": 2500, "end": 2800, "confidence": 0.9}])
    assert abs(words[0].start - 200.5) < 1e-9 and abs(words[0].end - 200.8) < 1e-9


def test_first_word_stamped_across_gap_is_clamped():
    """AssemblyAI may start a turn's first word at the previous turn's end (inside the gap)."""
    s = session()
    s._segments = [_Segment(stream_ms=0, wall_t=100.0), _Segment(stream_ms=2000, wall_t=200.0)]
    words = s._words([{"text": "Change", "start": 1500, "end": 2300, "confidence": 0.99}])
    assert words[0].start == 200.0
    assert abs(words[0].end - 200.3) < 1e-9


def test_short_chunks_are_padded_to_20ms():
    async def run():
        s = session()
        s._loop = asyncio.get_running_loop()
        s.push(b"\x01\x00" * 136, 0.0)  # 8.5 ms at 16 kHz: the API would close the session
        await asyncio.sleep(0)
        pcm, _ = s._queue.get_nowait()
        return len(pcm)

    assert asyncio.run(run()) == 640  # 20 ms * 16 kHz * 2 bytes


def turn(text: str, t0: float, t1: float) -> Turn:
    ws = text.split()
    step = (t1 - t0) / len(ws)
    return Turn(order=0, transcript=text, end_of_turn=True,
                words=[Word(w, t0 + i * step, t0 + (i + 1) * step) for i, w in enumerate(ws)])


def test_customer_question_accepted():
    ctx = CustomerContext()
    assert ctx.accept(turn("Which platform for Union?", 10.0, 11.5))
    assert ctx.current() == "Which platform for Union?"


def test_customer_turn_overlapping_employee_speech_is_rejected():
    ctx = CustomerContext()
    ctx.block(10.0, 12.0)  # employee push-to-talk window
    assert not ctx.accept(turn("platform three next train", 10.2, 11.8))


def test_tts_echo_is_rejected():
    ctx = CustomerContext()
    ctx.spoke("Platform three, next train in five minutes.")
    assert not ctx.accept(turn("platform three next train in five minutes", 30.0, 32.0))
    assert ctx.accept(turn("thank you very much", 40.0, 41.0))
