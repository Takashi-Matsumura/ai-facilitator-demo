"""ワーカーの動作確認：合成音声を実時間で WebSocket に流し、結果と遅延を表示する。

遅延 = 発話の終わり（音声上の時刻）→ final を受け取るまで。VAD の無音判定待ちを含む。

使い方（ワーカー起動後）: uv run python tests/stream_test.py [--speed 1.0]
"""

import argparse
import asyncio
import json
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import websockets

SR = 16000
FRAME = 1600  # 100ms ずつ送る（ブラウザの送信間隔を想定）
GAP_SEC = 1.0

# すべて架空の会話
LINES = [
    ("Kyoko", "今日の議題は、来月の社内勉強会の企画についてです。"),
    ("Reed", "まずは社内でやってみて、反応を見てから外部講師を検討するのがいいと思います。"),
    ("Flo", "はい、はい。"),
    ("Kyoko", "資料の作成は私が担当して、再来週の水曜日までに下書きを共有します。"),
]
AGENDA = "議題：来月の社内勉強会の企画。テーマ、会場、講師、参加者への案内、事前アンケート、担当と期限。"


def synth(voice: str, text: str) -> np.ndarray:
    with tempfile.TemporaryDirectory() as tmp:
        aiff, wav = Path(tmp) / "a.aiff", Path(tmp) / "a.wav"
        subprocess.run(["say", "-v", voice, "-o", str(aiff), text], check=True)
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(aiff),
                        "-ac", "1", "-ar", str(SR), str(wav)], check=True)
        return sf.read(wav, dtype="float32")[0]


async def main(url: str, speed: float):
    gap = np.zeros(int(SR * GAP_SEC), dtype=np.float32)
    parts, ends, t = [gap], [], len(gap)
    for voice, text in LINES:
        a = synth(voice, text)
        parts += [a, gap]
        t += len(a)
        ends.append(t / SR)
        t += len(gap)
    audio = np.concatenate(parts)

    async with websockets.connect(url, origin="http://localhost:3000") as ws:
        await ws.send(json.dumps({"type": "config", "agenda": AGENDA}))
        assert json.loads(await ws.recv())["type"] == "ready"

        start = time.perf_counter()
        finals = []

        async def reader():
            async for raw in ws:
                m = json.loads(raw)
                now = (time.perf_counter() - start) * speed
                if m["type"] == "partial":
                    print(f"  {now:5.2f}s partial#{m['id']}: {m['text']}")
                elif m["type"] == "final":
                    finals.append((m, now))
                    print(f"  {now:5.2f}s FINAL  #{m['id']}: {m['text']}  "
                          f"(音声 {m['audioSec']}s / 文字起こし {m['latencySec']}s)")
                elif m["type"] == "error":
                    print("  ERROR", m["message"])

        rd = asyncio.create_task(reader())
        for i in range(0, len(audio), FRAME):
            await ws.send(audio[i:i + FRAME].tobytes())
            target = start + (i + FRAME) / SR / speed
            await asyncio.sleep(max(0, target - time.perf_counter()))
        await ws.send(json.dumps({"type": "stop"}))
        await asyncio.wait_for(rd, timeout=30)

    print("\n発話の終わり → final 受信までの遅延:")
    texts = [(m, at) for m, at in finals if m["text"]]
    for (voice, line), end in zip(LINES, ends):
        hit = next(((m, at) for m, at in texts if at >= end), None)
        if hit:
            texts.remove(hit)
            print(f"  {hit[1] - end:5.2f}s  {line}  ->  {hit[0]['text']}")
        else:
            print(f"   (なし)  {line}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="ws://127.0.0.1:8765/ws")
    ap.add_argument("--speed", type=float, default=1.0)
    args = ap.parse_args()
    asyncio.run(main(args.url, args.speed))
