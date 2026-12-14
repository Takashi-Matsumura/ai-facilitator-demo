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
    ("Reed", "ところで、お昼どうします？新しくできたカレー屋さん、気になってるんですよ。"),
    ("Flo", "賛成です。"),
    ("Kyoko", "資料の作成は私が担当して、再来週の水曜日までに下書きを共有します。"),
]
AGENDA = "勉強会のテーマ\n会場と日程\n講師の選定\n資料と案内の準備\n事前アンケート"


# --no-agenda のときは議題を送らない（議題関連度の判定なし。まとめの更新だけを確認する）


def synth(voice: str, text: str) -> np.ndarray:
    with tempfile.TemporaryDirectory() as tmp:
        aiff, wav = Path(tmp) / "a.aiff", Path(tmp) / "a.wav"
        subprocess.run(["say", "-v", voice, "-o", str(aiff), text], check=True)
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(aiff),
                        "-ac", "1", "-ar", str(SR), str(wav)], check=True)
        return sf.read(wav, dtype="float32")[0]


async def main(url: str, speed: float, agenda: str, compare: bool, num_speakers: int | None):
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
        await ws.send(json.dumps({"type": "config", "agenda": agenda, "compare": compare,
                                  "numSpeakers": num_speakers}))
        ready = json.loads(await ws.recv())
        assert ready["type"] == "ready", ready
        print("ready:", ready)

        start = time.perf_counter()
        finals = []
        cleans = []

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
                elif m["type"] == "speaker":
                    print(f"  {now:5.2f}s SPEAKER #{m['id']}: 話者 {m['speaker'] + 1}")
                elif m["type"] == "clean":
                    cleans.append((m, now))
                    who = f" [話者 {'・'.join(str(k + 1) for k in m['speakers'])}]" if m.get("speakers") else ""
                    print(f"  {now:5.2f}s CLEAN  #{m['id']}{who} (速報 {m['replaces']} を置換): {m['text']}  "
                          f"(音声 {m['audioSec']}s / 区切れてから {m['latencySec']}s)")
                elif m["type"] == "label":
                    kind = f"/{m['kind']}" if m["kind"] else ""
                    agenda = f" 議題{m['agenda']}" if m["agenda"] is not None else ""
                    print(f"  {now:5.2f}s LABEL  #{m['id']}: {m['label']}{kind}{agenda} "
                          f"(段階 {m['stage']}, 類似度 {m['score']}, {m['latencyMs']:.0f}ms)")
                elif m["type"] == "topic":
                    print(f"  {now:5.2f}s TOPIC  {m['title']} / いま: {m['current']} "
                          f"({m['utterances']}発話, {m['latencyMs']}ms)\n           要約: {m['summary']}\n"
                          f"           キーワード: {m['keywords']} / 流れ: {m['history']}")
                elif m["type"] == "compare_start":
                    print(f"  {now:5.2f}s COMPARE 開始（音声 {m['audioSec']}s）\n    [リアルタイム] {m['realtime']!r}")
                elif m["type"] == "compare_result":
                    body = m.get("error") or f"{m['elapsedSec']}s {m['text']!r}"
                    print(f"  {now:5.2f}s COMPARE [{m['name']}] {body}")
                elif m["type"] == "compare_done":
                    print(f"  {now:5.2f}s COMPARE 完了")
                elif m["type"] == "relabel_start":
                    print(f"  {now:5.2f}s RELABEL 開始（音声 {m['audioSec']}s）")
                elif m["type"] == "relabel_progress":
                    print(f"  {now:5.2f}s RELABEL {m['phase']} {m['done']}/{m['total']}")
                elif m["type"] == "relabel":
                    print(f"  {now:5.2f}s RELABEL 完了（{m['numSpeakers']} 人, {m['elapsedSec']}s）")
                    for u in m["utterances"]:
                        print(f"           {u['id']}: 話者 {'・'.join(str(k + 1) for k in u['speakers'])}")
                elif m["type"] in ("relabel_error", "error"):
                    print("  ERROR", m["message"])

        rd = asyncio.create_task(reader())
        for i in range(0, len(audio), FRAME):
            await ws.send(audio[i:i + FRAME].tobytes())
            target = start + (i + FRAME) / SR / speed
            await asyncio.sleep(max(0, target - time.perf_counter()))
        await ws.send(json.dumps({"type": "stop"}))
        await asyncio.wait_for(rd, timeout=300 if compare else 30)

    for label, got in (("速報（final）", finals), ("清書（clean）", cleans)):
        if not got:
            continue
        print(f"\n発話の終わり → {label} 受信までの遅延:")
        texts = [(m, at) for m, at in got if m["text"]]
        for (_voice, line), end in zip(LINES, ends):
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
    ap.add_argument("--no-agenda", action="store_true")
    ap.add_argument("--compare", action="store_true", help="比較モード（停止後に清書と比べる）")
    ap.add_argument("--num-speakers", type=int, default=None, help="参加者数（会議後の話者の付け直しに使う）")
    args = ap.parse_args()
    asyncio.run(main(args.url, args.speed, "" if args.no_agenda else AGENDA, args.compare, args.num_speakers))
