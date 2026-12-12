"""公開コーパスの短い発話をつなげて、リアルタイム評価用の長い音声（ストリーム）を作る。

  uv run python eval/build_sets.py

出力: eval/data/sets/<set>/<stream>.wav と manifest.json（正解テキスト・各発話の位置）
- reazon-dev / reazon-test : ReazonSpeech テスト（テレビ放送）。発話はシャッフル済みなので前後の文脈はない
- fleurs-dev / fleurs-test : FLEURS 日本語テスト（ニュース・百科事典調の朗読）。文 ID 順に並べるが、隣の文は別の記事で文脈はない
※ どちらも「別々の発話をつなげた音声」で、会議のような長い話の流れ（前後の文脈）は評価できない
発話の間には 0.2〜1.0 秒の間（ごく小さな雑音）を乱数で入れる（seed 固定）。
dev は設定の調整に使い、レポートの数字は test で出す。
"""

from __future__ import annotations

import csv
import io
import json
import random
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf

SR = 16000
DATA = Path(__file__).parent / "data"
OUT = DATA / "sets"
STREAM_SEC = 300.0
GAP = (0.2, 1.0)
NOISE_DB = -60.0
SEED = 20261212


def to16k(a: np.ndarray, sr: int) -> np.ndarray:
    if a.ndim > 1:
        a = a.mean(axis=1)
    if sr != SR:
        n = round(len(a) * SR / sr)
        a = np.interp(np.linspace(0, len(a) - 1, n), np.arange(len(a)), a)
    return a.astype(np.float32)


def reazon_utts():
    for p in sorted((DATA / "reazon").glob("test-*.parquet")):
        for r in pq.read_table(p).to_pylist():
            a, sr = sf.read(io.BytesIO(r["audio"]["bytes"]), dtype="float32")
            yield to16k(a, sr), r["transcription"]


def fleurs_utts():
    with open(DATA / "fleurs" / "test.tsv", encoding="utf-8") as f:
        rows = list(csv.reader(f, delimiter="\t"))
    seen = set()
    rows.sort(key=lambda r: int(r[0]))
    for r in rows:
        sid, fname, raw = int(r[0]), r[1], r[2]
        if sid in seen:  # 同じ文を別の話者が読んだものは 1 つだけ使う
            continue
        seen.add(sid)
        a, sr = sf.read(DATA / "fleurs" / "test" / fname, dtype="float32")
        yield to16k(a, sr), raw


def build(name: str, utts, n_streams: int, rng: random.Random, nrng: np.random.Generator):
    d = OUT / name
    d.mkdir(parents=True, exist_ok=True)
    streams = []
    noise_amp = 10 ** (NOISE_DB / 20)
    for k in range(n_streams):
        parts, items, t = [], [], 0.0
        while t < STREAM_SEC:
            try:
                a, text = next(utts)
            except StopIteration:
                break
            gap = rng.uniform(*GAP)
            g = (nrng.standard_normal(int(gap * SR)) * noise_amp).astype(np.float32)
            parts += [g, a]
            start = t + gap
            t = start + len(a) / SR
            items.append({"start": round(start, 3), "end": round(t, 3), "text": text})
        if not items:
            break
        audio = np.concatenate(parts)
        sid = f"{name}-{k:02d}"
        sf.write(d / f"{sid}.wav", audio, SR, subtype="PCM_16")
        streams.append({"id": sid, "wav": f"{sid}.wav", "sec": round(len(audio) / SR, 1),
                        "ref": "\n".join(i["text"] for i in items), "utts": items})
    (d / "manifest.json").write_text(json.dumps({"set": name, "streams": streams}, ensure_ascii=False, indent=1))
    print(f"{name}: {len(streams)} streams, {sum(s['sec'] for s in streams) / 60:.1f} min")


def main():
    import sys
    which = sys.argv[1:] or ["reazon", "fleurs"]
    # コーパスごとに乱数を分け、片方だけ作り直しても結果が変わらないようにする
    if "reazon" in which:
        rng, nrng = random.Random(SEED), np.random.default_rng(SEED)
        r = reazon_utts()
        build("reazon-dev", r, 4, rng, nrng)  # 約 20 分
        build("reazon-test", r, 12, rng, nrng)  # 約 60 分
    if "fleurs" in which:
        rng, nrng = random.Random(SEED + 1), np.random.default_rng(SEED + 1)
        f = fleurs_utts()
        build("fleurs-dev", f, 2, rng, nrng)  # 約 10 分
        build("fleurs-test", f, 6, rng, nrng)  # 約 30 分


if __name__ == "__main__":
    main()
