"""話者の区別（ダイアライゼーション）の評価用に、話者が分かる短い発話をつないで模擬会話を作る。

  uv run python eval/diar_sets.py tts            # 合成音声（macOS の say）。仕組みの動作確認だけに使う
  uv run python eval/diar_sets.py jvs            # JVS コーパス（eval/data/jvs/ に展開したもの）

出力: eval/data/diar/<set>/<conv>.wav と manifest.json（各発話の開始・終了・話者・テキスト）
- 話者の数（2 名・4 名）、相づち（1 秒未満の短い発話）、声の重なりを条件として変える
- 読み上げ音声をつなぐと、話者ごとのマイク・部屋の違いで区別できてしまう。これを減らすため、
  --room で全発話の音量をそろえ、同じ部屋の響き（合成した残響）と同じ背景雑音を付ける
- JVS（東京大学 高道研究室、100 名の読み上げ。非商用の研究に利用可）は再配布しないので、
  作った音声は eval/data/（gitignore）にだけ置く
- 話者は jvs001〜050 を dev（しきい値などの調整用）、jvs051〜100 を test（報告用）に分ける
"""

from __future__ import annotations

import argparse
import json
import random
import subprocess
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import soundfile as sf

SR = 16000
DATA = Path(__file__).parent / "data"
OUT = DATA / "diar"
SEED = 20261213
TARGET_DBFS = -26.0


@dataclass
class Clip:
    speaker: str
    audio: np.ndarray
    text: str
    gender: str = ""


@dataclass
class Cond:
    """模擬会話の条件。"""
    n_speakers: int = 2
    conv_sec: float = 600.0
    gap: tuple[float, float] = (0.2, 1.0)
    backchannel: float = 0.0  # 発話のあとに、別の話者の相づち（1 秒未満）を挟む確率
    overlap: float = 0.0  # 次の発話が、前の発話の終わりに 0.3〜1.0 秒重なる確率
    same_gender: bool = False  # 同じ性別の話者だけで組む（声が似て難しい）
    room: bool = False  # 音量をそろえ、同じ部屋の響きと背景雑音を付ける


def to16k(a: np.ndarray, sr: int) -> np.ndarray:
    if a.ndim > 1:
        a = a.mean(axis=1)
    if sr != SR:
        n = round(len(a) * SR / sr)
        a = np.interp(np.linspace(0, len(a) - 1, n), np.arange(len(a)), a)
    return a.astype(np.float32)


def trim(a: np.ndarray, db: float = -40.0) -> np.ndarray:
    """前後の無音を落とす（発話の正解区間を音声に合わせるため）。"""
    thr = 10 ** (db / 20) * max(np.abs(a).max(), 1e-9)
    idx = np.flatnonzero(np.abs(a) > thr)
    return a[idx[0]: idx[-1] + 1] if len(idx) else a


def normalize(a: np.ndarray, dbfs: float = TARGET_DBFS) -> np.ndarray:
    rms = np.sqrt(np.mean(a ** 2)) + 1e-9
    return (a * (10 ** (dbfs / 20) / rms)).astype(np.float32)


# ---- 話者が分かる発話の集まり

TTS_VOICES = {"Kyoko": "F", "Flo": "F", "Sandy": "F", "Shelley": "F", "Grandma": "F",
              "Reed": "M", "Eddy": "M", "Rocko": "M", "Grandpa": "M"}
TTS_SHORT = ["はい。", "ええ。", "なるほど。", "そうですね。", "うん。"]


def tts_pool(per_voice: int, rng: random.Random) -> dict[str, list[Clip]]:
    """合成音声。文は FLEURS の dev のテキストを使う（音声は使わない）。"""
    texts = [u["text"] for s in json.loads((DATA / "sets" / "fleurs-dev" / "manifest.json").read_text())["streams"]
             for u in s["utts"]]
    pool: dict[str, list[Clip]] = {}
    with tempfile.TemporaryDirectory() as d:
        aiff, wav = Path(d) / "a.aiff", Path(d) / "a.wav"
        for v, g in TTS_VOICES.items():
            for text in rng.sample(texts, per_voice) + TTS_SHORT:
                subprocess.run(["say", "-v", v, "-o", aiff, text], check=True)
                subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", aiff, "-ac", "1", "-ar", str(SR), wav],
                               check=True)
                a, sr = sf.read(wav, dtype="float32")
                pool.setdefault(v, []).append(Clip(v, trim(to16k(a, sr)), text, g))
    return pool


def jvs_pool(split: str) -> dict[str, list[Clip]]:
    """JVS の parallel100 と nonpara30（1 人 130 文）。split: dev = jvs001〜050、test = jvs051〜100。"""
    root = next((DATA / "jvs").rglob("gender_f0range.txt")).parent
    gender = {}
    for line in (root / "gender_f0range.txt").read_text().splitlines()[1:]:
        f = line.split()
        if len(f) >= 2:
            gender[f[0]] = "M" if f[1].upper().startswith("M") else "F"
    lo, hi = (1, 50) if split == "dev" else (51, 100)
    pool: dict[str, list[Clip]] = {}
    for k in range(lo, hi + 1):
        spk = f"jvs{k:03d}"
        for sub in ("parallel100", "nonpara30"):
            d = root / spk / sub
            texts = {}
            for line in (d / "transcripts_utf8.txt").read_text(encoding="utf-8").splitlines():
                if ":" in line:
                    key, text = line.split(":", 1)
                    texts[key] = text
            for w in sorted((d / "wav24kHz16bit").glob("*.wav")):
                if w.stem not in texts:  # 録音の欠けた文がある
                    continue
                a, sr = sf.read(w, dtype="float32")
                pool.setdefault(spk, []).append(Clip(spk, trim(to16k(a, sr)), texts[w.stem], gender.get(spk, "")))
    return pool


# ---- 部屋の響きと雑音（合成。外部データの取得とライセンスの問題を避ける）


def room_ir(rng: np.random.Generator, rt60: float = 0.45) -> np.ndarray:
    """指数減衰する雑音で、会議室程度の残響（RT60 約 0.45 秒）を作る。全話者に同じものを使う。"""
    n = int(rt60 * 1.2 * SR)
    t = np.arange(n) / SR
    ir = rng.standard_normal(n) * np.exp(-6.9 * t / rt60)
    ir[0] = 1.0 / 0.3  # 直接音を残響より強くする
    return (ir / np.abs(ir).sum() * 8).astype(np.float32)


def hum_noise(n: int, rng: np.random.Generator) -> np.ndarray:
    """空調音に近い、低い周波数の多い雑音（ブラウン雑音を高域通過したもの）。"""
    w = np.cumsum(rng.standard_normal(n))
    w -= np.convolve(w, np.ones(SR) / SR, mode="same")  # 直流のずれを落とす
    return (w / (np.std(w) + 1e-9)).astype(np.float32)


# ---- 会話を組む


def build_conv(pool: dict[str, list[Clip]], cond: Cond, rng: random.Random, nrng: np.random.Generator):
    spks = sorted(pool)
    if cond.same_gender:
        g = rng.choice(["F", "M"])
        cands = [s for s in spks if pool[s][0].gender == g]
        spks = cands if len(cands) >= cond.n_speakers else spks
    chosen = rng.sample(spks, cond.n_speakers)
    long = {s: [c for c in pool[s] if len(c.audio) >= 1.0 * SR] for s in chosen}
    short = {s: [c for c in pool[s] if len(c.audio) < 1.0 * SR] for s in chosen}
    items: list[dict] = []  # 発話：start, end, speaker, text
    placed: list[tuple[int, np.ndarray]] = []
    t, prev = 0.5, None
    while t < cond.conv_sec:
        spk = rng.choice([s for s in chosen if s != prev])
        clip = rng.choice(long[spk])
        start = t
        if items and rng.random() < cond.overlap:
            start = max(items[-1]["start"] + 0.5, t - rng.uniform(0.3, 1.0))
        placed.append((int(start * SR), clip.audio))
        end = start + len(clip.audio) / SR
        items.append({"start": round(start, 3), "end": round(end, 3), "speaker": spk, "text": clip.text})
        t = max(t, end)
        if rng.random() < cond.backchannel:
            other = rng.choice([s for s in chosen if s != spk])
            if short[other]:
                bc = rng.choice(short[other]).audio
            else:  # 短い発話が無い話者は、発話の先頭 0.7 秒を相づちの代わりにする
                bc = rng.choice(long[other]).audio[: int(0.7 * SR)]
            bs = t + rng.uniform(0.1, 0.4)
            placed.append((int(bs * SR), bc))
            items.append({"start": round(bs, 3), "end": round(bs + len(bc) / SR, 3), "speaker": other,
                          "text": "", "backchannel": True})
            t = bs + len(bc) / SR
        prev = spk
        t += rng.uniform(*cond.gap)
    audio = np.zeros(int((t + 0.5) * SR), np.float32)
    ir = room_ir(nrng) if cond.room else None
    for pos, a in placed:
        if cond.room:
            a = np.convolve(normalize(a), ir)[: len(a) + int(0.3 * SR)]
        audio[pos: pos + len(a)] += a[: len(audio) - pos]
    if cond.room:
        audio += hum_noise(len(audio), nrng) * 10 ** ((TARGET_DBFS - 20) / 20)  # 声より 20 dB 小さい雑音
    else:
        audio += (nrng.standard_normal(len(audio)) * 1e-3).astype(np.float32)
    peak = np.abs(audio).max()
    if peak > 0.99:
        audio *= 0.99 / peak
    items.sort(key=lambda x: x["start"])
    return audio, items, chosen


SETS = {
    # 名前: (発話の集まり, 本数, 条件)。jvs-dev-* で調整し、jvs-test-* で報告する
    "tts-2": ("tts", 2, Cond(n_speakers=2, conv_sec=180)),
    "tts-4": ("tts", 2, Cond(n_speakers=4, conv_sec=180)),
}
for _split in ("dev", "test"):
    _n = 3 if _split == "dev" else 6
    SETS |= {
        f"jvs-{_split}-2": ("jvs-" + _split, _n, Cond(n_speakers=2)),
        f"jvs-{_split}-2-room": ("jvs-" + _split, _n, Cond(n_speakers=2, room=True)),
        f"jvs-{_split}-2-same": ("jvs-" + _split, _n, Cond(n_speakers=2, same_gender=True, room=True)),
        f"jvs-{_split}-4": ("jvs-" + _split, _n, Cond(n_speakers=4)),
        f"jvs-{_split}-4-room": ("jvs-" + _split, _n, Cond(n_speakers=4, room=True)),
        f"jvs-{_split}-2-bc": ("jvs-" + _split, _n, Cond(n_speakers=2, backchannel=0.3, room=True)),
        f"jvs-{_split}-4-ov": ("jvs-" + _split, _n, Cond(n_speakers=4, overlap=0.05, backchannel=0.2, room=True)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("source", choices=["tts", "jvs"])
    ap.add_argument("--only", nargs="*", help="作るセット名（省略時はその source の全セット）")
    args = ap.parse_args()
    pools: dict[str, dict[str, list[Clip]]] = {}
    for name, (src, n, cond) in SETS.items():
        if not src.startswith(args.source) or (args.only and name not in args.only):
            continue
        if src not in pools:
            pools[src] = tts_pool(12, random.Random(SEED)) if src == "tts" else jvs_pool(src.split("-")[1])
            print(f"{src}: 話者 {len(pools[src])} 人、発話 {sum(len(v) for v in pools[src].values())} 件")
        pool = pools[src]
        # セットごとに乱数を分け、1 つだけ作り直しても他が変わらないようにする
        seed = SEED + sum(map(ord, name))
        rng, nrng = random.Random(seed), np.random.default_rng(seed)
        d = OUT / name
        d.mkdir(parents=True, exist_ok=True)
        convs = []
        for k in range(n):
            audio, items, chosen = build_conv(pool, cond, rng, nrng)
            cid = f"{name}-{k:02d}"
            sf.write(d / f"{cid}.wav", audio, SR, subtype="PCM_16")
            convs.append({"id": cid, "wav": f"{cid}.wav", "sec": round(len(audio) / SR, 1),
                          "speakers": chosen, "utts": items})
        (d / "manifest.json").write_text(json.dumps(
            {"set": name, "cond": asdict(cond), "convs": convs}, ensure_ascii=False, indent=1))
        print(f"{name}: {len(convs)} 本、{sum(c['sec'] for c in convs) / 60:.1f} 分")


if __name__ == "__main__":
    main()
