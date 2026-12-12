"""文字起こし精度・遅れの評価を 1 条件ぶん実行し、結果を保存する。

  uv run python eval/run_asr.py --set reazon-dev --pipeline realtime --tag baseline
  uv run python eval/run_asr.py --set reazon-dev --pipeline offline --model mlx-community/whisper-large-v3-mlx --tag offline-large

結果:
  eval/results/<set>/<tag>.json      … 条件と集計（コミットする）
  eval/results/raw/<set>/<tag>.json  … ストリームごとの文字起こし全文と区間（コミットしない）
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

import soundfile as sf

sys.path.insert(0, str(Path(__file__).parent))
from metrics import EditCounts, edit_counts, percentile
from pipelines import (
    TURBO,
    LAConfig,
    RealtimeConfig,
    run_local_agreement,
    run_offline,
    run_oracle,
    run_realtime,
    warmup,
)

HERE = Path(__file__).parent
SPEECH_FAST_SEC = 1.5  # 速報の遅れ基準
CLEAN_SEC = 10.0  # 清書の遅れ基準


def git_rev() -> str:
    try:
        rev = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
        dirty = subprocess.call(["git", "diff", "--quiet", "--", "eval"]) != 0
        return rev + ("+dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True)
    ap.add_argument("--pipeline", choices=["realtime", "offline", "oracle", "la"], required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--model", default=TURBO)
    ap.add_argument("--limit", type=int, default=0, help="先頭 N ストリームだけ（動作確認用）")
    for f, v in asdict(RealtimeConfig()).items():
        if f == "model":
            continue
        t = (lambda s: s.lower() in ("1", "true", "yes")) if isinstance(v, bool) else type(v)
        ap.add_argument("--" + f.replace("_", "-"), type=t, default=v)
    ap.add_argument("--la-min-chunk-sec", type=float, default=LAConfig.min_chunk_sec)
    ap.add_argument("--la-buffer-trim-sec", type=float, default=LAConfig.buffer_trim_sec)
    ap.add_argument("--la-prompt-chars", type=int, default=LAConfig.prompt_chars)
    args = ap.parse_args()

    cfg = RealtimeConfig(model=args.model, **{f: getattr(args, f) for f in asdict(RealtimeConfig()) if f != "model"})
    la_cfg = LAConfig(model=args.model, min_chunk_sec=args.la_min_chunk_sec,
                      buffer_trim_sec=args.la_buffer_trim_sec, prompt_chars=args.la_prompt_chars)
    manifest = json.loads((HERE / "data" / "sets" / args.set / "manifest.json").read_text())
    streams = manifest["streams"][: args.limit or None]

    warmup(args.model)
    if cfg.clean_model:
        warmup(cfg.clean_model)
    total = EditCounts()
    per, raw = [], []
    lat, first, audio_sec, compute_sec, forced = [], [], 0.0, 0.0, 0
    fast_total, fast_lat, fast_first, two_pass = EditCounts(), [], [], False
    t_all = time.perf_counter()
    for s in streams:
        audio, _ = sf.read(HERE / "data" / "sets" / args.set / s["wav"], dtype="float32")
        if args.pipeline == "realtime":
            res = run_realtime(audio, cfg)
        elif args.pipeline == "la":
            res = run_local_agreement(audio, la_cfg)
        elif args.pipeline == "oracle":
            res = run_oracle(audio, s["utts"], cfg)
        else:
            res = run_offline(audio, args.model)
        c = edit_counts(s["ref"], res["text"])
        total += c
        audio_sec += s["sec"]
        compute_sec += res["computeSec"]
        for seg in res["segments"]:
            lat.append(seg["latency"])
            if seg["first_text"] is not None:
                first.append(seg["first_text"] - seg["start"])
            forced += seg["forced"]
        per.append({"id": s["id"], "sec": s["sec"], **c.as_dict(), "computeSec": res["computeSec"]})
        if "fastText" in res:  # 2 段構え：速報の精度と遅れも記録する
            two_pass = True
            fast_total += edit_counts(s["ref"], res["fastText"])
            fast_lat += [seg["latency"] for seg in res["fastSegments"]]
            fast_first += [seg["first_text"] - seg["start"] for seg in res["fastSegments"]
                           if seg["first_text"] is not None]
        raw.append({"id": s["id"], "ref": s["ref"], "hyp": res["text"], "segments": res["segments"],
                    "fastHyp": res.get("fastText"), "fastSegments": res.get("fastSegments")})
        print(f"{s['id']}: CER {c.cer:.3f}  (S{c.sub} D{c.dele} I{c.ins}/{c.ref_len})  compute {res['computeSec']}s",
              flush=True)

    def r(x):
        return None if x is None else round(x, 3)

    summary = {
        "set": args.set, "tag": args.tag, "pipeline": args.pipeline,
        "config": {"offline": {"model": args.model}, "la": asdict(la_cfg)}.get(args.pipeline, asdict(cfg)),
        "env": {"machine": platform.machine(), "mac": platform.mac_ver()[0], "python": platform.python_version(),
                "mlx_whisper": version("mlx-whisper"), "silero_vad": version("silero-vad"), "git": git_rev()},
        "streams": len(streams), "audioMin": round(audio_sec / 60, 1),
        "total": total.as_dict(),
        "rtf": r(compute_sec / audio_sec),
        "latency": None if not lat else {
            "segments": len(lat), "forcedSplits": forced,
            "p50": r(percentile(lat, 50)), "p90": r(percentile(lat, 90)), "max": r(max(lat)),
            f"within{SPEECH_FAST_SEC}s": r(sum(x <= SPEECH_FAST_SEC for x in lat) / len(lat)),
            f"within{CLEAN_SEC:.0f}s": r(sum(x <= CLEAN_SEC for x in lat) / len(lat)),
            "firstTextP50": r(percentile(first, 50)),
        },
        "fast": None if not two_pass else {
            "total": fast_total.as_dict(),
            "p50": r(percentile(fast_lat, 50)), "p90": r(percentile(fast_lat, 90)),
            f"within{SPEECH_FAST_SEC}s": r(sum(x <= SPEECH_FAST_SEC for x in fast_lat) / len(fast_lat)),
            "firstTextP50": r(percentile(fast_first, 50)),  # 発話開始から最初に文字が出るまで
        },
        "wallSec": round(time.perf_counter() - t_all, 1),
        "perStream": per,
    }
    out = HERE / "results" / args.set / f"{args.tag}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=1))
    rawp = HERE / "results" / "raw" / args.set / f"{args.tag}.json"
    rawp.parent.mkdir(parents=True, exist_ok=True)
    rawp.write_text(json.dumps(raw, ensure_ascii=False, indent=1))
    print(json.dumps({k: summary[k] for k in ("tag", "total", "rtf", "latency")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
