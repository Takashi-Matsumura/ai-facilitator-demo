"""模擬会話（eval/diar_sets.py）で、話者の区別を測る。

  uv run python eval/run_diar.py --set tts-2 --method offline --emb campplus --tag off-campplus

--method offline：会議後（段階 C）。sherpa-onnx の話者分け（pyannote segmentation 3.0 で区切り、
  声の特徴でまとめる）を会話全体に一度にかける
--method hybrid：段階 C の改良案。区切りの境界だけ sherpa から取り、区間ごとに声の特徴を取り直して会話全体でまとめ直す
--method online：アプリの速報と同じ区切り（Silero VAD、300 ms の無音、上限 10 秒）の区間ごとに声の特徴を取り、
  段階 A = その場で、それまでの話者と比べて最も近い人に付ける（遠ければ新しい話者）
  段階 B = 会話の終わりに、たまった声の特徴を全部まとめ直して付け直す（清書のたびに行う場合の最終形）
  短い区間（--min-emb-sec 未満）は声の特徴が不安定なので、新しい話者は作らず、最も近い人に付けるだけにする
--num-speakers：人数を教える（0 なら推定させる。そのときは --threshold でまとめ方を決める）
結果: eval/results/diar/<set>/<tag>.json（数値だけ。音声・テキストは書かない）
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import time
from pathlib import Path

import numpy as np
import sherpa_onnx
import soundfile as sf
from diar_metrics import score
from pipelines import SR, VAD_CHUNK, Segmenter
from scipy.cluster.hierarchy import fcluster, linkage

HERE = Path(__file__).parent
DATA = HERE / "data"
MODELS = DATA / "diar-models"
SEG_MODEL = MODELS / "sherpa-onnx-pyannote-segmentation-3-0" / "model.onnx"
EMB = {
    "campplus": "3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx",
    "wespeaker": "wespeaker_en_voxceleb_resnet34_LM.onnx",
    "titanet": "nemo_en_titanet_small.onnx",
}


def offline(emb: str, num_speakers: int, threshold: float, min_off: float = 0.5):
    def make(n: int):
        return sherpa_onnx.OfflineSpeakerDiarization(sherpa_onnx.OfflineSpeakerDiarizationConfig(
            segmentation=sherpa_onnx.OfflineSpeakerSegmentationModelConfig(
                pyannote=sherpa_onnx.OfflineSpeakerSegmentationPyannoteModelConfig(model=str(SEG_MODEL))),
            embedding=sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=str(MODELS / EMB[emb])),
            clustering=sherpa_onnx.FastClusteringConfig(num_clusters=n, threshold=threshold),
            min_duration_on=0.3, min_duration_off=min_off,
        ))

    estimator = make(-1)

    def run(audio: np.ndarray, n_true: int):
        sd = make(n_true) if num_speakers else estimator
        res = sd.process(audio).sort_by_start_time()
        return {"C": [(r.start, r.end, f"s{r.speaker}") for r in res]}, {}

    return run


MAX_SPEAKERS = 8  # 人数を教えないときの上限


def embedder(emb: str):
    ext = sherpa_onnx.SpeakerEmbeddingExtractor(
        sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=str(MODELS / EMB[emb]), num_threads=1))

    def embed(a: np.ndarray) -> np.ndarray:
        st = ext.create_stream()
        st.accept_waveform(SR, a)
        st.input_finished()
        e = np.array(ext.compute(st), dtype=np.float32)
        return e / (np.linalg.norm(e) + 1e-9)

    return embed


def recluster(spans: list[tuple[float, float]], embs: list[np.ndarray], labels: list[int], n_clusters: int,
              threshold: float, min_emb_sec: float, min_share: float = 0.0) -> list[int]:
    """長い区間の声の特徴を会話全体でまとめ直し、短い区間は最も近い人に付ける。
    n_clusters > 0 なら人数を固定、0 なら距離 1 - threshold で切る。
    min_share > 0 なら、話した時間がその割合に満たないまとまり（外れ値の区間など）は話者と数えず、
    最も近い話者に付け直す。人数を固定するときは、その割合以上のまとまりが n_clusters 個できるまで細かく切る。"""
    long_idx = [i for i, (s0, s1) in enumerate(spans) if s1 - s0 >= min_emb_sec]
    out = list(labels)
    if len(long_idx) < 2:
        return out
    x = np.stack([embs[i] for i in long_idx])
    dur = np.array([spans[i][1] - spans[i][0] for i in long_idx])
    z = linkage(x, method="average", metric="cosine")

    def shares(cl: np.ndarray) -> dict[int, float]:
        return {int(c): float(dur[cl == c].sum() / dur.sum()) for c in set(cl)}

    if n_clusters:
        for k in range(n_clusters, len(long_idx) + 1):
            cl = fcluster(z, t=k, criterion="maxclust")
            sh = shares(cl)
            if sum(v >= min_share for v in sh.values()) >= n_clusters:
                break
        keep = sorted(sh, key=sh.get, reverse=True)[:n_clusters]
    else:
        cl = fcluster(z, t=1 - threshold, criterion="distance")
        sh = shares(cl)
        keep = [c for c, v in sh.items() if v >= min_share] or [max(sh, key=sh.get)]
    cents = {c: x[cl == c].mean(0) for c in keep}
    for j, i in enumerate(long_idx):
        c = int(cl[j])
        out[i] = c if c in cents else max(cents, key=lambda k: float(x[j] @ cents[k]))
    for i in range(len(spans)):
        if i not in long_idx:
            out[i] = max(cents, key=lambda c: float(embs[i] @ cents[c]))
    return out


def hybrid(emb: str, num_speakers: int, threshold: float, min_emb_sec: float, min_off: float,
           min_share: float):
    """段階 C の改良案：区切りの境界だけ sherpa（pyannote）から取り、区間ごとに声の特徴を取り直して
    会話全体でまとめ直す（sherpa の窓単位のまとめ方を使わない）。"""
    seg_sd = sherpa_onnx.OfflineSpeakerDiarization(sherpa_onnx.OfflineSpeakerDiarizationConfig(
        segmentation=sherpa_onnx.OfflineSpeakerSegmentationModelConfig(
            pyannote=sherpa_onnx.OfflineSpeakerSegmentationPyannoteModelConfig(model=str(SEG_MODEL))),
        embedding=sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=str(MODELS / EMB[emb])),
        # 境界を細かく取るため、まとめ方はわざと細かく分ける（ラベルは使わない）
        clustering=sherpa_onnx.FastClusteringConfig(num_clusters=-1, threshold=0.2),
        min_duration_on=0.3, min_duration_off=min_off,
    ))
    embed = embedder(emb)

    def run(audio: np.ndarray, n_true: int):
        res = seg_sd.process(audio).sort_by_start_time()
        spans = [(r.start, r.end) for r in res if r.end - r.start >= 0.3]
        embs = [embed(audio[int(s0 * SR):int(s1 * SR)]) for s0, s1 in spans]
        lab = recluster(spans, embs, [0] * len(spans), n_true if num_speakers else 0, threshold, min_emb_sec,
                        min_share)
        return {"C": [(s0, s1, f"s{c}") for (s0, s1), c in zip(spans, lab)]}, {}

    return run


def online(emb: str, num_speakers: int, threshold: float, min_emb_sec: float):
    embed = embedder(emb)

    def run(audio: np.ndarray, n_true: int):
        cap = n_true if num_speakers else MAX_SPEAKERS
        seg = Segmenter(300, 0.5, 0.3, 10.0, 5.0)  # server.py の速報と同じ区切り
        segs: list[tuple[float, float, np.ndarray]] = []
        for k in range(len(audio) // VAD_CHUNK):
            ev = seg.push(audio[k * VAD_CHUNK:(k + 1) * VAD_CHUNK], (k + 1) * VAD_CHUNK / SR)
            if ev is not None and ev[0] == "end":
                segs.append((ev[2], ev[3], ev[1]))
        if (ev := seg.flush(len(audio) / SR)) is not None:
            segs.append((ev[2], ev[3], ev[1]))
        segs = [x for x in segs if len(x[2]) >= 0.4 * SR]  # アプリと同じく 0.4 秒未満は扱わない

        # 段階 A：その場で付ける
        sums: list[np.ndarray] = []
        labels, embs, emb_ms = [], [], []
        for start, end, a in segs:
            t0 = time.perf_counter()
            e = embed(a)
            emb_ms.append((time.perf_counter() - t0) * 1000)
            embs.append(e)
            sims = [float(e @ (c / np.linalg.norm(c))) for c in sums]
            best = int(np.argmax(sims)) if sims else -1
            short = end - start < min_emb_sec
            if sims and (sims[best] >= threshold or short or len(sums) >= cap):
                labels.append(best)
                if not short:
                    sums[best] = sums[best] + e
            else:
                sums.append(e.copy())
                labels.append(len(sums) - 1)
        hyp_a = [(s0, s1, f"s{lab}") for (s0, s1, _), lab in zip(segs, labels)]

        # 段階 B：会話の終わりに、長い区間の声の特徴をまとめ直し、短い区間は最も近い人に付ける
        lab_b = recluster([(s0, s1) for s0, s1, _ in segs], embs, labels, cap if num_speakers else 0,
                          threshold, min_emb_sec)
        hyp_b = [(s0, s1, f"s{lab}") for (s0, s1, _), lab in zip(segs, lab_b)]
        return {"A": hyp_a, "B": hyp_b}, {"embMs": emb_ms}

    return run


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True)
    ap.add_argument("--method", choices=["offline", "hybrid", "online"], default="offline")
    ap.add_argument("--emb", choices=sorted(EMB), default="campplus")
    ap.add_argument("--num-speakers", type=int, default=0, help="1 以上なら正解の人数を教える（値は使わず正解の人数）")
    ap.add_argument("--threshold", type=float, default=0.5,
                    help="offline：まとめる距離のしきい値 / online：同じ人とみなす類似度の下限")
    ap.add_argument("--min-emb-sec", type=float, default=1.0)
    ap.add_argument("--min-share", type=float, default=0.05,
                    help="hybrid：話した時間がこの割合に満たないまとまりは話者と数えない")
    ap.add_argument("--min-off", type=float, default=0.5, help="offline：同じ話者のこれより短い無音はつなげる（秒）")
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()

    manifest = json.loads((DATA / "diar" / args.set / "manifest.json").read_text())
    run = {"offline": lambda: offline(args.emb, args.num_speakers, args.threshold, args.min_off),
           "hybrid": lambda: hybrid(args.emb, args.num_speakers, args.threshold, args.min_emb_sec, args.min_off,
                                         args.min_share),
           "online": lambda: online(args.emb, args.num_speakers, args.threshold, args.min_emb_sec)}[args.method]()
    per: dict[str, list[dict]] = {}
    wall, audio_sec, emb_ms = 0.0, 0.0, []
    for c in manifest["convs"]:
        audio, _ = sf.read(DATA / "diar" / args.set / c["wav"], dtype="float32")
        t0 = time.perf_counter()
        hyps, extra = run(audio, len(c["speakers"]))
        dt = time.perf_counter() - t0
        wall += dt
        audio_sec += len(audio) / SR
        emb_ms += extra.get("embMs", [])
        for stage, hyp in hyps.items():
            s = score(c["utts"], hyp)
            per.setdefault(stage, []).append(
                {"id": c["id"], "sec": c["sec"], **{k: (round(v, 4) if isinstance(v, float) else v)
                                                   for k, v in s.items()}})
            print(f"{c['id']} [{stage}]: 正解率 {s['acc']:.3f}  DER {s['der']:.3f}  人数 {s['nHyp']}/{s['nRef']}",
                  flush=True)

    def stage_summary(rows: list[dict]) -> dict:
        def mean(k):
            v = [p[k] for p in rows if p[k] is not None]
            return round(float(np.mean(v)), 4) if v else None
        refsec = sum(p["refSec"] for p in rows)
        return {
            "acc": mean("acc"), "bcAcc": mean("bcAcc"),
            # DER は話した時間で重み付けした平均
            "der": round(sum(p["der"] * p["refSec"] for p in rows) / refsec, 4),
            "confusion": round(sum(p["confusion"] * p["refSec"] for p in rows) / refsec, 4),
            "countOk": round(sum(p["countOk"] for p in rows) / len(rows), 3),
            "perConv": rows,
        }

    summary = {
        "set": args.set, "tag": args.tag, "method": args.method, "emb": args.emb,
        "numSpeakersGiven": bool(args.num_speakers), "threshold": args.threshold, "minEmbSec": args.min_emb_sec, "minOff": args.min_off,
                "minShare": args.min_share,
        "cond": manifest["cond"],
        "env": {"machine": platform.machine(), "mac": platform.mac_ver()[0], "sherpa_onnx": sherpa_onnx.__version__,
                "git": subprocess.run(["git", "describe", "--always", "--dirty"], check=False, capture_output=True,
                                      text=True, cwd=HERE).stdout.strip()},
        "convs": len(manifest["convs"]), "audioMin": round(audio_sec / 60, 1), "rtf": round(wall / audio_sec, 4),
        "stages": {k: stage_summary(v) for k, v in per.items()},
    }
    if emb_ms:  # 区間 1 つあたりの声の特徴の計算時間（段階 A の追加の待ち時間）
        summary["embMs"] = {"p50": round(float(np.percentile(emb_ms, 50)), 1),
                            "p90": round(float(np.percentile(emb_ms, 90)), 1), "max": round(max(emb_ms), 1)}
    out = HERE / "results" / "diar" / args.set / f"{args.tag}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=1))
    brief = {k: {m: v[m] for m in ("acc", "bcAcc", "der", "countOk")} for k, v in summary["stages"].items()}
    print(json.dumps({"tag": args.tag, "rtf": summary["rtf"], "embMs": summary.get("embMs"), **brief},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
