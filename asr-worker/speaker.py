"""会議中の話者の区別（段階 A）と、会議後の付け直し（hybrid）。

速報の区間ごとに CAM++ で声の特徴（話者の埋め込み）を取り、それまでの話者と比べて最も近い人に付ける。
遠ければ新しい話者にする。規則と既定値は eval/run_diar.py の online（段階 A）と同じで、
JVS の模擬会話（test）で 2 人 95.1%、4 人 89.1%、1 区間 p90 23 ms だった。

声の特徴は個人を識別できる情報になりうるので、セッションの間だけメモリに置き、保存しない。
"""

from __future__ import annotations

import os
import threading

import numpy as np

SR = 16000
# 検証で使ったものと同じファイル（sha256 53cab20b…）を、リビジョンを固定して取得する
MODEL_REPO = "csukuangfj/speaker-embedding-models"
MODEL_REVISION = "7829dca2f727a909e19d85983779c16db91a8f98"
MODEL_FILE = "3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx"
MODEL_NAME = "CAM++（3D-Speaker）"

THRESHOLD = float(os.environ.get("SPEAKER_THRESHOLD", "0.6"))  # 同じ人とみなす類似度の下限（dev で選定）
MIN_EMB_SEC = 1.0  # これより短い区間は声の特徴が不安定なので、新しい話者を作らず最も近い人に付ける
MAX_SPEAKERS = 8


class Embedder:
    """CAM++ で声の特徴を取る。sherpa-onnx の抽出器はスレッドから同時に使わないよう、ロックで守る。"""

    def __init__(self, model_path: str):
        import sherpa_onnx

        self._ext = sherpa_onnx.SpeakerEmbeddingExtractor(
            sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=model_path, num_threads=1)
        )
        self._lock = threading.Lock()
        self.model_path = model_path

    def __call__(self, audio: np.ndarray) -> np.ndarray:
        with self._lock:
            st = self._ext.create_stream()
            st.accept_waveform(SR, audio)
            st.input_finished()
            e = np.array(self._ext.compute(st), dtype=np.float32)
        return e / (np.linalg.norm(e) + 1e-9)


def load_embedder() -> Embedder:
    """モデルを取得して読み込む。HF_HUB_OFFLINE=1 でまだ取得していなければ例外になる。"""
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(MODEL_REPO, MODEL_FILE, revision=MODEL_REVISION)
    emb = Embedder(path)
    emb(np.zeros(SR, dtype=np.float32))  # 初回の準備を先に済ませる
    return emb


class SpeakerTracker:
    """1 セッションぶんの話者。各話者の声の特徴の和だけを持つ（区間ごとの特徴は残さない）。"""

    def __init__(self, threshold: float = THRESHOLD, max_speakers: int = MAX_SPEAKERS):
        self.threshold = threshold
        self.max_speakers = max_speakers
        self.sums: list[np.ndarray] = []

    def assign(self, e: np.ndarray, seconds: float) -> int:
        """声の特徴 e（長さ 1 に正規化済み）の区間を誰かに付け、話者の番号（0 始まり）を返す。"""
        sims = [float(e @ (c / np.linalg.norm(c))) for c in self.sums]
        best = int(np.argmax(sims)) if sims else -1
        short = seconds < MIN_EMB_SEC
        if sims and (sims[best] >= self.threshold or short or len(self.sums) >= self.max_speakers):
            if not short:
                self.sums[best] = self.sums[best] + e
            return best
        self.sums.append(e.copy())
        return len(self.sums) - 1

    def clear(self):
        self.sums = []


# ---- 会議後の付け直し（段階 C を改良した hybrid）----
# 区切りの境界だけ pyannote segmentation 3.0（sherpa-onnx）から取り、区間ごとに CAM++ で声の特徴を取り直して
# 会議全体でまとめ直す。規則と既定値は eval/run_diar.py の hybrid と同じで、JVS の模擬会話（test）で
# 人数を推定させると 2 人 96.3%・4 人 97.1%、人数を教えると 98.2%・99.2%、計算は音声の約 0.06 倍だった。

# 検証で使ったものと同じファイル（sha256 220ad67c…）を、リビジョンを固定して取得する
SEG_REPO = "csukuangfj/sherpa-onnx-pyannote-segmentation-3-0"
SEG_REVISION = "9403a6902bb58e3d5ae8c7e77c3422de279db2e0"
SEG_FILE = "model.onnx"
RELABEL_MIN_SHARE = 0.05  # 話した時間がこの割合に満たないまとまりは話者と数えない（外れ値の区間など）
RELABEL_MIN_OFF = 0.0  # 同じ話者の短い無音をつなげない（検証の test と同じ。境界を細かく取る）
MIN_SPAN_SEC = 0.3  # これより短い区間は使わない


class Cancelled(Exception):
    pass


def recluster(spans: list[tuple[float, float]], embs: list[np.ndarray], n_clusters: int, threshold: float,
              min_emb_sec: float, min_share: float) -> list[int]:
    """eval/run_diar.py の recluster と同じ規則（初期ラベルはすべて 0）。
    長い区間の声の特徴を会議全体でまとめ直し、短い区間は最も近い人に付ける。
    n_clusters > 0 なら人数を固定、0 なら距離 1 - threshold で切る。話した時間が min_share に満たない
    まとまりは話者と数えず、最も近い話者に付け直す。人数を固定するときは、その割合以上のまとまりが
    n_clusters 個できるまで細かく切る。"""
    from scipy.cluster.hierarchy import fcluster, linkage

    long_idx = [i for i, (s0, s1) in enumerate(spans) if s1 - s0 >= min_emb_sec]
    out = [0] * len(spans)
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


class Relabeler:
    """会議全体の音声から、話者ごとの区間 [(開始秒, 終わり秒, 話者)] を求める。"""

    def __init__(self, seg_path: str, embedder: Embedder):
        import sherpa_onnx

        self._sd = sherpa_onnx.OfflineSpeakerDiarization(sherpa_onnx.OfflineSpeakerDiarizationConfig(
            segmentation=sherpa_onnx.OfflineSpeakerSegmentationModelConfig(
                pyannote=sherpa_onnx.OfflineSpeakerSegmentationPyannoteModelConfig(model=seg_path)),
            embedding=sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=embedder.model_path),
            # 境界を細かく取るため、まとめ方はわざと細かく分ける（ラベルは使わない）
            clustering=sherpa_onnx.FastClusteringConfig(num_clusters=-1, threshold=0.2),
            min_duration_on=0.3, min_duration_off=RELABEL_MIN_OFF,
        ))
        self._embed = embedder

    def __call__(self, audio: np.ndarray, num_speakers: int | None, progress, cancelled) -> list[tuple[float, float, int]]:
        """progress(phase, done, total) で進み具合を知らせる。cancelled() が真になったら Cancelled を投げる。"""

        def on_seg(done, total):
            progress("segment", int(done), int(total))
            return 1 if cancelled() else 0

        res = self._sd.process(audio, callback=on_seg).sort_by_start_time()
        if cancelled():
            raise Cancelled
        spans = [(r.start, r.end) for r in res if r.end - r.start >= MIN_SPAN_SEC]
        embs = []
        for i, (s0, s1) in enumerate(spans):
            if cancelled():
                raise Cancelled
            embs.append(self._embed(audio[int(s0 * SR):int(s1 * SR)]))
            progress("embed", i + 1, len(spans))
        lab = recluster(spans, embs, num_speakers or 0, THRESHOLD, MIN_EMB_SEC, RELABEL_MIN_SHARE)
        return [(s0, s1, c) for (s0, s1), c in zip(spans, lab)]


def load_relabeler(embedder: Embedder) -> Relabeler:
    from huggingface_hub import hf_hub_download

    return Relabeler(hf_hub_download(SEG_REPO, SEG_FILE, revision=SEG_REVISION), embedder)


def assign_utterances(utts: list[tuple[str, int, int, int | None]], spans: list[tuple[float, float, int]],
                      min_overlap_sec: float = MIN_SPAN_SEC) -> dict[str, tuple[int, list[int]] | None]:
    """発話 (key, 開始サンプル, 終わりサンプル, 会議中の話者) に、付け直した区間の話者を付ける。
    返り値は key → (最も長く話した人, 区間に入っている全員を話した順) 。重なる区間がなければ None。
    番号は、会議中に表示した番号とできるだけ同じになるように付け替える（重なりの長い組から順に対応させる）。"""
    raw: dict[str, tuple[dict[int, float], list[int]]] = {}
    for key, a, b, _ in utts:
        t0, t1 = a / SR, b / SR
        dur: dict[int, float] = {}
        first: dict[int, float] = {}
        for s0, s1, c in spans:
            ov = min(t1, s1) - max(t0, s0)
            if ov > 0:
                dur[c] = dur.get(c, 0.0) + ov
                first.setdefault(c, max(t0, s0))
        if not dur:
            continue
        top = max(dur, key=dur.get)
        order = sorted((c for c, v in dur.items() if v >= min_overlap_sec or c == top), key=first.get)
        raw[key] = (dur, order)

    # 付け直した話者 × 会議中の話者 の重なり（秒）
    m: dict[tuple[int, int], float] = {}
    for key, _, _, old in utts:
        if old is None or key not in raw:
            continue
        for c, v in raw[key][0].items():
            m[(c, old)] = m.get((c, old), 0.0) + v
    mapping: dict[int, int] = {}
    used: set[int] = set()
    for (c, old), _ in sorted(m.items(), key=lambda kv: -kv[1]):
        if c not in mapping and old not in used:
            mapping[c] = old
            used.add(old)
    nxt = 0
    for _, _, c in spans:  # 対応のない話者は、空いている番号を登場順に付ける
        if c not in mapping:
            while nxt in used:
                nxt += 1
            mapping[c] = nxt
            used.add(nxt)

    out: dict[str, tuple[int, list[int]] | None] = {}
    for key, _, _, _ in utts:
        if key not in raw:
            out[key] = None
            continue
        dur, order = raw[key]
        out[key] = (mapping[max(dur, key=dur.get)], [mapping[c] for c in order])
    return out
