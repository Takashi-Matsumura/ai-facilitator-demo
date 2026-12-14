"""会議中の話者の区別（段階 A）。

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
