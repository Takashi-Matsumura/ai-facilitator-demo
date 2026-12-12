"""比較モード：セッションの音声全体を、時間をかけた設定で文字起こしし直す（検証用）。

リアルタイム側との違い:
- 無音で区切った短い断片ではなく、音声全体を Whisper 標準の約30秒単位で処理する
- 直前の文字起こし結果を文脈として渡す（condition_on_previous_text=True）
- 確信度が低い・繰り返しが多いときは temperature を上げて再試行する（Whisper 標準のフォールバック）

mlx-whisper は beam search 未対応のため、探索の効果はここでは比べない。
"""

from __future__ import annotations

import time

import mlx_whisper
import numpy as np

SR = 16000

CONFIGS = [
    {"key": "offline-turbo", "name": "清書A（turbo・全体・文脈あり）", "model": "mlx-community/whisper-large-v3-turbo"},
    {"key": "offline-large", "name": "清書B（large-v3・全体・文脈あり）", "model": "mlx-community/whisper-large-v3-mlx"},
]


def offline_transcribe(audio: np.ndarray, model: str) -> dict:
    t0 = time.perf_counter()
    r = mlx_whisper.transcribe(
        audio,
        path_or_hf_repo=model,
        language="ja",
        condition_on_previous_text=True,
        verbose=None,
    )
    segments = [s["text"].strip() for s in r["segments"] if s["text"].strip()]
    return {"text": "\n".join(segments), "elapsedSec": round(time.perf_counter() - t0, 1)}
