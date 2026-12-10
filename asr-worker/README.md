# asr-worker（リアルタイム文字起こしワーカー・試作）

ブラウザから WebSocket で受け取った音声を、Silero VAD で発話ごとに区切り、
mlx-whisper（large-v3-turbo）で文字起こしする。確定した発話は、議題に関係するかを
3段階（ルール → ruri-v3 の埋め込み類似度 → Qwen3-4B）で判定する（`relevance.py`）。Apple Silicon 専用。

- 音声はメモリ上でのみ扱い、保存しない
- `127.0.0.1:8765` でのみ待ち受け、Origin を許可リスト（`ALLOWED_ORIGINS`）で検証する
- 既定で `HF_HUB_OFFLINE=1`。外部へ通信しない

## 起動

```sh
# 初回のみ：モデル（whisper / ruri / Qwen）を取得（このときだけ Hugging Face に接続する）
HF_HUB_OFFLINE=0 uv run python server.py   # "model ready" が出たら Ctrl+C

# 通常の起動
uv run python server.py
```

続けてプロジェクトルートで `npm run dev` を実行し、http://localhost:3000 を開く。

## 動作確認（マイク不要）

```sh
uv run python tests/stream_test.py
```

合成音声を実時間で流し込み、途中結果・確定結果と、発話の終わりから確定までの遅延を表示する。

## 議題関連度判定の評価

```sh
uv run python eval/relevance_eval.py --hi 0.83 --lo 0.79   # 方式 b / abc / ac を比較
uv run python eval/relevance_eval.py --dist                 # 類似度の分布（しきい値の目安）
```

評価データ `eval/meetings.json` は架空の会議3つ・79発話。しきい値はこのデータで決めたため、
段階Bの数値は実際より良く出ている可能性がある。

## 環境変数

| 変数 | 既定値 |
|---|---|
| `ASR_MODEL` | `mlx-community/whisper-large-v3-turbo` |
| `ASR_PORT` | `8765` |
| `RELEVANCE` | `1`（`0` で判定を無効化し、モデルを読み込まない） |
| `RELEVANCE_MODE` | `abc`（`b` / `abc` / `ac`） |
| `RELEVANCE_HI` / `RELEVANCE_LO` | `0.83` / `0.79` |
| `ALLOWED_ORIGINS` | `http://localhost:3000,http://127.0.0.1:3000,http://localhost:3001,http://127.0.0.1:3001` |
