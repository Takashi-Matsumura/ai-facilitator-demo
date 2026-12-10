# asr-worker（リアルタイム文字起こしワーカー・試作）

ブラウザから WebSocket で受け取った音声を、Silero VAD で発話ごとに区切り、
mlx-whisper（large-v3-turbo）で文字起こしする。Apple Silicon 専用。

- 音声はメモリ上でのみ扱い、保存しない
- `127.0.0.1:8765` でのみ待ち受け、Origin を許可リスト（`ALLOWED_ORIGINS`）で検証する
- 既定で `HF_HUB_OFFLINE=1`。外部へ通信しない

## 起動

```sh
# 初回のみ：モデルを取得（このときだけ Hugging Face に接続する）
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

## 環境変数

| 変数 | 既定値 |
|---|---|
| `ASR_MODEL` | `mlx-community/whisper-large-v3-turbo` |
| `ASR_PORT` | `8765` |
| `ALLOWED_ORIGINS` | `http://localhost:3000,http://127.0.0.1:3000,http://localhost:3001,http://127.0.0.1:3001` |
