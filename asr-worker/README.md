# asr-worker（リアルタイム文字起こしワーカー・試作）

ブラウザから WebSocket で受け取った音声を、Silero VAD で発話ごとに区切り、
mlx-whisper（large-v3-turbo）で文字起こしする。確定した発話は、議題に関係するかを
3段階（ルール → ruri-v3 の埋め込み類似度 → Qwen3-4B）で判定する（`relevance.py`。議題が入力されたときのみ）。
また、確定した発話が一定量たまるごとに、Qwen3-4B で「何について話しているか」（全体の話題・いまの話題・
要約・キーワード・話題の流れ）を更新する（`topic.py`）。Apple Silicon 専用。

文字は 2 段構えで返す。速報は 0.3 秒の無音で区切ってすぐ返し、清書は 1.2 秒の無音で文の終わりと判断してから
聞き直し、該当する速報を置き換える（`TWO_PASS=0` で速報だけになる）。
話者は、会議中は速報の区間ごとに CAM++ で声の特徴を取って付け（`speaker.py`）、停止後に会議全体の音声で
付け直す（区切りは pyannote segmentation 3.0、まとめ直しは CAM++。`eval/run_diar.py` の hybrid と同じ規則）。
付け直しのため、停止までの音声をメモリにだけ持ち（60 分で約 230MB、上限 90 分）、付け直したらすぐ捨てる。
計算は音声の約 0.06 倍（60 分で約 4 分）。画面で参加者数を入れると、その人数で分ける（空欄なら推定）。
比較モードでは、停止後にセッションの音声全体を文脈ありで文字起こしし直し、リアルタイムの結果と並べる（`compare.py`。検証用）。

画面では、マイクのほか、Chrome / Edge のタブ共有で YouTube などのタブの音声を取り込める
（共有時に「タブの音声も共有」をオン）。動画はダウンロードしない。

- 音声はメモリ上でのみ扱い、保存しない
- `127.0.0.1:8765` でのみ待ち受け、Origin を許可リスト（`ALLOWED_ORIGINS`）で検証する
- 既定で `HF_HUB_OFFLINE=1`。外部へ通信しない

## 起動

```sh
# 初回のみ：モデル（whisper / ruri / Qwen / CAM++ / pyannote segmentation）を取得（このときだけ Hugging Face に接続する）
HF_HUB_OFFLINE=0 uv run python server.py   # "model ready" が出たら Ctrl+C

# 通常の起動
uv run python server.py
```

続けてプロジェクトルートで `npm run dev` を実行し、http://localhost:3000 を開く。

## 動作確認（マイク不要）

```sh
uv run python tests/stream_test.py              # 議題あり（判定ラベルも表示）
uv run python tests/stream_test.py --no-agenda  # 議題なし（まとめの更新だけ）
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
| `TWO_PASS` | `1`（`0` で清書を止め、速報だけにする） |
| `FAST_MAX_SEGMENT_SEC` | 2段構えのとき `10`、1段のとき `20`（速報の区間の上限） |
| `FAST_CUT_FROM_SEC` | 上限の半分（上限に達したら、この秒数より後で最も話していない瞬間で切り、残りは次の区間に回す） |
| `FAST_MIN_SILENCE_MS` | `300`（速報を区切る無音の長さ） |
| `PARTIAL_EVERY_SEC` | `2.0`（話している途中の文字を更新する間隔） |
| `ASR_TRACE` | `0`（`1` で推論ごとの待ち時間と実行時間をログに出す。検証用） |
| `TOPIC` | `1`（`0` で「何について話しているか」の更新を無効化） |
| `SPEAKER` | `1`（`0` で話者の区別を無効化し、CAM++ を読み込まない） |
| `SPEAKER_THRESHOLD` | `0.6`（同じ話者とみなす声の特徴の類似度の下限。JVS の模擬会話の dev で選定） |
| `RELABEL` | `1`（`0` で会議後の話者の付け直しを無効化し、音声を保持しない） |
| `RELABEL_MAX_MIN` | `90`（付け直しのためにメモリに持つ音声の上限（分）。超えた分は会議中の話者のまま） |
| `ALLOWED_ORIGINS` | `http://localhost:3000,http://127.0.0.1:3000,http://localhost:3001,http://127.0.0.1:3001` |
