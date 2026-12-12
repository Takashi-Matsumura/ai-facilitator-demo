# ai-facilitator-demo

ローカル AI だけで動く、日本語のリアルタイム文字起こしの試作です。会議の発言をその場で文字にし、議事録づくりを助けることを目指しています。

会話には個人情報や機密情報が含まれることが多いため、音声をクラウドの AI に送らず、手元の Mac の中だけで処理します。

## 特長

- **ローカルで完結**：文字起こし（Whisper large-v3-turbo）も、話題の要約（Qwen3-4B）も手元の Mac で動きます。モデルを取得したあとは外部と通信しません（既定で `HF_HUB_OFFLINE=1`）。
- **音声を保存しない**：音声はメモリ上でだけ扱い、ファイルに書き出しません。
- **待ち受けは自分の Mac だけ**：文字起こしワーカーは `127.0.0.1` でだけ待ち受け、接続元（Origin）を許可リストで確かめます。
- **マイクとタブ音声**：マイクのほか、Chrome / Edge のタブ共有で、ブラウザのタブの音声も取り込めます。
- **話題の表示**：発言がたまるごとに、「何について話しているか」（全体の話題・いまの話題・要約）を更新します。

## 構成

```
ブラウザ（Next.js）──音声（WebSocket）──▶ asr-worker（Python）
  マイク / タブ音声                          Silero VAD で発話を区切る
  文字起こしの表示                           mlx-whisper で文字にする
                                            Qwen3-4B で話題を更新する
```

| ディレクトリ | 中身 |
|---|---|
| `app/` | 画面（Next.js） |
| `public/audio-capture-worklet.js` | ブラウザで音声を 16 kHz にして送る処理 |
| `asr-worker/` | 文字起こしワーカー（Python・FastAPI）。詳細は [asr-worker/README.md](asr-worker/README.md) |
| `asr-worker/eval/` | 精度と待ち時間を測る評価ツール。詳細は [asr-worker/eval/README.md](asr-worker/eval/README.md) |

## 動かすのに必要なもの

- Apple Silicon の Mac（mlx を使うため）
- Node.js と npm
- [uv](https://docs.astral.sh/uv/)（Python 3.13 を使います）
- メモリ 16 GB 以上を推奨（検証は 32 GB の Mac で行いました）

## 起動

```sh
npm install
cd asr-worker

# 初回だけ：モデルを取得する（このときだけ Hugging Face に接続します）
HF_HUB_OFFLINE=0 uv run python server.py   # "model ready" と出たら Ctrl+C

# 通常の起動
uv run python server.py
```

別のターミナルで、プロジェクトのルートから画面を起動します。

```sh
npm run dev
```

http://localhost:3000 を開き、「マイクで文字起こし」か「タブの音声を文字起こし」を押して始めます。タブ音声のときは、共有画面で「タブの音声も共有」をオンにしてください。

## 検証の結果

公開されている日本語の音声データで測った結果です。社内の会議音声は使っていません。

| 音声 | 改善前の文字誤り率 | 改善後の文字誤り率 |
|---|---|---|
| 会話（ReazonSpeech） | 31.0% | 15.9% |
| 原稿の読み上げ（FLEURS） | 6.6% | 6.2% |

改善後の数字は、「速報」と「清書」の 2 段構えにしたときのものです。話し終わってから約 1 秒で速報を出し、約 2 秒で清書に置き換えます。この数字は評価ツール（`asr-worker/eval/`）で再現したもので、2 段構えはまだアプリに組み込んでいません。

## データの扱い

- このリポジトリには、音声ファイルと社内のデータを入れていません。
- 評価用の音声（ReazonSpeech・FLEURS）は、各自が配布元から取得して `asr-worker/eval/data/` に置きます。このフォルダは Git の管理から外しています。
- 動作確認と評価で使う会議の台本（`asr-worker/eval/meetings.json`）は、すべて架空のものです。
- 音声ファイル（`*.wav` など）は `.gitignore` で除外しています。録音や文字起こしの結果をコミットしないでください。

## ライセンス

[MIT License](LICENSE)

評価に使う音声データとモデルには、それぞれの配布元のライセンスが適用されます。
