# 文字起こし精度・遅れの評価

リアルタイム文字起こし（`server.py`）の精度と遅れを、再現できる条件で測るための道具。
ブラウザのタブ音声は毎回条件が変わるので、レポートの数字はここで出す。

## 準備

```sh
# 公開コーパスの取得（eval/data/ に置く。リポジトリには入れない）
#   ReazonSpeech テスト: https://huggingface.co/datasets/japanese-asr/ja_asr.reazonspeech_test
#   FLEURS ja_jp テスト: https://huggingface.co/datasets/google/fleurs （data/ja_jp/test.tsv, audio/test.tar.gz）
uv run python eval/build_sets.py          # 5 分ずつのストリームを作る
```

| セット | 元データ | 長さ | 用途 |
|---|---|---|---|
| reazon-dev | ReazonSpeech テスト（テレビ放送） | 約 20 分 | 設定の調整 |
| reazon-test | 同上（dev と重ならない発話） | 約 60 分 | レポートの数字 |
| fleurs-dev | FLEURS 日本語テスト（朗読） | 約 10 分 | 設定の調整 |
| fleurs-test | 同上 | 約 30 分 | レポートの数字 |

発話の間に 0.2〜1.0 秒の間（-60 dB の雑音）を乱数で入れてつなげる（seed 固定）。

## 実行

```sh
export HF_HUB_OFFLINE=1
uv run python eval/run_asr.py --set reazon-dev --pipeline realtime --tag rt-turbo-baseline
uv run python eval/run_asr.py --set reazon-dev --pipeline offline  --tag off-turbo
uv run python eval/run_asr.py --set reazon-dev --pipeline realtime --fallback true --tag rt-fallback
uv run python eval/summarize.py reazon-dev
```

設定項目は `pipelines.RealtimeConfig` の各フィールドがそのままオプションになる（`--min-silence-ms 300` など）。

いまのアプリ（`server.py`、2 段構え）と同じ動きにするには、次の設定にする。

```sh
uv run python eval/run_asr.py --set reazon-test --pipeline realtime --tag s5-app-sync \
  --min-silence-ms 300 --partial-every-sec 2.0 --loop-cut true --trim-hallu true \
  --clean-min-silence-ms 1200 --clean-schedule quiet --clean-cut-at-fast true --max-segment-sec 10 --fast-cut-from-sec 5
```

- `--clean-schedule quiet`：清書は、ワーカーが空いていて、速報側が発話中でないか話し始めて 1.5 秒以内（`--clean-onset-sec`）のときに回す。来なければ 6 秒で回す
- `--clean-cut-at-fast true`：清書が 25 秒の上限に達したら、最後に確定した速報の終わりで切る
- `--max-segment-sec 10`：2 段構えのときの速報の区間の上限
- `--fast-cut-from-sec 5`：速報が上限に達したら、5 秒より後で VAD の確率が最も低い瞬間で切り、残りは次の区間に回す
- 話題の要約（`topic.py`、LLM）は模擬しない。アプリではその分だけ速報が待たされることがある
- 話者の区別（`speaker.py`）は、別スレッドで動くので模擬しない。アプリの清書は話者の変わり目で分けない

### 清書を話者の変わり目で分ける案（`--speaker-split true`、採用しなかった）

速報の区間ごとに CAM++ で話者を付け、清書の区間を話者が変わる位置で分ける案を、上の設定に足して test で測った
（`s7-base` = 分けない、`s7-spk` = 分ける。2026-12-15）。

| セット | 条件 | 清書 CER | 清書の区間数 | 清書の遅れ p90 | 清書 10 秒以内 | 速報 1.5 秒以内 |
|---|---|---|---|---|---|---|
| reazon-test | 分けない | 15.8% | 358 | 2.7 秒 | 98.3% | 94.5% |
| reazon-test | 分ける | 22.1% | 760 | 17.0 秒 | 75.3% | 90.6% |
| fleurs-test | 分けない | 6.2% | 145 | 1.9 秒 | 100% | 93.4% |
| fleurs-test | 分ける | 6.4% | 152 | 2.1 秒 | 96.1% | 93.4% |

ReazonSpeech は話者の交代が多く、区間が 2 倍以上に増えて文脈が減り、推論の順番待ちもたまった。
そのためアプリでは分けず、清書の区間に入っている話者を全員、話した順に表示する。

## 測り方

- **リアルタイム**：`server.py` の区切り処理（Silero VAD、プリロール、最短・最長区間、1 秒ごとの途中結果）を
  音声上の時計で模擬する。推論は 1 本のワーカーで直列に実行し、各推論の所要時間は実測する。
  したがって遅れには、途中結果の推論で確定が待たされる分も含まれる。
- **清書（offline）**：比較モードと同じく、音声全体を文脈ありで一度に文字起こしする。
  リアルタイムで取り戻せる精度の目安（上限の近似）として使う。

## 指標

- **CER**：編集距離 ÷ 正解の文字数。置換・脱落・挿入に分けて数える。
  正規化はアプリ（`lib/cer.ts`）と同じ：NFKC、空白・句読点・記号を除く。表記ゆれ（漢字/かな、漢数字/算用数字）は吸収しない。
- **遅れ**：発話の終わり（VAD が判定した音声上の時刻）から確定文字が出るまでの秒数。
  合格基準は速報 1.5 秒以内、清書 10 秒以内。
- **RTF**：推論時間の合計 ÷ 音声の長さ（リアルタイムは途中結果の推論も含む）。

## 制約（レポートに書くこと）

- どちらのデータも別々の発話をつなげたもので、会議のような長い話の流れ（前後の文脈）の効果は評価できない。
- ReazonSpeech の正解はテレビ字幕由来で、言いよどみ（「あの」「えー」）が省かれていることが多い。
  言いよどみを書き起こすと「挿入」に数えられる。
- 発話間の間を人工的に入れているため、実際の会話より VAD が区切りやすい。
