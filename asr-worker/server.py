"""リアルタイム文字起こしワーカー（試作）。

ブラウザから WebSocket で 16kHz モノラル float32 PCM を受け取り、
Silero VAD で発話区間を切り出して mlx-whisper (large-v3-turbo) で文字起こしする。

- 音声はメモリ上にだけ保持し、発話が確定したら破棄する（ディスクに書かない）
- 127.0.0.1 でのみ待ち受け、Origin ヘッダを許可リストで検証する
- HF_HUB_OFFLINE=1 で動かし、外部へ通信しない（モデルは download_models.py で事前取得）

プロトコル:
  client -> server: 最初に JSON テキスト {"type":"config","agenda":"...","numSpeakers":n|null}、以降はバイナリ (float32 PCM)
    numSpeakers は参加者数（1〜8。null なら推定）。会議後の付け直しにだけ使う
  server -> client: JSON テキスト
    {"type":"ready","twoPass":bool,...}
    {"type":"vad","speaking":true|false}
    {"type":"partial","id":n,"text":"..."}
    {"type":"final","id":n,"text":"...","startSec":t,"audioSec":x,"latencySec":y}   ※速報
    {"type":"speaker","id":n,"speaker":k}   ※速報 n の話者（0 始まり。話者の区別が有効で、0.4 秒以上の区間のみ）
    {"type":"clean","id":m,"replaces":[n,...],"text":"...","startSec":t,"audioSec":x,"latencySec":y,
     "speaker":k|null,"speakers":[k,...]}
     ※清書（2 段構えが有効なとき）。replaces の速報を、この清書 1 件で置き換える。
       id は速報とは別の連番。latencySec は清書の区切りが決まってから結果が出るまでの秒数。
       話者の区別が有効なときは、置き換えた速報のうち最も長く話した人を speaker に、
       区間に入っている全員を話した順に speakers に入れる。
       清書の区間は話者の変わり目で分けない（分けると区間が増えて精度と遅れが悪化した。eval の s7-spk）
    {"type":"label","id":n,"label":"topic|chat|progress|backchannel","kind":...,"agenda":i,
     "score":s,"stage":"A|B|C","latencyMs":z}   ※議題が入力されているときのみ
    停止後、話者の付け直しが有効なとき（発話の id は速報なら "f<n>"、清書なら "c<m>"）:
    {"type":"relabel_start","audioSec":x,"truncated":bool}
    {"type":"relabel_progress","phase":"segment|embed","done":i,"total":n}
    {"type":"relabel","numSpeakers":k,"elapsedSec":x,"utterances":[{"id":"c3","speaker":k,"speakers":[k,...]},...]}
     ※重なる区間が見つからなかった発話は含めない（会議中の話者のまま）
    {"type":"relabel_error","message":"..."}
    {"type":"topic","title":"...","current":"...","summary":"...","keywords":[...],
     "history":[{"atSec":x,"current":"..."}],"atSec":x,"utterances":n,"latencyMs":z}
    比較モード（config.compare=true）のとき、停止後に:
    {"type":"compare_start","audioSec":x,"truncated":bool,"realtime":"...","configs":[{"key","name","model"}]}
    {"type":"compare_result","key":"...","name":"...","model":"...","text":"...","elapsedSec":x}
     （失敗時は "error":"..."）
    {"type":"compare_done"}
    {"type":"error","message":"..."}
"""

import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import asyncio  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
import logging  # noqa: E402
import time  # noqa: E402
from contextlib import asynccontextmanager  # noqa: E402
from concurrent.futures import ThreadPoolExecutor  # noqa: E402

import mlx_whisper  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from fastapi import FastAPI, WebSocket, WebSocketDisconnect  # noqa: E402
from silero_vad import VADIterator, load_silero_vad  # noqa: E402

from relevance import EMBED_MODEL, LLM_MODEL, Models, RelevanceClassifier  # noqa: E402
from topic import TopicTracker  # noqa: E402
import compare  # noqa: E402
import speaker as spk

log = logging.getLogger("asr-worker")
TRACE = os.environ.get("ASR_TRACE") == "1"  # 推論の待ち時間と実行時間をログに出す（検証用）
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

SR = 16000
VAD_CHUNK = 512  # Silero VAD が受け付ける 16kHz のチャンク長（32ms）
PREROLL_SEC = 0.3  # 発話開始の判定前の音声も含める
# 値は検証（eval/、docs/asr-eval-report.md）で選んだもの
MIN_SILENCE_MS = int(os.environ.get("FAST_MIN_SILENCE_MS", "300"))  # 速報：この長さ無音が続いたら区切る
MIN_SEGMENT_SEC = 0.4  # これより短い区間は文字起こししない（咳・物音対策）
PARTIAL_EVERY_SEC = float(os.environ.get("PARTIAL_EVERY_SEC", "2.0"))
# 2 段構えの清書：長めの無音で区切り直して起こし、速報を置き換える
TWO_PASS = os.environ.get("TWO_PASS", "1") != "0"
# 速報の区間の上限。長い区間は途中結果・速報の推論が重くなり、次の速報を待たせる。
# 2 段構えでは速報は清書に置き換わるので短めにする（1 段のときは Whisper の 30 秒窓に収まる 20 秒）
MAX_SEGMENT_SEC = float(os.environ.get("FAST_MAX_SEGMENT_SEC", "10.0" if TWO_PASS else "20.0"))
# 上限に達したら、区間の後ろ側（この秒数より後）で最も「話していない」瞬間で切り、残りは次の区間に回す。
# 上限ちょうどで切ると文の途中で切れ、速報の誤りが増える（eval で確認）
FAST_CUT_FROM_SEC = float(os.environ.get("FAST_CUT_FROM_SEC", str(MAX_SEGMENT_SEC / 2)))
CLEAN_MIN_SILENCE_MS = 1200
CLEAN_MAX_SEGMENT_SEC = 25.0
# 清書は推論が空いているとき（速報・途中結果の処理がないとき）に回す。ただし区切れてからこれだけ待ったら回す
CLEAN_MAX_WAIT_SEC = 6.0
# 清書（約 1 秒かかる）は、速報が区切れにくい瞬間（話していないか、話し始めてこの秒数以内）に始める
ONSET_WINDOW_SEC = 1.5
MAX_FRAME_BYTES = 64 * 1024
MAX_AGENDA_CHARS = 1000
MAX_AGENDA_ITEMS = 20

# 議題関連度の判定（eval/relevance_eval.py の結果から abc 方式・しきい値を選定）
RELEVANCE_ENABLED = os.environ.get("RELEVANCE", "1") != "0"
RELEVANCE_MODE = os.environ.get("RELEVANCE_MODE", "abc")
RELEVANCE_HI = float(os.environ.get("RELEVANCE_HI", "0.83"))
RELEVANCE_LO = float(os.environ.get("RELEVANCE_LO", "0.79"))
# 比較モードでメモリに保持する音声の上限（16kHz float32 で 20 分 ≒ 77MB）
MAX_COMPARE_SEC = 20 * 60
# 「何について話しているか」の更新
TOPIC_ENABLED = os.environ.get("TOPIC", "1") != "0"
# 会議中の話者の区別（段階 A）
SPEAKER_ENABLED = os.environ.get("SPEAKER", "1") != "0"
# 会議後の話者の付け直し（hybrid）。音声を停止までメモリにだけ持つ（float32。60 分 ≒ 230MB）。ディスクには書かない
RELABEL_ENABLED = os.environ.get("RELABEL", "1") != "0"
MAX_RELABEL_SEC = float(os.environ.get("RELABEL_MAX_MIN", "90")) * 60
RELABEL_PROGRESS_EVERY_SEC = 0.5

MODEL_REPO = os.environ.get("ASR_MODEL", "mlx-community/whisper-large-v3-turbo")
ALLOWED_ORIGINS = set(
    os.environ.get(
        "ALLOWED_ORIGINS",
        "http://localhost:3000,http://127.0.0.1:3000,http://localhost:3001,http://127.0.0.1:3001",
    ).split(",")
)

# Whisper が無音や雑音に対して出しがちな定型の幻覚
HALLUCINATIONS = {
    "ご視聴ありがとうございました",
    "ご視聴ありがとうございました。",
    "チャンネル登録よろしくお願いします",
    "おやすみなさい",
}

# 文中・文末に紛れた定型の幻覚も取り除く
HALLU_PATTERN = re.compile(r"(ご視聴ありがとうございました|チャンネル登録(を)?よろしくお願いします)[。！!]*")
# 同じ語句が 3 回以上・計 10 文字以上続いたら 1 回に縮める。「ははは」のような短い繰り返しは残す
LOOP_PATTERN = re.compile(r"(.{1,30}?)\1{2,}", re.DOTALL)
LOOP_MIN_CHARS = 10

class ProbTap:
    """Silero VAD のモデルを包み、直近のチャンクの「音声らしさ」の確率を残す（VADIterator の判定は変えない）。"""

    def __init__(self, model):
        self.model = model
        self.last = 0.0

    def __call__(self, x, sr):
        p = self.model(x, sr)
        self.last = float(p.item())
        return p

    def reset_states(self):
        self.model.reset_states()


def quietest_chunk(probs: list[float], lo: int) -> int | None:
    """probs[lo:] のうち、前後 1 チャンクを含めた平均の確率が最も低いチャンクの番号（その後ろで切る）。"""
    best, at = None, None
    for i in range(max(lo, 1), len(probs) - 1):
        v = probs[i - 1] + probs[i] + probs[i + 1]
        if best is None or v < best:
            best, at = v, i
    return at


# mlx の推論は 1 本のスレッドに直列化する（同時実行させない）
executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="asr")
# 声の特徴（CPU）は別のスレッドで計算し、文字起こしの順番待ちに入れない
speaker_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="speaker")
vad_model = load_silero_vad()
# Silero VAD は内部状態を持つので、清書の区切りには別のインスタンスを使う
clean_vad_model = load_silero_vad() if TWO_PASS else None


def cleanup(text: str) -> str:
    text = LOOP_PATTERN.sub(lambda m: m.group(1) if len(m.group(0)) >= LOOP_MIN_CHARS else m.group(0), text)
    text = HALLU_PATTERN.sub("", text).strip()
    return "" if text in HALLUCINATIONS else text
session_lock = asyncio.Lock()


def transcribe(audio: np.ndarray, prompt: str | None) -> str:
    r = mlx_whisper.transcribe(
        audio,
        path_or_hf_repo=MODEL_REPO,
        language="ja",
        temperature=0.0,
        condition_on_previous_text=False,
        initial_prompt=prompt,
        verbose=None,
    )
    return cleanup(r["text"].strip())


llm_models: Models | None = None
embedder: spk.Embedder | None = None
relabeler: spk.Relabeler | None = None


def _load_relevance() -> Models:
    models = Models()
    # 初回呼び出しのコンパイルを済ませておく
    RelevanceClassifier(models, ["ウォームアップ"], mode="ac").classify("ウォームアップです")
    return models


def parse_agenda(text: str) -> list[str]:
    """1行1議題。先頭の番号・記号（「1.」「・」「-」など）は取り除く。"""
    items = []
    for line in text.splitlines():
        line = re.sub(r"^\s*(?:[0-9０-９]+[.)．、）]|[・\-*●○■□]|議題[:：])\s*", "", line).strip()
        if line:
            items.append(line)
    return items[:MAX_AGENDA_ITEMS]


@asynccontextmanager
async def lifespan(_app: FastAPI):
    # モデル読み込みと初回コンパイルを先に済ませ、最初の発話の遅延を抑える
    t0 = time.perf_counter()
    await asyncio.get_running_loop().run_in_executor(
        executor, transcribe, np.zeros(SR, dtype=np.float32), None
    )
    log.info("model ready: %s (%.1fs)", MODEL_REPO, time.perf_counter() - t0)
    if RELEVANCE_ENABLED or TOPIC_ENABLED:
        global llm_models
        t0 = time.perf_counter()
        llm_models = await asyncio.get_running_loop().run_in_executor(executor, _load_relevance)
        log.info("llm ready: relevance=%s (mode=%s hi=%s lo=%s) topic=%s (%.1fs)", RELEVANCE_ENABLED,
                 RELEVANCE_MODE, RELEVANCE_HI, RELEVANCE_LO, TOPIC_ENABLED, time.perf_counter() - t0)
    if SPEAKER_ENABLED:
        global embedder
        t0 = time.perf_counter()
        try:
            embedder = await asyncio.get_running_loop().run_in_executor(speaker_executor, spk.load_embedder)
            log.info("speaker ready: %s threshold=%s (%.1fs)", spk.MODEL_FILE, spk.THRESHOLD, time.perf_counter() - t0)
        except Exception:  # 未取得（HF_HUB_OFFLINE=1）など。話者の区別なしで動かす
            log.exception("speaker model unavailable; speaker labels disabled")
        if embedder is not None and RELABEL_ENABLED:
            global relabeler
            try:
                relabeler = await asyncio.get_running_loop().run_in_executor(
                    speaker_executor, spk.load_relabeler, embedder)
                log.info("relabel ready: %s (max %.0f min)", spk.SEG_REPO, MAX_RELABEL_SEC / 60)
            except Exception:
                log.exception("segmentation model unavailable; relabel disabled")
    yield
    executor.shutdown(wait=False, cancel_futures=True)
    speaker_executor.shutdown(wait=False, cancel_futures=True)


app = FastAPI(lifespan=lifespan)


class Session:
    def __init__(self, ws: WebSocket, agenda: list[str], compare_mode: bool = False,
                 num_speakers: int | None = None):
        self.ws = ws
        self.gone = False  # 接続が切れた（送れなかった）
        # 会議後の話者の付け直し用に、停止までの音声をメモリにだけ持つ。付け直したらすぐ捨てる
        self.relabel_buf: list[np.ndarray] | None = [] if relabeler is not None else None
        self.relabel_samples = 0
        self.relabel_truncated = False
        self.num_speakers = num_speakers
        # 画面に出した発話：(画面上の id, 開始サンプル, 終わりサンプル, 会議中の話者)。付け直しに使う
        self.utts: list[tuple[str, int, int, int | None]] = []
        # 比較モード（検証用）：セッションの間だけ音声全体をメモリに保持する。ディスクには書かない
        self.compare_buf: list[np.ndarray] | None = [] if compare_mode else None
        self.compare_samples = 0
        self.compare_truncated = False
        # 画面に残る確定文（2 段構えなら清書、そうでなければ速報）。(id, 音声上の時刻, テキスト)
        self.finals: list[tuple[int, float, str]] = []
        # 議題を文字起こしのヒント（initial_prompt）として渡す
        self.prompt = ("議題：" + "、".join(agenda) + "。") if agenda else None
        self.classifier = (
            RelevanceClassifier(llm_models, agenda, mode=RELEVANCE_MODE, hi=RELEVANCE_HI, lo=RELEVANCE_LO)
            if RELEVANCE_ENABLED and llm_models is not None and agenda else None
        )
        self.topic = TopicTracker(llm_models) if TOPIC_ENABLED and llm_models is not None else None
        self.topic_busy = False
        # 話者の区別（段階 A）。声の特徴はセッションの間だけ持ち、保存しない
        self.speakers = spk.SpeakerTracker() if embedder is not None else None
        self.fast_speaker: dict[int, int] = {}  # 速報の id → 話者（清書の話者の決定に使う）
        self.samples_fed = 0  # 受け取った音声の長さ（音声上の現在時刻の算出用）
        self.vad_pos = 0  # VAD に通し終えた音声の長さ（サンプル数）
        self.vad_tap = ProbTap(vad_model)
        self.vad = VADIterator(self.vad_tap, sampling_rate=SR, min_silence_duration_ms=MIN_SILENCE_MS)
        self.seg_probs: list[float] = []  # 速報の区間の各チャンクの確率（preroll ぶんは 1 とみなす）
        self.pending = np.zeros(0, dtype=np.float32)  # VAD チャンクに満たない端数
        self.preroll: list[np.ndarray] = []
        self.segment: list[np.ndarray] | None = None  # 発話中のみ list
        self.seg_samples = 0
        self.seg_start = 0  # 速報の区間の開始（サンプル）
        self.seg_opened = 0  # 区間の開始（preroll 込み）、または上限で切った位置（quiet() 用。回した残りは数えない）
        self.last_partial_at = 0
        self.next_id = 0
        self.partial_busy = False
        self.loop = asyncio.get_running_loop()
        self.tasks: set[asyncio.Task] = set()
        self.inflight = 0  # 推論スレッドに投入済みで、まだ終わっていない処理の数

        # 2 段構えの清書。速報とは別の VAD で、長めの無音で区切る
        self.cvad = (VADIterator(clean_vad_model, sampling_rate=SR, min_silence_duration_ms=CLEAN_MIN_SILENCE_MS)
                     if TWO_PASS else None)
        self.cpreroll: list[np.ndarray] = []
        self.cseg: list[np.ndarray] | None = None
        self.cseg_samples = 0
        self.cseg_start = 0
        # 区切れたが、まだ推論に回していない清書の区間：(区切れた時刻, 開始, 終わり, 音声)
        self.clean_queue: list[tuple[float, int, int, np.ndarray]] = []
        self.next_clean_id = 0
        # まだ清書に置き換えられていない速報の区間：(id, 開始, 終わり)
        self.fast_segs: list[tuple[int, int, int]] = []
        self.speaker_pending: set[int] = set()  # 声の特徴を計算中の速報の id

    async def send(self, msg: dict):
        try:
            await self.ws.send_text(json.dumps(msg, ensure_ascii=False))
        except Exception:  # 切断後の送信は捨てる
            self.gone = True

    def spawn(self, coro):
        t = asyncio.create_task(coro)
        self.tasks.add(t)
        t.add_done_callback(self.tasks.discard)

    def infer(self, fn, *args, kind: str = "") -> asyncio.Future:
        """推論スレッドに今すぐ投入する（投入順に実行される）。終わったら清書を回せるか確かめる。"""
        self.inflight += 1
        if TRACE:
            queued = time.monotonic()
            inner = fn

            def fn(*a):  # 待ち時間と実行時間を記録する（検証用。ASR_TRACE=1 のとき）
                t = time.monotonic()
                try:
                    return inner(*a)
                finally:
                    log.info("trace kind=%s wait=%.3f run=%.3f", kind, t - queued, time.monotonic() - t)
        fut = self.loop.run_in_executor(executor, fn, *args)
        fut.add_done_callback(self._infer_done)
        return fut

    def _infer_done(self, _fut):
        self.inflight -= 1
        self.pump_clean()

    def quiet(self) -> bool:
        """長い処理を始めてよい瞬間か。推論が空いていて、話していないか話し始めた直後なら、
        しばらく速報は区切れない（速報の区切りには発話と 0.3 秒の無音が要る）。"""
        return self.inflight == 0 and (self.segment is None or self.vad_pos - self.seg_opened <= ONSET_WINDOW_SEC * SR)

    async def feed(self, samples: np.ndarray):
        self.samples_fed += len(samples)
        if self.compare_buf is not None:
            room = int(MAX_COMPARE_SEC * SR) - self.compare_samples
            if room > 0:
                kept = samples[:room]
                self.compare_buf.append(kept)
                self.compare_samples += len(kept)
            if len(samples) > max(room, 0):
                self.compare_truncated = True
        if self.relabel_buf is not None:
            room = int(MAX_RELABEL_SEC * SR) - self.relabel_samples
            if room > 0:
                kept = samples[:room]
                self.relabel_buf.append(kept)
                self.relabel_samples += len(kept)
            if len(samples) > max(room, 0):
                self.relabel_truncated = True
        self.pending = np.concatenate([self.pending, samples])
        while len(self.pending) >= VAD_CHUNK:
            chunk, self.pending = self.pending[:VAD_CHUNK], self.pending[VAD_CHUNK:]
            self.vad_pos += len(chunk)
            await self.on_chunk(chunk)
            if self.cvad is not None:
                self.on_clean_chunk(chunk)
                self.pump_clean()

    async def on_chunk(self, chunk: np.ndarray):
        ev = self.vad(torch.from_numpy(chunk))

        if self.segment is None:
            self.preroll.append(chunk)
            max_pre = int(PREROLL_SEC * SR / VAD_CHUNK)
            if len(self.preroll) > max_pre:
                self.preroll.pop(0)
            if ev and "start" in ev:
                self.segment = list(self.preroll)
                self.seg_probs = [1.0] * (len(self.segment) - 1) + [self.vad_tap.last]
                self.seg_samples = sum(len(c) for c in self.segment)
                self.seg_start = self.vad_pos - self.seg_samples
                self.seg_opened = self.seg_start
                self.preroll = []
                self.last_partial_at = 0
                await self.send({"type": "vad", "speaking": True})
            return

        self.segment.append(chunk)
        self.seg_probs.append(self.vad_tap.last)
        self.seg_samples += len(chunk)

        if ev and "end" in ev:
            self.finalize(speaking_after=False)
            await self.send({"type": "vad", "speaking": False})
        elif self.seg_samples >= MAX_SEGMENT_SEC * SR:
            i = quietest_chunk(self.seg_probs, int(FAST_CUT_FROM_SEC * SR / VAD_CHUNK))
            self.finalize(speaking_after=True, cut_chunks=None if i is None else i + 1)
        elif self.seg_samples - self.last_partial_at >= PARTIAL_EVERY_SEC * SR:
            self.last_partial_at = self.seg_samples
            self.request_partial()

    def request_partial(self):
        # 文字起こし中なら途中結果は飛ばす（遅れを溜めない）
        if self.partial_busy or self.segment is None:
            return
        self.partial_busy = True
        seg_id = self.next_id
        fut = self.infer(transcribe, np.concatenate(self.segment), self.prompt, kind="partial")

        async def run():
            try:
                text = await fut
                # 既に確定済みの区間の途中結果は送らない
                if text and seg_id == self.next_id:
                    await self.send({"type": "partial", "id": seg_id, "text": text})
            finally:
                self.partial_busy = False

        self.spawn(run())

    def finalize(self, speaking_after: bool, cut_chunks: int | None = None):
        """速報の区間を確定する。cut_chunks を指定すると先頭のそのチャンク数だけを確定し、残りは次の区間に回す。"""
        head = self.segment if cut_chunks is None else self.segment[:cut_chunks]
        rest = [] if cut_chunks is None else self.segment[cut_chunks:]
        audio = np.concatenate(head)
        end = self.seg_start + len(audio)
        at_sec = (self.samples_fed if cut_chunks is None else end) / SR  # 発話の終わりの、音声上の時刻
        seg_id = self.next_id
        start_sec = round(self.seg_start / SR, 2)
        seg_range = (self.seg_start, self.vad_pos if cut_chunks is None else end)
        self.fast_segs.append((seg_id, *seg_range))
        self.next_id += 1
        self.segment = rest if speaking_after else None
        self.seg_probs = self.seg_probs[len(head):] if speaking_after else []
        self.seg_samples = sum(len(c) for c in rest) if speaking_after else 0
        self.seg_start = self.vad_pos if cut_chunks is None else end
        self.seg_opened = self.vad_pos
        self.last_partial_at = 0

        if len(audio) < MIN_SEGMENT_SEC * SR:
            self.spawn(self.send({"type": "final", "id": seg_id, "text": "", "startSec": start_sec,
                                  "audioSec": len(audio) / SR, "latencySec": 0}))
            return

        if self.speakers is not None:
            self.label_speaker(seg_id, audio)
        t0 = time.perf_counter()
        fut = self.infer(transcribe, audio, self.prompt, kind="fast")

        async def run():
            text = await fut
            await self.send({
                "type": "final", "id": seg_id, "text": text, "startSec": start_sec,
                "audioSec": round(len(audio) / SR, 2),
                "latencySec": round(time.perf_counter() - t0, 3),
            })
            if text and self.classifier is not None:
                # 推論スレッドは FIFO なので、判定も発話順に実行される（文脈の順序が保たれる）
                j = await self.infer(self.classifier.classify, text, kind="relevance")
                await self.send({"type": "label", "id": seg_id, "label": j.label, "kind": j.kind,
                                 "agenda": j.agenda, "score": None if j.score is None else round(j.score, 3),
                                 "stage": j.stage, "latencyMs": j.latency_ms})
            if text and self.cvad is None:
                self.utts.append((f"f{seg_id}", seg_range[0], seg_range[1], None))
                self.on_final_text(seg_id, at_sec, text)

        self.spawn(run())
        # audio はこのクロージャが終わると参照が切れ、破棄される

    def label_speaker(self, seg_id: int, audio: np.ndarray):
        """速報の区間の声の特徴を別スレッドで取り、話者を付けて送る。付け方はセッションの順に 1 本ずつ行う。"""
        self.speaker_pending.add(seg_id)
        fut = self.loop.run_in_executor(speaker_executor, embedder, audio)
        seconds = len(audio) / SR

        async def run():
            try:
                e = await fut
                k = self.speakers.assign(e, seconds)
                self.fast_speaker[seg_id] = k
                await self.send({"type": "speaker", "id": seg_id, "speaker": k})
            except Exception:
                log.exception("speaker embedding failed")
            finally:
                self.speaker_pending.discard(seg_id)
                self.pump_clean()

        self.spawn(run())

    def on_final_text(self, key: int, at_sec: float, text: str):
        """画面に残る確定文を、比較モードとまとめの更新に渡す。"""
        self.finals.append((key, at_sec, text))
        if self.topic is not None:
            self.topic.add(text, at_sec)
            self.maybe_update_topic()

    def on_clean_chunk(self, chunk: np.ndarray):
        ev = self.cvad(torch.from_numpy(chunk))
        if self.cseg is None:
            self.cpreroll.append(chunk)
            if len(self.cpreroll) > int(PREROLL_SEC * SR / VAD_CHUNK):
                self.cpreroll.pop(0)
            if ev and "start" in ev:
                self.cseg = list(self.cpreroll)
                self.cseg_samples = sum(len(c) for c in self.cseg)
                self.cseg_start = self.vad_pos - self.cseg_samples
                self.cpreroll = []
            return
        self.cseg.append(chunk)
        self.cseg_samples += len(chunk)
        if ev and "end" in ev:
            self.cut_clean(speaking_after=False)
        elif self.cseg_samples >= CLEAN_MAX_SEGMENT_SEC * SR:
            # 話が途切れず上限に達したら、最後に確定した速報の終わりで切る。
            # 速報が清書の切れ目をまたぐと、その速報が次の清書の分として置き換えられてしまうため
            lo = self.cseg_start + int(MIN_SEGMENT_SEC * SR)
            at = max((e for _, _, e in self.fast_segs if lo < e < self.vad_pos), default=None)
            self.cut_clean(speaking_after=True, at=at)

    def cut_clean(self, speaking_after: bool, at: int | None = None):
        """清書の区間を切って待ち行列に入れる。at を指定すると、その位置で切り、残りは次の区間に回す。"""
        audio = np.concatenate(self.cseg)
        end = self.vad_pos if at is None else at
        k = end - self.cseg_start
        self.clean_queue.append((time.monotonic(), self.cseg_start, end, audio[:k]))
        rest = audio[k:]
        if speaking_after:
            self.cseg = [rest] if len(rest) else []
            self.cseg_samples = len(rest)
        else:
            self.cseg = None
            self.cseg_samples = 0
        self.cseg_start = end

    def pump_clean(self, force: bool = False):
        """清書は、速報が区切れにくい瞬間（quiet）に回す。清書は約 1 秒かかり、その間に区切れた速報を待たせるため。
        区切れてから CLEAN_MAX_WAIT_SEC 待ってもその瞬間が来なければ、そのまま回す。"""
        while self.clean_queue:
            detected, start, end, audio = self.clean_queue[0]
            idle = self.quiet()
            if not (force or idle or time.monotonic() - detected >= CLEAN_MAX_WAIT_SEC):
                return
            if self.speakers is not None and not force and any(
                    i in self.speaker_pending for i, s, e in self.fast_segs if (s + e) / 2 < end):
                return  # 話者がまだ決まっていない速報がある（数十 ms で決まり、そのとき呼び直される）
            self.clean_queue.pop(0)
            clean_id = self.next_clean_id
            self.next_clean_id += 1
            fut = self.infer(transcribe, audio, None, kind="clean") if len(audio) >= MIN_SEGMENT_SEC * SR else None
            self.spawn(self.run_clean(clean_id, fut, detected, start, end, len(audio)))

    async def run_clean(self, clean_id: int, fut, detected: float, start: int, end: int, n_samples: int):
        text = await fut if fut is not None else ""
        # この清書の区間に中心がある速報を置き換える。速報は清書より先に推論に投入済みなので確定している
        replaces = [i for i, s, e in self.fast_segs if (s + e) / 2 < end]
        # 置き換える速報の話者のうち、話した時間が最も長い人
        dur: dict[int, int] = {}
        for i, s, e in self.fast_segs:
            if i in replaces and i in self.fast_speaker:
                k = self.fast_speaker[i]
                dur[k] = dur.get(k, 0) + e - s
        speaker = max(dur, key=dur.get) if dur else None
        order: list[int] = []  # 区間に入っている話者を、話した順に
        for i, _, _ in sorted((x for x in self.fast_segs if x[0] in replaces), key=lambda x: x[1]):
            k = self.fast_speaker.get(i)
            if k is not None and k not in order:
                order.append(k)
        self.fast_segs = [x for x in self.fast_segs if x[0] not in replaces]
        for i in replaces:
            self.fast_speaker.pop(i, None)
        msg = {
            "type": "clean", "id": clean_id, "replaces": replaces, "text": text,
            "startSec": round(start / SR, 2), "audioSec": round(n_samples / SR, 2),
            "latencySec": round(time.monotonic() - detected, 3),
        }
        if self.speakers is not None:
            msg["speaker"] = speaker
            msg["speakers"] = order
        await self.send(msg)
        if text:
            self.utts.append((f"c{clean_id}", start, end, speaker))
            self.on_final_text(clean_id, end / SR, text)

    def maybe_update_topic(self, force: bool = False):
        # 更新中なら次の機会に回す（更新要求を溜めない）
        if self.topic is None or self.topic_busy:
            return
        if not (self.topic.should_update() or (force and self.topic.pending)):
            return
        self.topic_busy = True
        fut = self.infer(self.topic.update, self.topic.take(), kind="topic")

        async def run():
            try:
                res = await fut
                if res:
                    await self.send({"type": "topic", **res})
            finally:
                self.topic_busy = False

        self.spawn(run())

    async def close(self):
        if self.segment:
            self.finalize(speaking_after=False)
        if self.cseg:
            self.cut_clean(speaking_after=False)
        while self.speaker_pending:  # 最後の速報の話者が決まってから、清書の話者を決める
            await asyncio.sleep(0.02)
        self.pump_clean(force=True)
        while self.tasks:
            await asyncio.gather(*list(self.tasks), return_exceptions=True)
        # 停止時に、まだ反映していない発話でまとめを最終更新する
        self.maybe_update_topic(force=True)
        while self.tasks:
            await asyncio.gather(*list(self.tasks), return_exceptions=True)
        self.vad.reset_states()
        if self.cvad is not None:
            self.cvad.reset_states()
        if self.speakers is not None:
            self.speakers.clear()  # 声の特徴はセッションが終わったら捨てる
        if self.relabel_buf is not None:
            await self.run_relabel()
        if self.compare_buf is not None:
            await self.run_compare()

    def discard_audio(self):
        """切断時：未確定の音声と、清書待ち・比較モードで保持していた音声を捨てる。"""
        self.segment = None
        self.cseg = None
        self.clean_queue.clear()
        self.compare_buf = None
        self.relabel_buf = None
        self.gone = True  # 付け直しの途中なら止める
        if self.speakers is not None:
            self.speakers.clear()

    async def run_relabel(self):
        """停止後、保持した音声全体で話者を付け直し、画面の発話の話者を送り直す。終わったら音声を捨てる。"""
        audio = np.concatenate(self.relabel_buf) if self.relabel_buf else np.zeros(0, dtype=np.float32)
        self.relabel_buf = None  # 以降は保持しない
        truncated = self.relabel_truncated
        # 付け直した番号を会議中の番号に合わせるため、会議中の話者を添える（1 段のときは速報の話者）
        utts = [(k, a, b, old if old is not None or not k.startswith("f") else self.fast_speaker.get(int(k[1:])))
                for k, a, b, old in self.utts]
        if self.gone or not utts or len(audio) < MIN_SEGMENT_SEC * SR:
            return
        await self.send({"type": "relabel_start", "audioSec": round(len(audio) / SR, 1), "truncated": truncated})
        latest: list = [None]
        sent: list = [None]

        def progress(phase, done, total):
            latest[0] = (phase, done, total)

        t0 = time.perf_counter()
        fut = self.loop.run_in_executor(speaker_executor, relabeler, audio, self.num_speakers, progress,
                                        lambda: self.gone)
        try:
            while not fut.done():
                await asyncio.wait({fut}, timeout=RELABEL_PROGRESS_EVERY_SEC)
                if latest[0] is not None and latest[0] != sent[0]:
                    sent[0] = latest[0]
                    phase, done, total = latest[0]
                    await self.send({"type": "relabel_progress", "phase": phase, "done": done, "total": total})
            spans = fut.result()
            res = spk.assign_utterances(utts, spans)
            await self.send({
                "type": "relabel", "numSpeakers": len({c for _, _, c in spans}),
                "elapsedSec": round(time.perf_counter() - t0, 1),
                "utterances": [{"id": k, "speaker": v[0], "speakers": v[1]} for k, v in res.items() if v is not None],
            })
            log.info("relabel done: %d spans, %.1fs audio, %.1fs", len(spans), len(audio) / SR,
                     time.perf_counter() - t0)
        except spk.Cancelled:
            log.info("relabel cancelled")
        except Exception as e:
            log.exception("relabel failed")
            await self.send({"type": "relabel_error", "message": f"{type(e).__name__}: {e}"})
        finally:
            del audio  # 付け直しが終わったら音声を破棄する

    async def run_compare(self):
        """保持した音声を時間をかけた設定で文字起こしし直し、リアルタイムの結果と並べて送る。"""
        audio = np.concatenate(self.compare_buf) if self.compare_buf else np.zeros(0, dtype=np.float32)
        self.compare_buf = None  # 以降は保持しない
        audio_sec = len(audio) / SR
        # 保持した範囲（上限で打ち切った場合はその時刻まで）に終わった発話だけを比べる
        realtime = "\n".join(t for _, at, t in sorted(self.finals) if at <= audio_sec + 0.5)
        await self.send({
            "type": "compare_start", "audioSec": round(audio_sec, 1), "truncated": self.compare_truncated,
            "realtime": realtime,
            "configs": [{k: c[k] for k in ("key", "name", "model")} for c in compare.CONFIGS],
        })
        try:
            if len(audio) >= MIN_SEGMENT_SEC * SR:
                for c in compare.CONFIGS:
                    msg = {"type": "compare_result", "key": c["key"], "name": c["name"], "model": c["model"]}
                    try:
                        r = await self.loop.run_in_executor(executor, compare.offline_transcribe, audio, c["model"])
                        msg.update(r)
                    except Exception as e:  # モデル未取得など。他の設定は続ける
                        log.exception("compare failed: %s", c["model"])
                        msg["error"] = f"{type(e).__name__}: {e}"
                    await self.send(msg)
        finally:
            del audio  # 比較が終わったら音声を破棄する
            # 清書で別モデルを読み込んだ場合に備え、リアルタイム用モデルを読み込み直しておく
            await self.loop.run_in_executor(executor, transcribe, np.zeros(SR, dtype=np.float32), None)
            await self.send({"type": "compare_done"})


@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket):
    origin = ws.headers.get("origin")
    if origin not in ALLOWED_ORIGINS:
        log.warning("rejected origin: %s", origin)
        await ws.close(code=1008)
        return
    if session_lock.locked():
        await ws.accept()
        await ws.send_text(json.dumps({"type": "error", "message": "別のセッションが実行中です"}, ensure_ascii=False))
        await ws.close(code=1013)
        return

    async with session_lock:
        await ws.accept()
        session: Session | None = None
        try:
            first = await ws.receive_text()
            cfg = json.loads(first)
            if cfg.get("type") != "config":
                raise ValueError("最初のメッセージは config である必要があります")
            agenda = parse_agenda(str(cfg.get("agenda") or "")[:MAX_AGENDA_CHARS])
            n = cfg.get("numSpeakers")
            num_speakers = n if isinstance(n, int) and not isinstance(n, bool) and 1 <= n <= spk.MAX_SPEAKERS else None
            session = Session(ws, agenda, compare_mode=cfg.get("compare") is True, num_speakers=num_speakers)
            await session.send({
                "type": "ready", "agenda": agenda, "relevance": session.classifier is not None,
                "twoPass": TWO_PASS,
                "speakers": session.speakers is not None,
                "relabel": session.relabel_buf is not None,
                # 画面に表示する、このワーカーが使っているモデル（判定が無効なら null）
                "models": {
                    "asr": MODEL_REPO,
                    "embedding": EMBED_MODEL if RELEVANCE_ENABLED and llm_models is not None else None,
                    "llm": LLM_MODEL if llm_models is not None else None,
                    "speaker": spk.MODEL_NAME if embedder is not None else None,
                },
            })
            log.info("session started (agenda: %d items, compare: %s, two-pass: %s, relabel: %s, speakers: %s)",
                     len(agenda), session.compare_buf is not None, TWO_PASS, session.relabel_buf is not None,
                     num_speakers or "auto")

            while True:
                msg = await ws.receive()
                if msg["type"] == "websocket.disconnect":
                    break
                data = msg.get("bytes")
                if data is None:
                    if msg.get("text") and json.loads(msg["text"]).get("type") == "stop":
                        break
                    continue
                if len(data) > MAX_FRAME_BYTES or len(data) % 4:
                    raise ValueError("不正な音声フレームです")
                await session.feed(np.frombuffer(data, dtype=np.float32).copy())

            await session.close()
            await ws.close()
        except WebSocketDisconnect:
            if session:
                session.discard_audio()
        except (ValueError, json.JSONDecodeError) as e:
            await ws.send_text(json.dumps({"type": "error", "message": str(e)}, ensure_ascii=False))
            await ws.close(code=1003)
        finally:
            log.info("session ended")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=int(os.environ.get("ASR_PORT", "8765")))
