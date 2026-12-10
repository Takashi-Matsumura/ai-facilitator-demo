"""リアルタイム文字起こしワーカー（試作）。

ブラウザから WebSocket で 16kHz モノラル float32 PCM を受け取り、
Silero VAD で発話区間を切り出して mlx-whisper (large-v3-turbo) で文字起こしする。

- 音声はメモリ上にだけ保持し、発話が確定したら破棄する（ディスクに書かない）
- 127.0.0.1 でのみ待ち受け、Origin ヘッダを許可リストで検証する
- HF_HUB_OFFLINE=1 で動かし、外部へ通信しない（モデルは download_models.py で事前取得）

プロトコル:
  client -> server: 最初に JSON テキスト {"type":"config","agenda":"..."}、以降はバイナリ (float32 PCM)
  server -> client: JSON テキスト
    {"type":"ready"}
    {"type":"vad","speaking":true|false}
    {"type":"partial","id":n,"text":"..."}
    {"type":"final","id":n,"text":"...","audioSec":x,"latencySec":y}
    {"type":"label","id":n,"label":"topic|chat|progress|backchannel","kind":...,"agenda":i,
     "score":s,"stage":"A|B|C","latencyMs":z}   ※議題が入力されているときのみ
    {"type":"topic","title":"...","current":"...","summary":"...","keywords":[...],
     "history":[{"atSec":x,"current":"..."}],"atSec":x,"utterances":n,"latencyMs":z}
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

log = logging.getLogger("asr-worker")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

SR = 16000
VAD_CHUNK = 512  # Silero VAD が受け付ける 16kHz のチャンク長（32ms）
PREROLL_SEC = 0.3  # 発話開始の判定前の音声も含める
MIN_SILENCE_MS = 500  # この長さ無音が続いたら発話の終わりとみなす
MAX_SEGMENT_SEC = 20.0  # Whisper の 30 秒窓に収めるため、長い発話は強制的に区切る
MIN_SEGMENT_SEC = 0.4  # これより短い区間は文字起こししない（咳・物音対策）
PARTIAL_EVERY_SEC = 1.0
MAX_FRAME_BYTES = 64 * 1024
MAX_AGENDA_CHARS = 1000
MAX_AGENDA_ITEMS = 20

# 議題関連度の判定（eval/relevance_eval.py の結果から abc 方式・しきい値を選定）
RELEVANCE_ENABLED = os.environ.get("RELEVANCE", "1") != "0"
RELEVANCE_MODE = os.environ.get("RELEVANCE_MODE", "abc")
RELEVANCE_HI = float(os.environ.get("RELEVANCE_HI", "0.83"))
RELEVANCE_LO = float(os.environ.get("RELEVANCE_LO", "0.79"))
# 「何について話しているか」の更新
TOPIC_ENABLED = os.environ.get("TOPIC", "1") != "0"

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

# mlx の推論は 1 本のスレッドに直列化する（同時実行させない）
executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="asr")
vad_model = load_silero_vad()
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
    text = r["text"].strip()
    return "" if text in HALLUCINATIONS else text


llm_models: Models | None = None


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
    yield
    executor.shutdown(wait=False, cancel_futures=True)


app = FastAPI(lifespan=lifespan)


class Session:
    def __init__(self, ws: WebSocket, agenda: list[str]):
        self.ws = ws
        # 議題を文字起こしのヒント（initial_prompt）として渡す
        self.prompt = ("議題：" + "、".join(agenda) + "。") if agenda else None
        self.classifier = (
            RelevanceClassifier(llm_models, agenda, mode=RELEVANCE_MODE, hi=RELEVANCE_HI, lo=RELEVANCE_LO)
            if RELEVANCE_ENABLED and llm_models is not None and agenda else None
        )
        self.topic = TopicTracker(llm_models) if TOPIC_ENABLED and llm_models is not None else None
        self.topic_busy = False
        self.samples_fed = 0  # 受け取った音声の長さ（音声上の現在時刻の算出用）
        self.vad = VADIterator(vad_model, sampling_rate=SR, min_silence_duration_ms=MIN_SILENCE_MS)
        self.pending = np.zeros(0, dtype=np.float32)  # VAD チャンクに満たない端数
        self.preroll: list[np.ndarray] = []
        self.segment: list[np.ndarray] | None = None  # 発話中のみ list
        self.seg_samples = 0
        self.last_partial_at = 0
        self.next_id = 0
        self.partial_busy = False
        self.loop = asyncio.get_running_loop()
        self.tasks: set[asyncio.Task] = set()

    async def send(self, msg: dict):
        try:
            await self.ws.send_text(json.dumps(msg, ensure_ascii=False))
        except Exception:  # 切断後の送信は捨てる
            pass

    def spawn(self, coro):
        t = asyncio.create_task(coro)
        self.tasks.add(t)
        t.add_done_callback(self.tasks.discard)

    async def feed(self, samples: np.ndarray):
        self.samples_fed += len(samples)
        self.pending = np.concatenate([self.pending, samples])
        while len(self.pending) >= VAD_CHUNK:
            chunk, self.pending = self.pending[:VAD_CHUNK], self.pending[VAD_CHUNK:]
            await self.on_chunk(chunk)

    async def on_chunk(self, chunk: np.ndarray):
        ev = self.vad(torch.from_numpy(chunk))

        if self.segment is None:
            self.preroll.append(chunk)
            max_pre = int(PREROLL_SEC * SR / VAD_CHUNK)
            if len(self.preroll) > max_pre:
                self.preroll.pop(0)
            if ev and "start" in ev:
                self.segment = list(self.preroll)
                self.seg_samples = sum(len(c) for c in self.segment)
                self.preroll = []
                self.last_partial_at = 0
                await self.send({"type": "vad", "speaking": True})
            return

        self.segment.append(chunk)
        self.seg_samples += len(chunk)

        if ev and "end" in ev:
            self.finalize(speaking_after=False)
            await self.send({"type": "vad", "speaking": False})
        elif self.seg_samples >= MAX_SEGMENT_SEC * SR:
            self.finalize(speaking_after=True)
        elif self.seg_samples - self.last_partial_at >= PARTIAL_EVERY_SEC * SR:
            self.last_partial_at = self.seg_samples
            self.request_partial()

    def request_partial(self):
        # 文字起こし中なら途中結果は飛ばす（遅れを溜めない）
        if self.partial_busy or self.segment is None:
            return
        self.partial_busy = True
        seg_id = self.next_id
        audio = np.concatenate(self.segment)

        async def run():
            try:
                text = await self.loop.run_in_executor(executor, transcribe, audio, self.prompt)
                # 既に確定済みの区間の途中結果は送らない
                if text and seg_id == self.next_id:
                    await self.send({"type": "partial", "id": seg_id, "text": text})
            finally:
                self.partial_busy = False

        self.spawn(run())

    def finalize(self, speaking_after: bool):
        audio = np.concatenate(self.segment)
        at_sec = self.samples_fed / SR  # 発話の終わりの、音声上の時刻
        seg_id = self.next_id
        self.next_id += 1
        self.segment = [] if speaking_after else None
        self.seg_samples = 0
        self.last_partial_at = 0

        if len(audio) < MIN_SEGMENT_SEC * SR:
            self.spawn(self.send({"type": "final", "id": seg_id, "text": "", "audioSec": len(audio) / SR, "latencySec": 0}))
            return

        async def run():
            t0 = time.perf_counter()
            text = await self.loop.run_in_executor(executor, transcribe, audio, self.prompt)
            await self.send({
                "type": "final", "id": seg_id, "text": text,
                "audioSec": round(len(audio) / SR, 2),
                "latencySec": round(time.perf_counter() - t0, 3),
            })
            if text and self.classifier is not None:
                # 推論スレッドは FIFO なので、判定も発話順に実行される（文脈の順序が保たれる）
                j = await self.loop.run_in_executor(executor, self.classifier.classify, text)
                await self.send({"type": "label", "id": seg_id, "label": j.label, "kind": j.kind,
                                 "agenda": j.agenda, "score": None if j.score is None else round(j.score, 3),
                                 "stage": j.stage, "latencyMs": j.latency_ms})
            if text and self.topic is not None:
                self.topic.add(text, at_sec)
                self.maybe_update_topic()

        self.spawn(run())
        # audio はこのクロージャが終わると参照が切れ、破棄される

    def maybe_update_topic(self, force: bool = False):
        # 更新中なら次の機会に回す（更新要求を溜めない）
        if self.topic is None or self.topic_busy:
            return
        if not (self.topic.should_update() or (force and self.topic.pending)):
            return
        self.topic_busy = True
        batch = self.topic.take()

        async def run():
            try:
                res = await self.loop.run_in_executor(executor, self.topic.update, batch)
                if res:
                    await self.send({"type": "topic", **res})
            finally:
                self.topic_busy = False

        self.spawn(run())

    async def close(self):
        if self.segment:
            self.finalize(speaking_after=False)
        while self.tasks:
            await asyncio.gather(*list(self.tasks), return_exceptions=True)
        # 停止時に、まだ反映していない発話でまとめを最終更新する
        self.maybe_update_topic(force=True)
        while self.tasks:
            await asyncio.gather(*list(self.tasks), return_exceptions=True)
        self.vad.reset_states()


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
            session = Session(ws, agenda)
            await session.send({
                "type": "ready", "agenda": agenda, "relevance": session.classifier is not None,
                # 画面に表示する、このワーカーが使っているモデル（判定が無効なら null）
                "models": {
                    "asr": MODEL_REPO,
                    "embedding": EMBED_MODEL if RELEVANCE_ENABLED and llm_models is not None else None,
                    "llm": LLM_MODEL if llm_models is not None else None,
                },
            })
            log.info("session started (agenda: %d items)", len(agenda))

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
                session.segment = None  # 切断時は未確定の音声を捨てる
        except (ValueError, json.JSONDecodeError) as e:
            await ws.send_text(json.dumps({"type": "error", "message": str(e)}, ensure_ascii=False))
            await ws.close(code=1003)
        finally:
            log.info("session ended")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=int(os.environ.get("ASR_PORT", "8765")))
