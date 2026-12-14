"""検証用の文字起こしパイプライン。

RealtimeVad は server.py の Session（VAD で区切って区間ごとに Whisper）を、時計を模擬して再現する。
- 音声は実時間で流れてくるものとして扱い、「音声上の時刻」を時計にする
- 推論は 1 本のワーカーで直列（server.py の ThreadPoolExecutor(max_workers=1) と同じ）。
  各推論の所要時間は実測し、ワーカーが空く時刻 = max(依頼時刻, 前の推論の終了) + 所要時間 で進める
- 途中結果（partial）は、前の途中結果が終わっていなければ飛ばす（server.py と同じ）
こうすると、音声を実時間で流さずに「話し終わりから確定文字が出るまで」の遅れを求められる。

Offline は比較モード（compare.py）の「清書」：音声全体を文脈ありで一度に文字起こしする。
"""

from __future__ import annotations

import itertools
import re
import time
from dataclasses import asdict, dataclass, field

import mlx_whisper
import numpy as np
import torch
from silero_vad import VADIterator, load_silero_vad

SR = 16000
VAD_CHUNK = 512

# server.py の HALLUCINATIONS と同じ
HALLUCINATIONS = {
    "ご視聴ありがとうございました",
    "ご視聴ありがとうございました。",
    "チャンネル登録よろしくお願いします",
    "おやすみなさい",
}

TURBO = "mlx-community/whisper-large-v3-turbo"


@dataclass
class RealtimeConfig:
    model: str = TURBO
    min_silence_ms: int = 500
    preroll_sec: float = 0.3
    max_segment_sec: float = 20.0
    min_segment_sec: float = 0.4
    partial_every_sec: float = 1.0
    partials: bool = True  # 途中結果も推論する（遅れの評価では server.py と同じく True）
    vad_threshold: float = 0.5
    # 直前に確定した文字列を initial_prompt に渡す（0 なら渡さない＝server.py の現状）
    prompt_prev_chars: int = 0
    # 繰り返し・低確信のとき temperature を上げて再試行する（Whisper 標準。server.py の現状は False）
    fallback: bool = False
    # False なら再試行は確定のときだけにし、途中結果は 1 回で済ませる（途中結果で確定を待たせない）
    fallback_partials: bool = True
    # 同じ語句が 3 回以上・計 10 文字以上続いたら 1 回に縮める（推論を追加しない繰り返し対策）
    loop_cut: bool = False
    # 2 段構えの清書：この長さの無音で区切り直して起こす（0 なら清書なし）
    clean_min_silence_ms: int = 0
    clean_max_segment_sec: float = 25.0
    clean_model: str = ""  # 清書のモデル（空なら model と同じ）
    # 清書をいつ実行するか。fifo: 区切れたらすぐ（速報と同じ列に並ぶ）
    #   idle: ワーカーが空いているときだけ / silence: ワーカーが空いていて、かつ速報側が発話中でないときだけ
    #   quiet: ワーカーが空いていて、速報側が発話中でないか話し始めて clean_onset_sec 以内のとき（server.py の現状）
    clean_schedule: str = "fifo"
    clean_max_wait_sec: float = 6.0  # idle / silence / quiet でも、これだけ待ったら実行する（清書の遅れ基準 10 秒を守る）
    clean_onset_sec: float = 1.5
    # 清書が clean_max_segment_sec に達したとき、最後に確定した速報の終わりで切る（server.py の現状）
    clean_cut_at_fast: bool = False
    # 速報が max_segment_sec に達したとき、後ろ側（fast_cut_from_sec 以降）で VAD の確率が最も低い瞬間で切る。
    # 0 なら上限ちょうどで切る（文の途中で切れやすい）
    fast_cut_from_sec: float = 0.0
    # 文中・文末に紛れた定型の幻覚（「ご視聴ありがとうございました」など）を取り除く
    trim_hallu: bool = False
    # 速報の区間ごとに CAM++ で話者を付け（段階 A）、清書の区間を話者の変わり目で分ける（検証用。アプリでは使わない）。
    # test で清書の区間が増え、精度と遅れが悪化した（s7-spk）。声の特徴は別スレッドの計算とみなし、ワーカーの時間に数えない
    speaker_split: bool = False


@dataclass
class Segment:
    start: float  # 発話開始（音声上の秒）
    speech_end: float  # 発話の終わり（VAD が判定した音声上の秒。強制分割なら分割時刻）
    detected: float  # 区切りを判定した時刻（無音が続いたと判断できた時刻）
    done: float  # 確定文字が出た時刻
    first_text: float | None  # 最初に何か表示された時刻（途中結果 or 確定）
    text: str
    forced: bool
    infer_sec: float

    @property
    def latency(self) -> float:
        return self.done - self.speech_end


class Worker:
    """直列の推論ワーカーを、音声上の時計で模擬する。"""

    def __init__(self):
        self.free_at = 0.0
        self.busy_sec = 0.0

    def run(self, at: float, fn, *args):
        start = max(at, self.free_at)
        t0 = time.perf_counter()
        res = fn(*args)
        dur = time.perf_counter() - t0
        self.free_at = start + dur
        self.busy_sec += dur
        return self.free_at, dur, res


FALLBACK_TEMPS = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
LOOP_PATTERN = re.compile(r"(.{1,30}?)\1{2,}", re.DOTALL)


LOOP_MIN_CHARS = 10  # 「ははは」「そうそうそう」のような短い繰り返しは実際の発話として残す


def cut_loops(text: str) -> str:
    return LOOP_PATTERN.sub(lambda m: m.group(1) if len(m.group(0)) >= LOOP_MIN_CHARS else m.group(0), text)


HALLU_PATTERN = re.compile(r"(ご視聴ありがとうございました|チャンネル登録(を)?よろしくお願いします)[。！!]*")


_qwen_models: dict = {}


def _qwen3_asr(audio: np.ndarray, model: str) -> str:
    """Qwen3-ASR（mlx-audio）。initial_prompt と再試行には対応しない（温度 0 の 1 回のみ）。"""
    if model not in _qwen_models:
        from mlx_audio.stt.utils import load as load_stt
        _qwen_models[model] = load_stt(model)
    return _qwen_models[model].generate(audio, language="ja", temperature=0.0).text


def is_whisper(model: str) -> bool:
    return "qwen3-asr" not in model.lower()


def whisper_segment(audio: np.ndarray, model: str, prompt: str | None,
                    fallback: bool = False, trim_hallu: bool = False, loop_cut: bool = False) -> str:
    """既定値は server.py の transcribe() と同じ設定。名前に反してモデルが Qwen3-ASR なら mlx-audio で起こす。"""
    if is_whisper(model):
        r = mlx_whisper.transcribe(
            audio, path_or_hf_repo=model, language="ja", temperature=FALLBACK_TEMPS if fallback else 0.0,
            condition_on_previous_text=False, initial_prompt=prompt, verbose=None,
        )
        text = r["text"].strip()
    else:
        text = _qwen3_asr(audio, model).strip()
    if loop_cut:
        text = cut_loops(text)
    if trim_hallu:
        text = HALLU_PATTERN.sub("", text).strip()
    return "" if text in HALLUCINATIONS else text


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


def warmup(model: str):
    whisper_segment(np.zeros(SR, dtype=np.float32), model, None)


class Segmenter:
    """server.py と同じ規則で、VAD により音声を発話区間に区切る。区切り 1 系統ごとに VAD の状態を独立に持つ。"""

    def __init__(self, min_silence_ms: int, threshold: float, preroll_sec: float, max_segment_sec: float,
                 cut_from_sec: float = 0.0):
        # Silero VAD のモデルは内部状態を持つので、系統ごとに別のインスタンスを使う
        self.tap = ProbTap(load_silero_vad())
        self.vad = VADIterator(self.tap, threshold=threshold, sampling_rate=SR,
                               min_silence_duration_ms=min_silence_ms)
        self.cut_from = int(cut_from_sec * SR / VAD_CHUNK)
        self.probs: list[float] = []  # seg の各チャンクの確率（preroll ぶんは 1 とみなす）
        self.max_pre = int(preroll_sec * SR / VAD_CHUNK)
        self.max_samples = max_segment_sec * SR
        self.preroll: list[np.ndarray] = []
        self.seg: list[np.ndarray] | None = None
        self.samples = 0
        self.start = 0.0
        self.opened = 0.0  # 区間の開始（preroll 込み）、または上限で切った時刻（回した残りは数えない）

    def push(self, chunk: np.ndarray, now: float, boundary=None):
        """("start",) / ("end", audio, start, speech_end, forced) / ("grow",) / None を返す。
        boundary(start, now) が時刻を返すと、上限に達したときにその時刻で切り、残りを次の区間に回す。"""
        ev = self.vad(torch.from_numpy(chunk))
        if self.seg is None:
            self.preroll.append(chunk)
            if len(self.preroll) > self.max_pre:
                self.preroll.pop(0)
            if ev and "start" in ev:
                self.seg = list(self.preroll)
                self.probs = [1.0] * (len(self.seg) - 1) + [self.tap.last]
                self.samples = sum(len(c) for c in self.seg)
                self.start = now - self.samples / SR
                self.opened = self.start
                self.preroll = []
                return ("start",)
            return None
        self.seg.append(chunk)
        self.probs.append(self.tap.last)
        self.samples += len(chunk)
        if ev and "end" in ev:
            out = ("end", np.concatenate(self.seg), self.start, min(ev["end"] / SR, now), False)
            self.seg, self.samples = None, 0
            return out
        if self.samples >= self.max_samples:
            at = boundary(self.start, now) if boundary is not None else None
            if at is None and self.cut_from > 0 and (i := quietest_chunk(self.probs, self.cut_from)) is not None:
                at = self.start + (i + 1) * VAD_CHUNK / SR
                k = (i + 1) * VAD_CHUNK
                a = np.concatenate(self.seg)
                out = ("end", a[:k], self.start, at, True)
                self.seg, self.probs = self.seg[i + 1:], self.probs[i + 1:]
                self.samples, self.start, self.opened = len(a) - k, at, now
                return out
            if at is not None:
                a = np.concatenate(self.seg)
                k = round((at - self.start) * SR)
                out = ("end", a[:k], self.start, at, True)
                rest = a[k:]
                self.seg, self.samples, self.start = ([rest] if len(rest) else []), len(rest), at
                return out
            out = ("end", np.concatenate(self.seg), self.start, now, True)
            self.seg, self.probs, self.samples, self.start, self.opened = [], [], 0, now, now
            return out
        return ("grow",)

    def flush(self, now: float):
        if self.seg:
            out = ("end", np.concatenate(self.seg), self.start, now, False)
            self.seg = None
            return out
        return None

    def current(self) -> np.ndarray:
        return np.concatenate(self.seg)


def _segs_out(segs: list[Segment]) -> list[dict]:
    return [asdict(s) | {"latency": round(s.latency, 3)} for s in segs]


_EMBEDDER = None


def _speaker_embedder():
    global _EMBEDDER
    if _EMBEDDER is None:
        import speaker

        _EMBEDDER = speaker.load_embedder()
    return _EMBEDDER


def run_realtime(audio: np.ndarray, cfg: RealtimeConfig) -> dict:
    """速報（server.py の方式）。cfg.clean_min_silence_ms > 0 なら、同じワーカーで清書（長めの無音で区切り、
    途中結果なし）も並行して行う 2 段構えになり、"text" は清書、"fastText" は速報の結果になる。"""
    w = Worker()
    fast = Segmenter(cfg.min_silence_ms, cfg.vad_threshold, cfg.preroll_sec, cfg.max_segment_sec,
                     cfg.fast_cut_from_sec)
    clean = (Segmenter(cfg.clean_min_silence_ms, cfg.vad_threshold, cfg.preroll_sec, cfg.clean_max_segment_sec)
             if cfg.clean_min_silence_ms > 0 else None)
    segs: list[Segment] = []
    csegs: list[Segment] = []
    last_partial_at = 0
    partial_free_at = 0.0
    first_text: float | None = None
    finals_text: list[str] = []

    def prompt():
        if cfg.prompt_prev_chars <= 0 or not finals_text:
            return None
        return "".join(finals_text)[-cfg.prompt_prev_chars:]

    def transcribe(now: float, a: np.ndarray, fallback: bool):
        return w.run(now, whisper_segment, a, cfg.model, prompt(), fallback, cfg.trim_hallu, cfg.loop_cut)

    tracker, embed = None, None
    if cfg.speaker_split:
        import sys
        from pathlib import Path

        sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
        import speaker  # asr-worker/speaker.py（アプリと同じ規則）

        tracker, embed = speaker.SpeakerTracker(), _speaker_embedder()
    fast_spk: list[tuple[float, float, int]] = []  # 速報の区間（開始、終わり、話者）

    def finalize(now: float, ev):
        nonlocal first_text
        _, a, start, speech_end, forced = ev
        if len(a) < cfg.min_segment_sec * SR:
            return
        if tracker is not None:
            fast_spk.append((start, speech_end if forced else now, tracker.assign(embed(a), len(a) / SR)))
        done, dur, text = transcribe(now, a, cfg.fallback)
        if text:
            finals_text.append(text)
        ft = done if first_text is None else min(first_text, done)
        segs.append(Segment(start, speech_end, now, done, ft, text, forced, dur))

    clean_queue: list[tuple[float, tuple]] = []  # (区切れた時刻, 区間)
    fast_ends: list[float] = []  # 速報の区間が区切れた時刻（清書を速報の切れ目で切るため）

    def fast_boundary(start: float, now: float) -> float | None:
        lo = start + cfg.min_segment_sec
        return max((e for e in fast_ends if lo < e < now), default=None)

    def speaker_cuts(start: float, end: float) -> list[float]:
        """清書の区間 [start, end) の中で、速報の話者が変わる位置（前の速報の終わり）。"""
        segs = sorted(x for x in fast_spk if start <= (x[0] + x[1]) / 2 < end)
        return [e0 for (_, e0, k0), (_, _, k1) in itertools.pairwise(segs)
                if k0 != k1 and start + cfg.min_segment_sec < e0 < end]

    def finalize_clean(now: float, ev, detected: float):
        _, a, start, speech_end, forced = ev
        if len(a) < cfg.min_segment_sec * SR:
            return
        end = start + len(a) / SR
        cuts = speaker_cuts(start, end) if tracker is not None else []
        bounds = [start, *cuts, end]
        for i, (s0, s1) in enumerate(itertools.pairwise(bounds)):
            part = a[round((s0 - start) * SR):round((s1 - start) * SR)]
            if len(part) < cfg.min_segment_sec * SR:
                continue
            last = i == len(bounds) - 2
            done, dur, text = w.run(now, whisper_segment, part, cfg.clean_model or cfg.model, None, cfg.fallback,
                                    cfg.trim_hallu, cfg.loop_cut)
            # 分けた前側の区間は、話し終わり = 分けた位置とする（遅れは区切れた時刻から測るので変わらない）
            csegs.append(Segment(s0, speech_end if last else s1, detected, done, None, text,
                                 forced if last else False, dur))

    def pump_clean(now: float):
        while clean_queue:
            detected, ev = clean_queue[0]
            overdue = now - detected >= cfg.clean_max_wait_sec
            free = w.free_at <= now
            if cfg.clean_schedule == "idle" and not (free or overdue):
                return
            if cfg.clean_schedule == "silence" and not ((free and fast.seg is None) or overdue):
                return
            if cfg.clean_schedule == "quiet":
                onset = fast.seg is None or now - fast.opened <= cfg.clean_onset_sec
                if not ((free and onset) or overdue):
                    return
            clean_queue.pop(0)
            finalize_clean(now, ev, detected)

    n_chunks = len(audio) // VAD_CHUNK
    for k in range(n_chunks):
        chunk = audio[k * VAD_CHUNK:(k + 1) * VAD_CHUNK]
        now = (k + 1) * VAD_CHUNK / SR
        ev = fast.push(chunk, now)
        if ev is not None:
            if ev[0] == "start":
                last_partial_at, first_text = 0, None
            elif ev[0] == "end":
                fast_ends.append(ev[3] if ev[4] else now)  # 強制分割は切った位置
                finalize(now, ev)
                if ev[4]:  # 強制分割：同じ発話が続く
                    last_partial_at, first_text = 0, None
            elif cfg.partials and fast.samples - last_partial_at >= cfg.partial_every_sec * SR:
                last_partial_at = fast.samples
                if partial_free_at <= now:  # 前の途中結果が終わっていなければ飛ばす
                    done, _, text = transcribe(now, fast.current(), cfg.fallback and cfg.fallback_partials)
                    partial_free_at = done
                    if text and first_text is None:
                        first_text = done
        if clean is not None:
            cev = clean.push(chunk, now, fast_boundary if cfg.clean_cut_at_fast else None)
            if cev is not None and cev[0] == "end":
                clean_queue.append((now, cev))
            pump_clean(now)
    end = n_chunks * VAD_CHUNK / SR
    if (ev := fast.flush(end)) is not None:  # 音声の終わり（強制分割ではない）
        finalize(end, ev)
    if clean is not None:
        if (cev := clean.flush(end)) is not None:
            clean_queue.append((end, cev))
        for detected, cev in clean_queue:
            finalize_clean(max(end, detected), cev, detected)

    fast_text = "\n".join(s.text for s in segs if s.text)
    if clean is None:
        return {"text": fast_text, "segments": _segs_out(segs), "computeSec": round(w.busy_sec, 2)}
    return {
        "text": "\n".join(s.text for s in csegs if s.text), "segments": _segs_out(csegs),
        "fastText": fast_text, "fastSegments": _segs_out(segs), "computeSec": round(w.busy_sec, 2),
    }


def run_offline(audio: np.ndarray, model: str) -> dict:
    """compare.py の offline_transcribe と同じ設定（全体・文脈あり）。"""
    t0 = time.perf_counter()
    r = mlx_whisper.transcribe(audio, path_or_hf_repo=model, language="ja",
                               condition_on_previous_text=True, verbose=None)
    segs = [s["text"].strip() for s in r["segments"] if s["text"].strip()]
    return {"text": "\n".join(segs), "segments": [], "computeSec": round(time.perf_counter() - t0, 2)}


@dataclass
class LAConfig:
    """LocalAgreement-2（Macháček ら 2023, whisper_streaming）を、音声上の時計で模擬する。"""
    model: str = TURBO
    min_chunk_sec: float = 1.0  # 新しい音声がこれだけ溜まったら起こし直す
    buffer_trim_sec: float = 15.0  # バッファがこれを超えたら、確定済みの文末まで捨てる
    prompt_chars: int = 200  # 確定済みの文字列の末尾をヒントとして渡す
    agree: int = 2  # 連続 n 回の仮説で一致した先頭部分を確定する
    loop_cut: bool = True
    trim_hallu: bool = True


SENT_END = ("。", "？", "！", "?", "!")


def _whisper_words(audio: np.ndarray, model: str, prompt: str | None) -> list[tuple[str, float, float]]:
    r = mlx_whisper.transcribe(audio, path_or_hf_repo=model, language="ja", temperature=0.0,
                               condition_on_previous_text=False, initial_prompt=prompt,
                               word_timestamps=True, verbose=None)
    return [(w["word"], float(w["start"]), float(w["end"])) for sg in r["segments"] for w in sg.get("words", [])]


def run_local_agreement(audio: np.ndarray, cfg: LAConfig) -> dict:
    w = Worker()
    total = len(audio) / SR
    buf_start = 0.0  # バッファ先頭の音声上の時刻
    committed: list[tuple[str, float, float]] = []
    hyps: list[list[tuple[str, float, float]]] = []  # 直近の未確定の仮説
    first_seen: dict[tuple[str, float], float] = {}
    segs: list[Segment] = []
    last_end = 0.0  # 最後に確定した単語の終わり
    now = 0.0
    next_at = cfg.min_chunk_sec

    def commit(words, at):
        nonlocal last_end
        if not words:
            return
        text = "".join(x[0] for x in words)
        ft = min(first_seen.get((x[0], round(x[1], 1)), at) for x in words)
        segs.append(Segment(words[0][1], words[-1][2], at, at, ft, text, False, 0.0))
        committed.extend(words)
        last_end = words[-1][2]

    while True:
        now = max(next_at, w.free_at)
        now = min(now, total)
        a = audio[int(buf_start * SR): int(now * SR)]
        prompt = "".join(x[0] for x in committed)[-cfg.prompt_chars:] if cfg.prompt_chars else None
        done, _, words = w.run(now, _whisper_words, a, cfg.model, prompt or None)
        words = [(t, buf_start + s, buf_start + e) for t, s, e in words]
        # 既に確定した範囲の単語は除く（whisper_streaming と同様に 0.1 秒の余裕を見る）
        if committed:
            words = [x for x in words if x[1] >= last_end - 0.1]
        for x in words:
            first_seen.setdefault((x[0], round(x[1], 1)), done)
        hyps = (hyps + [words])[-cfg.agree:]
        if len(hyps) == cfg.agree:
            n = 0
            while all(n < len(h) for h in hyps) and len({h[n][0] for h in hyps}) == 1:
                n += 1
            agreed = hyps[-1][:n]
            commit(agreed, done)
            hyps = [h[n:] for h in hyps]
        if now >= total:
            commit(hyps[-1] if hyps else [], done)
            break
        # バッファが長くなったら、確定済みの最後の文末（無ければ最後の確定単語）まで捨てる
        if now - buf_start > cfg.buffer_trim_sec and committed:
            cut = next((x[2] for x in reversed(committed) if x[0].endswith(SENT_END) and x[2] > buf_start),
                       last_end)
            if cut > buf_start:
                buf_start = cut
                hyps = [[x for x in h if x[1] >= cut - 0.05] for h in hyps]
        next_at = now + cfg.min_chunk_sec

    text = "".join(x[0] for x in committed)
    if cfg.loop_cut:
        text = cut_loops(text)
    if cfg.trim_hallu:
        text = HALLU_PATTERN.sub("", text)
    return {"text": text, "segments": [asdict(s) | {"latency": round(s.latency, 3)} for s in segs],
            "computeSec": round(w.busy_sec, 2)}


def run_oracle(audio: np.ndarray, utts: list[dict], cfg: RealtimeConfig) -> dict:
    """正解の発話の区切りで 1 文ずつ文字起こしする（区切りが完璧な場合＝区切り方の改善で届く上限の目安）。
    推論設定はリアルタイムと同じ（cfg.fallback / trim_hallu も反映）。前後 0.1 秒の余白をつける。"""
    texts, busy = [], 0.0
    for u in utts:
        a = audio[max(0, int((u["start"] - 0.1) * SR)): int((u["end"] + 0.1) * SR)]
        t0 = time.perf_counter()
        t = whisper_segment(a, cfg.model, None, cfg.fallback, cfg.trim_hallu, cfg.loop_cut)
        busy += time.perf_counter() - t0
        if t:
            texts.append(t)
    return {"text": "\n".join(texts), "segments": [], "computeSec": round(busy, 2)}


@dataclass
class RunSpec:
    pipeline: str  # realtime | offline
    realtime: RealtimeConfig = field(default_factory=RealtimeConfig)
    offline_model: str = TURBO
