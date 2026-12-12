"""聞き取った発話から「何について話しているか」を更新し続ける。

確定した発話を溜めておき、一定量（文字数・発話数・経過時間）に達したら、
前回の把握内容＋新しい発話をローカル LLM に渡して更新させる（毎回作り直さない）。
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field

from relevance import Models

UPDATE_MIN_CHARS = 120  # 新しい発話がこの文字数に達したら更新
UPDATE_MIN_UTTERANCES = 5  # または、この発話数に達したら更新
UPDATE_MAX_WAIT_SEC = 30.0  # または、前回の更新からこの秒数が経ち、新しい発話があれば更新
CONTEXT_UTTERANCES = 4  # 新しい発話の前に添える、既に反映済みの発話の数
MAX_NEW_CHARS = 2000  # 1回の更新で渡す新しい発話の上限（古いものから切り捨て）

SYSTEM_PROMPT = """あなたは、動画や会話を聞きながら「何について話しているか」を把握し続ける記録係です。
これまでの把握内容と、新しく聞き取った発言をもとに、把握内容を更新してください。
発言は音声認識の結果なので、誤認識を含むことがあります。不自然な語は文脈から推測して読んでください。

JSON だけを1行で返してください。
{"title": "全体として何についての話か（25字以内）",
 "current": "直近の発言は何の話か（25字以内）",
 "summary": "ここまでの全体の要約（3文以内）",
 "keywords": ["重要な語（5個以内）"],
 "shifted": 直近で話題が別の話題にはっきり移ったなら true、続いているなら false}"""


@dataclass
class TopicState:
    title: str = ""
    current: str = ""
    summary: str = ""
    keywords: list[str] = field(default_factory=list)
    # 話題の移り変わり（直近の話題が変わった時点）
    history: list[dict] = field(default_factory=list)


class TopicTracker:
    def __init__(self, models: Models):
        self.m = models
        self.state = TopicState()
        self.done: list[str] = []  # 既に反映済みの発話
        self.pending: list[tuple[str, float]] = []  # (発話, 音声上の時刻[秒])
        self.last_update = time.monotonic()

    def add(self, text: str, at_sec: float):
        self.pending.append((text, at_sec))

    def should_update(self) -> bool:
        if not self.pending:
            return False
        chars = sum(len(t) for t, _ in self.pending)
        return (
            chars >= UPDATE_MIN_CHARS
            or len(self.pending) >= UPDATE_MIN_UTTERANCES
            or time.monotonic() - self.last_update >= UPDATE_MAX_WAIT_SEC
        )

    def take(self) -> list[tuple[str, float]]:
        """溜まった発話を取り出す（イベントループ側で呼ぶ。add と同じスレッドで扱い、取りこぼしを防ぐ）。"""
        batch, self.pending = self.pending, []
        self.last_update = time.monotonic()
        return batch

    def update(self, batch: list[tuple[str, float]]) -> dict | None:
        """LLM で把握内容を更新する（推論スレッドで呼ぶ）。失敗したら None を返し、前回の内容を保つ。"""
        t0 = time.perf_counter()

        new_lines = [t for t, _ in batch]
        while sum(len(t) for t in new_lines) > MAX_NEW_CHARS and len(new_lines) > 1:
            new_lines.pop(0)
        at_sec = batch[-1][1]

        s = self.state
        current = (
            json.dumps({"title": s.title, "current": s.current, "summary": s.summary, "keywords": s.keywords},
                       ensure_ascii=False)
            if s.title else "（まだなし）"
        )
        flow = " → ".join(h["current"] for h in s.history[-6:]) or "（まだなし）"
        context = "\n".join(f"- {t}" for t in self.done[-CONTEXT_UTTERANCES:]) or "（なし）"
        new = "\n".join(f"- {t}" for t in new_lines)
        user = (f"これまでの把握内容:\n{current}\n\nこれまでの話題の流れ:\n{flow}\n\n"
                f"直前の発言（反映済み）:\n{context}\n\n新しく聞き取った発言:\n{new}")

        raw = self.m.chat(SYSTEM_PROMPT, user, max_tokens=320)
        self.done.extend(t for t, _ in batch)
        parsed = _parse(raw)
        if parsed is None:
            return None

        first = not s.title
        s.title = parsed["title"] or s.title
        s.summary = parsed["summary"] or s.summary
        s.keywords = parsed["keywords"] or s.keywords
        new_current = parsed["current"] or s.current
        if first or (parsed["shifted"] and new_current != s.current):
            s.history.append({"atSec": round(batch[0][1], 1), "current": new_current})
        s.current = new_current

        return {
            "title": s.title, "current": s.current, "summary": s.summary, "keywords": s.keywords,
            "history": s.history, "atSec": round(at_sec, 1), "utterances": len(self.done),
            "latencyMs": round((time.perf_counter() - t0) * 1000),
        }


def _parse(raw: str) -> dict | None:
    m = re.search(r"\{.*\}", raw, re.S)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None

    def text(key: str, limit: int) -> str:
        v = d.get(key)
        return v.strip()[:limit] if isinstance(v, str) else ""

    kws = d.get("keywords")
    keywords = [k.strip()[:30] for k in kws if isinstance(k, str) and k.strip()][:5] if isinstance(kws, list) else []
    return {
        "title": text("title", 40), "current": text("current", 40), "summary": text("summary", 300),
        "keywords": keywords, "shifted": d.get("shifted") is True,
    }
