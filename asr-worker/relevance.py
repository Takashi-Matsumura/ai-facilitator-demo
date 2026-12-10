"""発話が議題に関係するかを判定する（3段階）。

  A. ルール     : 相づち・空文字を即座に落とす（1ms 未満）
  B. 埋め込み   : ruri-v3 で発話と各議題の類似度を出す（約30ms）
  C. 小型LLM    : 文脈つきで種類・議題を決める（数百ms）

mode:
  "b"   : A + B のみ（しきい値で topic / chat を分ける）
  "abc" : A + B で判断がつかない発話だけ C に回す
  "ac"  : A で落ちなかった発話はすべて C（B は議題の候補として参考にする）
"""

from __future__ import annotations

import json
import re
import time
import unicodedata
from dataclasses import asdict, dataclass

LABELS = ("topic", "chat", "progress", "backchannel")
KINDS = ("内容", "決定", "ToDo", "質問")

EMBED_MODEL = "cl-nagoya/ruri-v3-310m"
LLM_MODEL = "mlx-community/Qwen3-4B-Instruct-2507-4bit"

_BACKCHANNEL = re.compile(
    r"^(はい|うん|ええ|へえ|へー|なるほど|そうですね|そうですか|そうなんですね|はあ|ふーん|ほう|あー|えー|えっと|えーと|うーん)+$"
)


def _norm(s: str) -> str:
    return re.sub(r"[\s\W_]", "", unicodedata.normalize("NFKC", s))


@dataclass
class Judgement:
    label: str
    kind: str | None
    agenda: int | None  # 議題の番号（0 始まり）
    score: float | None  # B の類似度（最大値）
    stage: str  # "A" | "B" | "C"
    latency_ms: float

    def to_dict(self) -> dict:
        return asdict(self)


class Models:
    """埋め込みモデルと LLM。プロセスで 1 つだけ読み込んで共有する。"""

    def __init__(self, device: str = "mps"):
        from mlx_lm import load
        from sentence_transformers import SentenceTransformer

        self.embedder = SentenceTransformer(EMBED_MODEL, device=device)
        self.llm, self.tok = load(LLM_MODEL)

    def embed(self, texts: list[str]):
        return self.embedder.encode(texts, normalize_embeddings=True, convert_to_numpy=True)

    def chat(self, system: str, user: str, max_tokens: int = 48) -> str:
        from mlx_lm import generate

        prompt = self.tok.apply_chat_template(
            [{"role": "system", "content": system}, {"role": "user", "content": user}],
            add_generation_prompt=True,
            tokenize=False,
        )
        return generate(self.llm, self.tok, prompt=prompt, max_tokens=max_tokens)


SYSTEM_PROMPT = """あなたは会議の書記です。与えられた「対象の発話」を分類し、JSON だけを1行で返してください。

label の定義:
- topic: 議題について中身のある発言。意見・情報・質問・決定・担当や期限の約束、賛否の表明（「賛成です」「それでいいと思います」）を含む。
- chat: 議題と関係のない雑談。議題に出てくる語を含んでいても、話の目的が議題の検討でなければ chat。
- progress: 会議の進行に関する発言（開始、次の議題へ移る、話を戻す、終了の挨拶）。
- backchannel: 内容のない相づち（「はい」「なるほど」など）。

kind（label が topic のときだけ。それ以外は null）:
- 内容: 意見・情報・提案
- 決定: 合意・決定・賛成の表明
- ToDo: 誰かが何かをやると引き受けた、または割り当てた
- 質問: 答えを求める問いかけ

agenda: 関係する議題の番号。該当なし・topic 以外は null。

出力形式: {"label": "...", "kind": "...", "agenda": 番号}"""


class RelevanceClassifier:
    def __init__(self, models: Models, agenda: list[str], mode: str = "abc",
                 hi: float = 0.88, lo: float = 0.80, context: int = 4):
        self.m = models
        self.agenda = [a.strip() for a in agenda if a.strip()]
        self.mode = mode
        self.hi, self.lo = hi, lo
        self.context = context
        self.history: list[str] = []
        self.agenda_emb = self.m.embed([f"検索文書: {a}" for a in self.agenda]) if self.agenda else None

    def similarity(self, text: str) -> tuple[float | None, int | None]:
        if self.agenda_emb is None:
            return None, None
        q = self.m.embed([f"検索クエリ: {text}"])[0]
        sims = self.agenda_emb @ q
        i = int(sims.argmax())
        return float(sims[i]), i

    def classify(self, text: str) -> Judgement:
        t0 = time.perf_counter()
        try:
            return self._classify(text, t0)
        finally:
            self.history.append(text)

    def _done(self, t0, **kw) -> Judgement:
        return Judgement(latency_ms=round((time.perf_counter() - t0) * 1000, 1), **kw)

    def _classify(self, text: str, t0: float) -> Judgement:
        n = _norm(text)
        if not n or _BACKCHANNEL.match(n):
            return self._done(t0, label="backchannel", kind=None, agenda=None, score=None, stage="A")

        score, idx = self.similarity(text)

        if self.mode == "b" or score is None:
            label = "topic" if score is not None and score >= (self.hi + self.lo) / 2 else "chat"
            return self._done(t0, label=label, kind=None, agenda=idx if label == "topic" else None,
                              score=score, stage="B")

        if self.mode == "abc":
            if score >= self.hi:
                return self._done(t0, label="topic", kind=None, agenda=idx, score=score, stage="B")
            if score <= self.lo:
                return self._done(t0, label="chat", kind=None, agenda=None, score=score, stage="B")

        label, kind, agenda = self._llm(text, idx)
        return self._done(t0, label=label, kind=kind, agenda=agenda, score=score, stage="C")

    def _llm(self, text: str, hint: int | None) -> tuple[str, str | None, int | None]:
        agenda_lines = "\n".join(f"{i}. {a}" for i, a in enumerate(self.agenda)) or "（未入力）"
        ctx = "\n".join(f"- {h}" for h in self.history[-self.context:]) or "（なし）"
        hint_line = f"\n（参考: 語の類似度では議題 {hint} が最も近い）" if hint is not None else ""
        user = f"議題:\n{agenda_lines}\n\n直前の発話:\n{ctx}\n\n対象の発話:\n{text}{hint_line}"
        raw = self.m.chat(SYSTEM_PROMPT, user)
        return parse_llm(raw, len(self.agenda))


def parse_llm(raw: str, n_agenda: int) -> tuple[str, str | None, int | None]:
    """LLM の出力を検証する。壊れていたら安全側（topic・種類不明）に倒す。"""
    m = re.search(r"\{.*\}", raw, re.S)
    try:
        d = json.loads(m.group(0)) if m else {}
    except json.JSONDecodeError:
        d = {}
    label = d.get("label") if d.get("label") in LABELS else "topic"
    kind = d.get("kind") if label == "topic" and d.get("kind") in KINDS else None
    agenda = d.get("agenda")
    if not (label == "topic" and isinstance(agenda, int) and 0 <= agenda < n_agenda):
        agenda = None
    return label, kind, agenda
