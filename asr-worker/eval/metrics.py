"""文字起こしの評価指標。

CER の正規化はアプリ側（lib/cer.ts の normalizeForCer）と同じ規則にそろえる:
  NFKC で全角/半角をそろえ、空白・句読点・記号（Unicode の P* / S*）を除く。
表記ゆれ（漢字/かな、漢数字/算用数字）は吸収しない。その分 CER は厳しめに出る。
"""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass

KANJI_DIGITS = str.maketrans("〇一二三四五六七八九", "0123456789")


def normalize(s: str, lenient: bool = False) -> str:
    """lenient=True なら漢数字の「〇〜九」を算用数字にそろえる（正解・結果の両方に同じ変換をかける）。
    「十・百・千」を含む位取りの表記（「二十」→「20」）は扱わない。"""
    s = unicodedata.normalize("NFKC", s)
    if lenient:
        s = s.translate(KANJI_DIGITS)
    return "".join(c for c in s if not c.isspace() and unicodedata.category(c)[0] not in ("P", "S"))


@dataclass
class EditCounts:
    ref_len: int = 0
    sub: int = 0
    dele: int = 0
    ins: int = 0

    @property
    def edits(self) -> int:
        return self.sub + self.dele + self.ins

    @property
    def cer(self) -> float | None:
        return self.edits / self.ref_len if self.ref_len else None

    def __add__(self, o: EditCounts) -> EditCounts:
        return EditCounts(self.ref_len + o.ref_len, self.sub + o.sub, self.dele + o.dele, self.ins + o.ins)

    def as_dict(self) -> dict:
        c = self.cer
        return {"refLen": self.ref_len, "sub": self.sub, "del": self.dele, "ins": self.ins,
                "cer": None if c is None else round(c, 4)}


def edit_counts(reference: str, hypothesis: str, lenient: bool = False) -> EditCounts:
    """編集距離を置換・脱落・挿入に分解して数える（O(n·m)、数千文字×数千文字まで想定）。"""
    r, h = normalize(reference, lenient), normalize(hypothesis, lenient)
    n, m = len(r), len(h)
    # 各セルに (距離, 置換, 脱落, 挿入) を持つ。同距離なら置換を優先して数え方を安定させる
    prev = [(j, 0, 0, j) for j in range(m + 1)]
    for i in range(1, n + 1):
        curr = [(i, 0, i, 0)] + [None] * m
        ri = r[i - 1]
        for j in range(1, m + 1):
            d, s, de, ins = prev[j - 1]
            best = (d, s, de, ins) if ri == h[j - 1] else (d + 1, s + 1, de, ins)
            d2, s2, de2, ins2 = prev[j]
            if d2 + 1 < best[0]:
                best = (d2 + 1, s2, de2 + 1, ins2)
            d3, s3, de3, ins3 = curr[j - 1]
            if d3 + 1 < best[0]:
                best = (d3 + 1, s3, de3, ins3 + 1)
            curr[j] = best
        prev = curr
    _, s, de, ins = prev[m]
    return EditCounts(n, s, de, ins)


def percentile(xs: list[float], p: float) -> float | None:
    if not xs:
        return None
    xs = sorted(xs)
    k = (len(xs) - 1) * p / 100
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)
