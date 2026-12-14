"""話者の区別の指標。

- 発言単位の正解率（主な指標）：正解の各発言に、仮説のうち時間が最も重なる話者を当て、
  対応付け後に正解の話者と一致した割合。テキストのある発言は文字数で重み付けする（相づちは 1 文字扱い）
- DER：誤った話者・話者なし・余計な話者の時間の合計 ÷ 話した時間（10 ms 単位、境界の前後 0.25 秒は数えない）
- 仮説の話者 1・2… と正解の話者の対応は、重なる時間の合計が最大になる組み合わせ（ハンガリー法）で決める
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment

FRAME = 0.01
COLLAR = 0.25


def _matrix(segs: list[tuple[float, float, str]], labels: list[str], n: int) -> np.ndarray:
    m = np.zeros((len(labels), n), dtype=bool)
    idx = {s: i for i, s in enumerate(labels)}
    for a, b, s in segs:
        m[idx[s], round(a / FRAME): round(b / FRAME)] = True
    return m


def mapping(ref: list[tuple[float, float, str]], hyp: list[tuple[float, float, str]]) -> dict[str, str]:
    """仮説の話者 → 正解の話者。対応の付かない仮説の話者は含まれない。"""
    rl, hl = sorted({s for *_, s in ref}), sorted({s for *_, s in hyp})
    if not rl or not hl:
        return {}
    n = int(max(b for _, b, _ in ref + hyp) / FRAME) + 2
    r, h = _matrix(ref, rl, n), _matrix(hyp, hl, n)
    cost = -(h.astype(np.int32) @ r.T.astype(np.int32))  # 仮説 × 正解の重なり
    hi, ri = linear_sum_assignment(cost)
    return {hl[i]: rl[j] for i, j in zip(hi, ri)}


def der(ref: list[tuple[float, float, str]], hyp: list[tuple[float, float, str]]) -> dict:
    rl, hl = sorted({s for *_, s in ref}), sorted({s for *_, s in hyp})
    n = int(max(b for _, b, _ in ref + hyp) / FRAME) + 2
    r = _matrix(ref, rl, n)
    m = mapping(ref, hyp)
    h_mapped = np.zeros_like(r)
    h_other = np.zeros(n, dtype=np.int32)  # 対応の付かない仮説の話者
    for s in hl:
        row = _matrix([x for x in hyp if x[2] == s], [s], n)[0]
        if s in m:
            h_mapped[rl.index(m[s])] |= row
        else:
            h_other += row
    keep = np.ones(n, dtype=bool)  # 正解の境界の前後 COLLAR 秒は数えない
    c = int(COLLAR / FRAME)
    for a, b, _ in ref:
        for x in (round(a / FRAME), round(b / FRAME)):
            keep[max(0, x - c): x + c] = False
    n_ref = r.sum(0)[keep]
    n_hyp = (h_mapped.sum(0) + h_other)[keep]
    n_ok = (r & h_mapped).sum(0)[keep]
    miss = np.maximum(n_ref - n_hyp, 0).sum()
    fa = np.maximum(n_hyp - n_ref, 0).sum()
    conf = (np.minimum(n_ref, n_hyp) - n_ok).sum()
    total = n_ref.sum()
    return {"der": float((miss + fa + conf) / total), "miss": float(miss / total), "fa": float(fa / total),
            "confusion": float(conf / total), "refSec": float(total * FRAME)}


def utt_accuracy(utts: list[dict], hyp: list[tuple[float, float, str]]) -> dict:
    """utts: 正解の発言（start, end, speaker, text, backchannel?）。"""
    ref = [(u["start"], u["end"], u["speaker"]) for u in utts]
    m = mapping(ref, hyp)
    ok = tot = 0.0
    ok_bc = n_bc = 0
    for u in utts:
        ov: dict[str, float] = {}
        for a, b, s in hyp:
            d = min(b, u["end"]) - max(a, u["start"])
            if d > 0:
                ov[s] = ov.get(s, 0.0) + d
        got = m.get(max(ov, key=ov.get)) if ov else None
        hit = got == u["speaker"]
        w = max(len(u.get("text") or ""), 1)
        ok += w * hit
        tot += w
        if u.get("backchannel"):
            n_bc += 1
            ok_bc += hit
    return {"acc": ok / tot, "bcAcc": (ok_bc / n_bc) if n_bc else None, "nBackchannel": n_bc}


def score(utts: list[dict], hyp: list[tuple[float, float, str]]) -> dict:
    ref = [(u["start"], u["end"], u["speaker"]) for u in utts]
    n_ref, n_hyp = len({s for *_, s in ref}), len({s for *_, s in hyp})
    return {**utt_accuracy(utts, hyp), **der(ref, hyp), "nRef": n_ref, "nHyp": n_hyp, "countOk": n_ref == n_hyp}
