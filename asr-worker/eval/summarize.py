"""評価結果を Markdown の表にまとめる。

  uv run python eval/summarize.py reazon-dev fleurs-dev
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from metrics import EditCounts, edit_counts

LENIENT = "--lenient" in sys.argv  # 漢数字をそろえた CER の列を足す（保存済みの文字起こしから計算し直す）


def lenient_cer(set_name: str, tag: str) -> float | None:
    p = HERE / "results" / "raw" / set_name / f"{tag}.json"
    if not p.exists():
        return None
    total = EditCounts()
    for r in json.loads(p.read_text()):
        total += edit_counts(r["ref"], r["hyp"], lenient=True)
    return total.cer


def pct(x):
    return "-" if x is None else f"{x * 100:.1f}%"


def num(x, f="{:.2f}"):
    return "-" if x is None else f.format(x)


def table(set_name: str) -> str:
    rows = []
    for p in sorted((HERE / "results" / set_name).glob("*.json"), key=lambda p: p.stat().st_mtime):
        j = json.loads(p.read_text())
        t, lat = j["total"], j.get("latency") or {}
        rows.append(
            f"| {j['tag']} | {pct(t['cer'])} | {t['sub']} | {t['del']} | {t['ins']} | {num(j['rtf'])} "
            f"| {num(lat.get('p50'))} | {num(lat.get('p90'))} | {pct(lat.get('within1.5s'))} | {pct(lat.get('within10s'))} |"
            + (f" {pct(lenient_cer(set_name, j['tag']))} |" if LENIENT else "")
        )
        if j.get("fast"):  # 2 段構え：上の行は清書、この行は同じ実行の速報
            f = j["fast"]
            rows.append(f"| └ 速報 | {pct(f['total']['cer'])} | {f['total']['sub']} | {f['total']['del']} "
                        f"| {f['total']['ins']} | | {num(f['p50'])} | {num(f['p90'])} | {pct(f['within1.5s'])} | |" + (" |" if LENIENT else ""))
    head = (f"### {set_name}\n\n| 条件 | CER | 置換 | 脱落 | 挿入 | RTF | 遅れ p50 (秒) | 遅れ p90 (秒) | 1.5秒以内 | 10秒以内 |"
            + (" CER（漢数字をそろえる） |" if LENIENT else "") + "\n"
            + "|---|---|---|---|---|---|---|---|---|---|" + ("---|" if LENIENT else ""))
    return head + "\n" + "\n".join(rows)


if __name__ == "__main__":
    print("\n\n".join(table(s) for s in sys.argv[1:] if not s.startswith("--")))
