"""議題関連度判定の評価。

使い方: uv run python eval/relevance_eval.py [--modes b,abc,ac] [--hi 0.88 --lo 0.80] [--dist]

指標:
- 振り分け（topic かそれ以外か）の適合率 / 再現率 / F1。議事録に載せるかどうかの判断に相当
- 4分類（topic / chat / progress / backchannel）の正解率
- 種類（内容 / 決定 / ToDo / 質問）の正解率：正解も予測も topic の発話について
- 1発話あたりの判定時間、LLM に回した割合
"""

import argparse
import json
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))

from relevance import Models, RelevanceClassifier  # noqa: E402

DATA = json.loads((ROOT / "meetings.json").read_text(encoding="utf-8"))["meetings"]


def show_distribution(models: Models):
    by_label = defaultdict(list)
    for m in DATA:
        clf = RelevanceClassifier(models, m["agenda"], mode="b")
        for u in m["utterances"]:
            s, _ = clf.similarity(u["text"])
            by_label[u["label"]].append((s, u["text"]))
    for label, xs in by_label.items():
        vals = sorted(s for s, _ in xs)
        print(f"{label:12s} n={len(vals):2d} min={vals[0]:.3f} p50={statistics.median(vals):.3f} max={vals[-1]:.3f}")
    print("\n類似度の高い順（topic 以外は ×）")
    allx = sorted(((s, lab, t) for lab, xs in by_label.items() for s, t in xs), reverse=True)
    for s, lab, t in allx:
        print(f"  {s:.3f} {'  ' if lab == 'topic' else '× '}{lab:11s} {t}")


def evaluate(models: Models, mode: str, hi: float, lo: float):
    rows = []
    for m in DATA:
        clf = RelevanceClassifier(models, m["agenda"], mode=mode, hi=hi, lo=lo)
        clf.classify("（ウォームアップ）")
        clf.history.clear()
        for u in m["utterances"]:
            j = clf.classify(u["text"])
            rows.append((u, j))

    tp = sum(1 for u, j in rows if u["label"] == "topic" and j.label == "topic")
    fp = sum(1 for u, j in rows if u["label"] != "topic" and j.label == "topic")
    fn = sum(1 for u, j in rows if u["label"] == "topic" and j.label != "topic")
    p = tp / (tp + fp) if tp + fp else 0
    r = tp / (tp + fn) if tp + fn else 0
    f1 = 2 * p * r / (p + r) if p + r else 0
    acc4 = sum(1 for u, j in rows if u["label"] == j.label) / len(rows)
    kinds = [(u, j) for u, j in rows if u["label"] == "topic" and j.label == "topic" and j.kind]
    kind_acc = sum(1 for u, j in kinds if u["kind"] == j.kind) / len(kinds) if kinds else None
    lat = [j.latency_ms for _, j in rows]
    stages = Counter(j.stage for _, j in rows)

    print(f"\n=== mode={mode} (hi={hi}, lo={lo}) ===")
    print(f"振り分け: 適合率 {p:.1%} / 再現率 {r:.1%} / F1 {f1:.3f}  (TP {tp}, FP {fp}, FN {fn})")
    print(f"4分類 正解率: {acc4:.1%}" + ("" if mode != "b" else "（b は progress/backchannel を出し分けない）"))
    if kind_acc is not None:
        print(f"種類 正解率: {kind_acc:.1%} (n={len(kinds)})")
    print(f"判定時間: 平均 {statistics.mean(lat):.0f}ms / p90 {sorted(lat)[int(0.9 * (len(lat) - 1))]:.0f}ms / 最大 {max(lat):.0f}ms")
    print(f"段階の内訳: {dict(stages)}  → LLM に回した割合 {stages['C'] / len(rows):.0%}")
    print("誤り:")
    for u, j in rows:
        wrong_label = u["label"] != j.label
        wrong_kind = u["label"] == "topic" and j.label == "topic" and j.kind and u.get("kind") != j.kind
        if wrong_label or wrong_kind:
            got = j.label + (f"/{j.kind}" if j.kind else "")
            want = u["label"] + (f"/{u['kind']}" if u.get("kind") else "")
            score = f"{j.score:.3f}" if j.score is not None else "  -  "
            print(f"  [{j.stage}] {score} 正解 {want:12s} 予測 {got:12s} {u['text']}")
    return {"mode": mode, "precision": p, "recall": r, "f1": f1, "acc4": acc4, "kind_acc": kind_acc,
            "latency_mean_ms": statistics.mean(lat), "llm_ratio": stages["C"] / len(rows)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modes", default="b,abc,ac")
    ap.add_argument("--hi", type=float, default=0.88)
    ap.add_argument("--lo", type=float, default=0.80)
    ap.add_argument("--dist", action="store_true", help="類似度の分布だけを表示する")
    args = ap.parse_args()

    models = Models()
    if args.dist:
        show_distribution(models)
        return
    results = [evaluate(models, mode, args.hi, args.lo) for mode in args.modes.split(",")]
    print("\n| 方式 | 適合率 | 再現率 | F1 | 4分類 | 種類 | 平均判定時間 | LLM 割合 |")
    print("|---|---|---|---|---|---|---|---|")
    for r in results:
        kind = f"{r['kind_acc']:.0%}" if r["kind_acc"] is not None else "-"
        acc4 = f"{r['acc4']:.0%}" if r["mode"] != "b" else "-"
        print(f"| {r['mode']} | {r['precision']:.0%} | {r['recall']:.0%} | {r['f1']:.3f} | {acc4} | {kind} "
              f"| {r['latency_mean_ms']:.0f}ms | {r['llm_ratio']:.0%} |")


if __name__ == "__main__":
    main()
