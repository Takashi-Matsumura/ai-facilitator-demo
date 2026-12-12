export type DiffPart = { op: "eq" | "ins" | "del"; text: string };

/** 計算量の上限（文字数の積）。これを超える長さは差分を出さない。 */
const MAX_CELLS = 250_000;

/**
 * 文字単位の差分（最長共通部分列）。before → after で、
 * after にだけある文字を ins、before にだけある文字を del とする。
 * 長すぎるときは null を返す。
 */
export function charDiff(before: string, after: string): DiffPart[] | null {
  const a = Array.from(before);
  const b = Array.from(after);
  const n = a.length;
  const m = b.length;
  if (n * m > MAX_CELLS) return null;

  // dp[i][j] = a[i:] と b[j:] の最長共通部分列の長さ
  const dp: Int32Array[] = Array.from({ length: n + 1 }, () => new Int32Array(m + 1));
  for (let i = n - 1; i >= 0; i--) {
    for (let j = m - 1; j >= 0; j--) {
      dp[i][j] = a[i] === b[j] ? dp[i + 1][j + 1] + 1 : Math.max(dp[i + 1][j], dp[i][j + 1]);
    }
  }

  const parts: DiffPart[] = [];
  const push = (op: DiffPart["op"], ch: string) => {
    const last = parts[parts.length - 1];
    if (last?.op === op) last.text += ch;
    else parts.push({ op, text: ch });
  };
  let i = 0;
  let j = 0;
  while (i < n && j < m) {
    if (a[i] === b[j]) {
      push("eq", a[i]);
      i++;
      j++;
    } else if (dp[i + 1][j] >= dp[i][j + 1]) {
      push("del", a[i++]);
    } else {
      push("ins", b[j++]);
    }
  }
  while (i < n) push("del", a[i++]);
  while (j < m) push("ins", b[j++]);
  return parts;
}
