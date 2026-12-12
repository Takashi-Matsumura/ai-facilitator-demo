/** 比較用の正規化：全角/半角を揃え、空白・句読点・記号を除く（表記の揺れで差が出すぎないように）。 */
export function normalizeForCer(s: string): string {
  return s.normalize("NFKC").replace(/[\s\p{P}\p{S}]/gu, "");
}

/**
 * 文字誤り率（CER）= 編集距離 / 基準テキストの文字数。
 * 基準が正解テキストなら誤り率、別の文字起こしなら「相違率」として読む。
 * 計算量は O(n·m)。20 分程度（数千文字）までを想定。
 */
export function cer(reference: string, hypothesis: string): number | null {
  const ref = Array.from(normalizeForCer(reference));
  const hyp = Array.from(normalizeForCer(hypothesis));
  if (ref.length === 0) return null;

  let prev = new Int32Array(hyp.length + 1);
  let curr = new Int32Array(hyp.length + 1);
  for (let j = 0; j <= hyp.length; j++) prev[j] = j;
  for (let i = 1; i <= ref.length; i++) {
    curr[0] = i;
    for (let j = 1; j <= hyp.length; j++) {
      const cost = ref[i - 1] === hyp[j - 1] ? 0 : 1;
      curr[j] = Math.min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost);
    }
    [prev, curr] = [curr, prev];
  }
  return prev[hyp.length] / ref.length;
}
