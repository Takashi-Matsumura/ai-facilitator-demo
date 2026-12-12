"use client";

/** 検証用の集計。速報・清書の待ち時間と、清書による書き換えの量。 */
export type SessionStats = {
  fastLatencies: number[]; // 速報：話し終わり（区切りの判定）から確定まで（秒）
  cleanLatencies: number[]; // 清書：区切りが決まってから結果が出るまで（秒）
  cleans: number; // 清書の件数
  rewritten: number; // そのうち速報から文字が変わった件数
  rewriteEdits: number; // 書き換えた文字数（編集距離の合計。空白・句読点は除く）
  cleanChars: number; // 清書の文字数の合計（同上）
};

export const EMPTY_STATS: SessionStats = {
  fastLatencies: [], cleanLatencies: [], cleans: 0, rewritten: 0, rewriteEdits: 0, cleanChars: 0,
};

/** 合格の基準（検証計画で決めた値） */
export const FAST_LIMIT_SEC = 1.5;
export const CLEAN_LIMIT_SEC = 10;

function quantile(xs: number[], q: number): number | null {
  if (xs.length === 0) return null;
  const s = xs.toSorted((a, b) => a - b);
  return s[Math.floor(q * (s.length - 1))];
}

const sec = (v: number | null) => (v === null ? "–" : `${v.toFixed(2)} 秒`);
const pct = (v: number | null) => (v === null ? "–" : `${Math.round(v * 100)}%`);

function LatencyBlock({ label, xs, limit }: { label: string; xs: number[]; limit: number }) {
  const within = xs.length ? xs.filter((x) => x <= limit).length / xs.length : null;
  const p90 = quantile(xs, 0.9);
  const ok = p90 === null ? null : p90 <= limit;
  return (
    <div className="flex flex-col gap-1">
      <div className="flex items-baseline justify-between">
        <h3 className="text-sm font-semibold">{label}</h3>
        <span className="text-xs text-zinc-500">{xs.length} 件 ・ 基準 {limit} 秒以内</span>
      </div>
      <dl className="grid grid-cols-3 gap-2 text-center">
        <div className="rounded bg-zinc-50 px-1 py-1.5 dark:bg-zinc-900">
          <dt className="text-[11px] text-zinc-500">中央値</dt>
          <dd className="font-mono text-sm tabular-nums">{sec(quantile(xs, 0.5))}</dd>
        </div>
        <div
          className="rounded bg-zinc-50 px-1 py-1.5 dark:bg-zinc-900"
          title="10 回に 1 回はこれより遅い"
        >
          <dt className="text-[11px] text-zinc-500">遅いとき（90%）</dt>
          <dd
            className={`font-mono text-sm tabular-nums ${ok === false ? "text-red-600 dark:text-red-400" : ""}`}
          >
            {sec(p90)}
          </dd>
        </div>
        <div className="rounded bg-zinc-50 px-1 py-1.5 dark:bg-zinc-900">
          <dt className="text-[11px] text-zinc-500">基準内</dt>
          <dd
            className={`font-mono text-sm tabular-nums ${
              within === null ? "" : within >= 0.9 ? "text-emerald-700 dark:text-emerald-400" : "text-red-600 dark:text-red-400"
            }`}
          >
            {pct(within)}
          </dd>
        </div>
      </dl>
    </div>
  );
}

export default function MetricsPanel({
  stats, elapsedSec, twoPass,
}: { stats: SessionStats; elapsedSec: number; twoPass: boolean }) {
  const rewriteRate = stats.cleanChars ? stats.rewriteEdits / stats.cleanChars : null;
  return (
    <section className="flex flex-col gap-4 rounded border border-zinc-200 p-3 dark:border-zinc-800">
      <div className="flex items-baseline justify-between">
        <h2 className="font-semibold">検証の数値</h2>
        <span className="font-mono text-xs tabular-nums text-zinc-500">
          経過 {Math.floor(elapsedSec / 60)}:{String(Math.floor(elapsedSec % 60)).padStart(2, "0")}
        </span>
      </div>

      <LatencyBlock label="速報の待ち時間" xs={stats.fastLatencies} limit={FAST_LIMIT_SEC} />
      {twoPass && (
        <>
          <LatencyBlock label="清書の待ち時間" xs={stats.cleanLatencies} limit={CLEAN_LIMIT_SEC} />
          <div className="flex flex-col gap-1">
            <h3 className="text-sm font-semibold">清書による書き換え</h3>
            <dl className="grid grid-cols-2 gap-2 text-center">
              <div className="rounded bg-zinc-50 px-1 py-1.5 dark:bg-zinc-900">
                <dt className="text-[11px] text-zinc-500">書き換わった清書</dt>
                <dd className="font-mono text-sm tabular-nums">
                  {stats.rewritten} / {stats.cleans} 件
                </dd>
              </div>
              <div className="rounded bg-zinc-50 px-1 py-1.5 dark:bg-zinc-900">
                <dt className="text-[11px] text-zinc-500">書き換えた文字</dt>
                <dd className="font-mono text-sm tabular-nums">
                  {stats.rewriteEdits} 字（{pct(rewriteRate)}）
                </dd>
              </div>
            </dl>
          </div>
        </>
      )}

      <p className="text-[11px] leading-relaxed text-zinc-500">
        待ち時間は、話し終わり（区切りの判定）から文字が出るまで。書き換えは速報と清書の違いの量で、正確さそのものではありません。
        正確さは比較モードで正解テキストと比べてください。
      </p>
    </section>
  );
}
