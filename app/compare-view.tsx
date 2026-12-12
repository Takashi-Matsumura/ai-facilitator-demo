"use client";

import { useMemo, useState } from "react";

import { cer, normalizeForCer } from "@/lib/cer";

export type CompareConfig = { key: string; name: string; model: string };

export type CompareResult =
  | { key: string; text: string; elapsedSec: number; error?: undefined }
  | { key: string; error: string; text?: undefined; elapsedSec?: undefined };

export type CompareState = {
  audioSec: number;
  truncated: boolean;
  realtime: string;
  configs: CompareConfig[];
  results: Record<string, CompareResult>;
  done: boolean;
};

type Column = {
  key: string;
  name: string;
  model?: string;
  text?: string;
  elapsedSec?: number;
  error?: string;
  pending?: boolean;
};

const pct = (v: number | null) => (v === null ? "-" : `${(v * 100).toFixed(1)}%`);

function buildColumns(state: CompareState): Column[] {
  return [
    { key: "realtime", name: "リアルタイム（今の方式）", text: state.realtime },
    ...state.configs.map((c) => {
      const r = state.results[c.key];
      return {
        key: c.key, name: c.name, model: c.model, text: r?.text, elapsedSec: r?.elapsedSec,
        error: r?.error, pending: !r,
      };
    }),
  ];
}

export default function CompareView({ state }: { state: CompareState }) {
  const [reference, setReference] = useState("");

  const columns = buildColumns(state);

  // 計算は重くなりうるので、テキストが変わったときだけやり直す
  const metrics = useMemo(() => {
    const out: Record<string, { chars: number; diff: number | null; err: number | null }> = {};
    for (const c of buildColumns(state)) {
      if (c.text === undefined) continue;
      out[c.key] = {
        chars: normalizeForCer(c.text).length,
        // 清書との相違率：リアルタイムの結果がどれだけ書き換わったか（正解との差ではない）
        diff: c.key === "realtime" ? null : cer(c.text, state.realtime),
        err: reference.trim() ? cer(reference, c.text) : null,
      };
    }
    return out;
  }, [state, reference]);

  return (
    <div className="flex min-h-0 flex-1 flex-col gap-3">
      <p className="shrink-0 text-xs text-zinc-500">
        比べた音声: {Math.round(state.audioSec)} 秒
        {state.truncated && "（上限の20分で打ち切り。リアルタイム側もその時刻までの発話で比較）"}。
        保持していた音声は比較が終わると破棄されます。
        「リアルタイムとの相違率」は清書でどれだけ書き換わったかで、正確さそのものではありません。
        正確さは、下に正解テキストを貼ると「正解との誤り率」で比べられます。
      </p>

      <div className="grid min-h-0 flex-1 gap-3" style={{ gridTemplateColumns: `repeat(${columns.length}, minmax(0, 1fr))` }}>
        {columns.map((c) => {
          const m = metrics[c.key];
          return (
            <section key={c.key} className="flex min-h-0 flex-col gap-1 rounded border border-zinc-200 p-2 dark:border-zinc-800">
              <h3 className="text-sm font-semibold">{c.name}</h3>
              <dl className="grid grid-cols-[auto_1fr] gap-x-2 text-xs text-zinc-600 dark:text-zinc-400">
                {c.model && (
                  <>
                    <dt>モデル</dt>
                    <dd className="truncate" title={c.model}>{c.model.split("/").pop()}</dd>
                  </>
                )}
                {c.elapsedSec !== undefined && (
                  <>
                    <dt>処理時間</dt>
                    <dd>
                      {c.elapsedSec} 秒（音声の {(c.elapsedSec / Math.max(state.audioSec, 1)).toFixed(2)} 倍）
                    </dd>
                  </>
                )}
                {m && (
                  <>
                    <dt>文字数</dt>
                    <dd>{m.chars}</dd>
                    {c.key !== "realtime" && (
                      <>
                        <dt>リアルタイムとの相違率</dt>
                        <dd>{pct(m.diff)}</dd>
                      </>
                    )}
                    {m.err !== null && (
                      <>
                        <dt>正解との誤り率</dt>
                        <dd className="font-semibold text-zinc-900 dark:text-zinc-100">{pct(m.err)}</dd>
                      </>
                    )}
                  </>
                )}
              </dl>
              <div className="min-h-0 flex-1 overflow-y-auto whitespace-pre-wrap rounded bg-zinc-50 p-2 text-sm dark:bg-zinc-900">
                {c.pending
                  ? state.done ? "（結果なし）" : "清書中…"
                  : c.error
                    ? <span className="text-red-600">失敗しました: {c.error}</span>
                    : c.text || <span className="text-zinc-400">（文字起こしなし）</span>}
              </div>
            </section>
          );
        })}
      </div>

      <label className="flex shrink-0 flex-col gap-1 text-sm">
        <span>
          正解テキスト（任意）：動画の<strong>手動で付けられた字幕</strong>などを貼り付け。YouTube の自動字幕は音声認識の結果なので正解には使えません。
          比べる範囲（再生した区間）を揃えてください。
        </span>
        <textarea
          className="h-20 rounded border border-zinc-300 p-2 dark:border-zinc-700 dark:bg-zinc-900"
          value={reference}
          onChange={(e) => setReference(e.target.value)}
          placeholder="正解テキストを貼り付けると、各方式の誤り率を表示します"
        />
      </label>
    </div>
  );
}
