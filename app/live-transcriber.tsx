"use client";

import { useEffect, useRef, useState } from "react";

import { cer, normalizeForCer } from "@/lib/cer";
import { charDiff } from "@/lib/diff";
import { buildMinutes, minutesFileName, mmss, speakerLabel } from "@/lib/minutes";

import CompareView, { type CompareConfig, type CompareResult, type CompareState } from "./compare-view";
import MetricsPanel, { CLEAN_LIMIT_SEC, EMPTY_STATS, FAST_LIMIT_SEC, type SessionStats } from "./metrics-panel";

const WS_URL = process.env.NEXT_PUBLIC_ASR_WS_URL ?? "ws://127.0.0.1:8765/ws";

type Source = "mic" | "tab";

// 2 段構え：途中結果（partial）→ 速報（fast）→ 清書（clean）の順に置き換わる
type Stage = "partial" | "fast" | "clean";

type Utterance = {
  key: string; // 速報は "f<id>"、清書は "c<id>"（id は別々の連番）
  startSec?: number; // 音声上の開始時刻（途中結果では未定）
  text: string;
  stage: Stage;
  latencySec?: number;
  before?: string; // 清書のみ：置き換えた速報の文字（差分の表示用）
  speaker?: number; // 話者の番号（0 始まり）。会議中にその場で付けたもので、後から変わることがある
  speakers?: number[]; // 清書のみ：区間に入っている話者（話した順）。清書は話者の変わり目で分けないため
  relabeled?: boolean; // 会議後に、会議全体の音声で話者を付け直した
};

const MAX_SPEAKERS = 8;

// 会議後の話者の付け直しの状態
type Relabel =
  | { state: "running"; audioSec: number; truncated: boolean; phase?: "segment" | "embed"; done?: number; total?: number }
  | { state: "done"; audioSec: number; truncated: boolean; numSpeakers: number; elapsedSec: number }
  | { state: "error"; message: string };

type Models = { asr: string; embedding: string | null; llm: string | null; speaker?: string | null };

type Topic = {
  title: string;
  current: string;
  summary: string;
  keywords: string[];
  history: { atSec: number; current: string }[];
  atSec: number;
  utterances: number;
  latencyMs: number;
};

type Status = "idle" | "connecting" | "recording" | "stopping" | "error";

type ServerMessage =
  | { type: "ready"; models: Models; twoPass?: boolean; speakers?: boolean; relabel?: boolean }
  | { type: "vad"; speaking: boolean }
  | { type: "partial"; id: number; text: string }
  | { type: "final"; id: number; text: string; startSec: number; audioSec: number; latencySec: number }
  | { type: "speaker"; id: number; speaker: number }
  | {
      type: "clean"; id: number; replaces: number[]; text: string; startSec: number; audioSec: number;
      latencySec: number; speaker?: number | null; speakers?: number[];
    }
  | { type: "relabel_start"; audioSec: number; truncated: boolean }
  | { type: "relabel_progress"; phase: "segment" | "embed"; done: number; total: number }
  | {
      type: "relabel"; numSpeakers: number; elapsedSec: number;
      utterances: { id: string; speaker: number; speakers: number[] }[];
    }
  | { type: "relabel_error"; message: string }
  | ({ type: "topic" } & Topic)
  | { type: "label" } // 議題が空のときは届かない（議題関連度の判定は現在使っていない）
  | { type: "compare_start"; audioSec: number; truncated: boolean; realtime: string; configs: CompareConfig[] }
  | ({ type: "compare_result"; name: string; model: string } & CompareResult)
  | { type: "compare_done" }
  | { type: "error"; message: string };

type Audio = { ctx: AudioContext; stream: MediaStream };

// 2 段構えでは、速報は薄く表示し、清書に置き換わったら通常の濃さにする
const STAGE_CLASS: Record<Stage, string> = {
  partial: "text-zinc-400 italic",
  fast: "text-zinc-500 dark:text-zinc-400",
  clean: "",
};

const STAGE_BADGE: Record<Stage, { label: string; className: string }> = {
  partial: { label: "途中", className: "border border-dashed border-zinc-300 text-zinc-400 dark:border-zinc-700" },
  fast: { label: "速報", className: "border border-zinc-300 text-zinc-500 dark:border-zinc-700 dark:text-zinc-400" },
  clean: { label: "清書", className: "bg-zinc-800 text-white dark:bg-zinc-200 dark:text-black" },
};

// 話者ごとの色（9 人目以降は繰り返す）
const SPEAKER_CLASS = [
  "bg-sky-100 text-sky-800 dark:bg-sky-950 dark:text-sky-300",
  "bg-amber-100 text-amber-800 dark:bg-amber-950 dark:text-amber-300",
  "bg-emerald-100 text-emerald-800 dark:bg-emerald-950 dark:text-emerald-300",
  "bg-rose-100 text-rose-800 dark:bg-rose-950 dark:text-rose-300",
  "bg-violet-100 text-violet-800 dark:bg-violet-950 dark:text-violet-300",
  "bg-lime-100 text-lime-800 dark:bg-lime-950 dark:text-lime-300",
  "bg-orange-100 text-orange-800 dark:bg-orange-950 dark:text-orange-300",
  "bg-teal-100 text-teal-800 dark:bg-teal-950 dark:text-teal-300",
];

function SpeakerChips({
  speakers, relabeled, names,
}: { speakers: number[]; relabeled?: boolean; names: Record<number, string> }) {
  return (
    <span
      className="flex flex-wrap gap-0.5 justify-self-start"
      title={relabeled ? "会議後に、会議全体の音声で付け直した話者" : "会議中に声の特徴から付けた話者（目安。停止後に付け直します）"}
    >
      {speakers.map((k) => (
        <span
          key={k}
          className={`whitespace-nowrap rounded px-1 text-[11px] leading-5 ${SPEAKER_CLASS[k % SPEAKER_CLASS.length]}`}
        >
          {speakerLabel(k, names)}
        </span>
      ))}
    </span>
  );
}

// "mlx-community/whisper-large-v3-turbo" → "whisper-large-v3-turbo"（完全な名前は title で表示）
const shortName = (repo: string) => repo.split("/").pop() ?? repo;

/** 付け直しの進み具合。区切り（全体の約 3 割）→ 声の特徴（約 7 割）の 2 段で進む。 */
function relabelProgress(r: Extract<Relabel, { state: "running" }>): string {
  if (!r.phase || !r.total) return "";
  const f = r.done! / r.total;
  const pct = Math.round(100 * (r.phase === "segment" ? 0.3 * f : 0.3 + 0.7 * f));
  return `（${pct}%）`;
}

/** 速報 → 清書で変わった文字を示す。消えた文字は取り消し線、加わった文字は下線。 */
function DiffText({ before, after }: { before: string; after: string }) {
  const parts = charDiff(before, after);
  if (!parts) return <>{after}</>;
  return (
    <>
      {parts.map((p, i) =>
        p.op === "eq" ? (
          <span key={i}>{p.text}</span>
        ) : p.op === "ins" ? (
          <ins key={i} className="rounded-sm bg-emerald-100 no-underline dark:bg-emerald-900/60">{p.text}</ins>
        ) : (
          <del key={i} className="rounded-sm bg-red-100 text-red-700 dark:bg-red-950 dark:text-red-300">{p.text}</del>
        ),
      )}
    </>
  );
}

function UtteranceRow({
  u, twoPass, showDiff, speakers, names,
}: { u: Utterance; twoPass: boolean; showDiff: boolean; speakers: boolean; names: Record<number, string> }) {
  const badge = STAGE_BADGE[u.stage];
  const limit = u.stage === "clean" ? CLEAN_LIMIT_SEC : FAST_LIMIT_SEC;
  const slow = u.latencySec !== undefined && u.latencySec > limit;
  const changed = u.before !== undefined && u.before !== u.text;
  return (
    <li
      className={`grid ${speakers ? "grid-cols-[3rem_3.5rem_2.5rem_1fr_4.5rem]" : "grid-cols-[3rem_2.5rem_1fr_4.5rem]"} items-baseline gap-2 border-b border-zinc-100 py-1.5 last:border-0 dark:border-zinc-900`}
    >
      <span className="font-mono text-xs tabular-nums text-zinc-400">{u.startSec !== undefined ? mmss(u.startSec) : ""}</span>
      {speakers && (
        <SpeakerChips speakers={u.speakers ?? (u.speaker !== undefined ? [u.speaker] : [])} relabeled={u.relabeled} names={names} />
      )}
      {twoPass ? (
        <span className={`justify-self-start rounded px-1 text-[11px] leading-5 ${badge.className}`}>{badge.label}</span>
      ) : (
        <span />
      )}
      <span className={STAGE_CLASS[u.stage]}>
        {showDiff && changed ? <DiffText before={u.before!} after={u.text} /> : u.text}
      </span>
      <span
        className={`text-right font-mono text-xs tabular-nums ${slow ? "text-red-600 dark:text-red-400" : "text-zinc-400"}`}
        title={
          u.stage === "clean"
            ? `清書の区切りが決まってから結果が出るまで（基準 ${CLEAN_LIMIT_SEC} 秒）`
            : `話し終わりから速報が出るまで（基準 ${FAST_LIMIT_SEC} 秒）`
        }
      >
        {u.stage !== "partial" && u.latencySec !== undefined ? `${u.latencySec.toFixed(2)}s` : ""}
      </span>
    </li>
  );
}

/** 音声の取り込み。tab は Chrome / Edge のタブ共有（「タブの音声も共有」をオンにする必要がある）。 */
async function captureAudio(source: Source): Promise<MediaStream> {
  if (source === "mic") {
    return navigator.mediaDevices.getUserMedia({
      audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: true },
    });
  }
  // タブ共有は video を要求しないと使えないため、映像も受け取るが使わない。
  // 動画の音声を歪めないよう、マイク向けの雑音除去・音量の自動調整は切る。
  const stream = await navigator.mediaDevices.getDisplayMedia({
    video: true,
    audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false },
  });
  if (stream.getAudioTracks().length === 0) {
    stream.getTracks().forEach((t) => t.stop());
    throw new Error("タブの音声が共有されていません。共有するタブを選ぶ画面で「タブの音声も共有」をオンにしてください。");
  }
  return stream;
}

export default function LiveTranscriber() {
  const [status, setStatus] = useState<Status>("idle");
  const [source, setSource] = useState<Source | null>(null);
  const [speaking, setSpeaking] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [utterances, setUtterances] = useState<Utterance[]>([]);
  const [models, setModels] = useState<Models | null>(null);
  const [twoPass, setTwoPass] = useState(false);
  const [speakers, setSpeakers] = useState(false);
  const [numSpeakers, setNumSpeakers] = useState(""); // 参加者数（空欄なら推定）
  const [relabel, setRelabel] = useState<Relabel | null>(null);
  const [speakerNames, setSpeakerNames] = useState<Record<number, string>>({}); // 話者の番号 → 名前
  const [topic, setTopic] = useState<Topic | null>(null);
  const [compareMode, setCompareMode] = useState(false);
  const [compare, setCompare] = useState<CompareState | null>(null);
  const [view, setView] = useState<"transcript" | "compare">("transcript");
  const [stats, setStats] = useState<SessionStats>(EMPTY_STATS);
  const [showDiff, setShowDiff] = useState(true);
  const [startedAt, setStartedAt] = useState<number | null>(null);
  const [endedAt, setEndedAt] = useState<number | null>(null);
  const [now, setNow] = useState(0);

  // 清書の差分と書き換え量を出すため、確定した速報の文字を id ごとに控えておく（画面には出さない）
  const fastTextRef = useRef(new Map<number, string>());
  // 速報の話者は文字より先に届くことがあるので、id ごとに控えておく
  const fastSpeakerRef = useRef(new Map<number, number>());

  const wsRef = useRef<WebSocket | null>(null);
  const audioRef = useRef<Audio | null>(null);
  // 画面を離れたらマイク・タブ共有と接続を必ず閉じる（ref だけを使うので依存なし）
  useEffect(() => {
    const audio = audioRef;
    const ws = wsRef;
    return () => {
      audio.current?.stream.getTracks().forEach((t) => t.stop());
      void audio.current?.ctx.close();
      ws.current?.close();
    };
  }, []);

  function releaseAudio() {
    const a = audioRef.current;
    audioRef.current = null;
    a?.stream.getTracks().forEach((t) => t.stop());
    void a?.ctx.close();
  }

  // 経過時間の表示を 1 秒ごとに進める（録音中だけ）
  useEffect(() => {
    if (startedAt === null || endedAt !== null) return;
    const t = setInterval(() => setNow(Date.now()), 1000);
    return () => clearInterval(t);
  }, [startedAt, endedAt]);

  function teardown() {
    releaseAudio();
    wsRef.current?.close();
    wsRef.current = null;
  }

  /** 途中結果・速報を反映する（同じ発話は 1 行を上書き）。 */
  function upsertFast(id: number, text: string, stage: "partial" | "fast", startSec?: number, latencySec?: number) {
    const key = `f${id}`;
    setUtterances((prev) => {
      const i = prev.findIndex((u) => u.key === key);
      if (stage === "fast" && !text) return i === -1 ? prev : prev.filter((u) => u.key !== key);
      const next: Utterance = { key, text, stage, startSec, latencySec, speaker: fastSpeakerRef.current.get(id) };
      if (i === -1) return [...prev, next];
      if (prev[i].stage !== "partial") return prev; // 確定後に遅れて届いた途中結果は無視
      const copy = prev.slice();
      copy[i] = next;
      return copy;
    });
  }

  /** 清書で、対応する速報をまとめて置き換える。 */
  function applyClean(m: Extract<ServerMessage, { type: "clean" }>) {
    const before = m.replaces.map((id) => fastTextRef.current.get(id) ?? "").join("");
    m.replaces.forEach((id) => {
      fastTextRef.current.delete(id);
      fastSpeakerRef.current.delete(id);
    });
    if (m.text) {
      const chars = normalizeForCer(m.text).length;
      const edits = Math.round((cer(m.text, before) ?? 0) * chars);
      setStats((s) => ({
        ...s,
        cleanLatencies: [...s.cleanLatencies, m.latencySec],
        cleans: s.cleans + 1,
        rewritten: s.rewritten + (edits > 0 ? 1 : 0),
        rewriteEdits: s.rewriteEdits + edits,
        cleanChars: s.cleanChars + chars,
      }));
    }
    const replaced = new Set(m.replaces.map((id) => `f${id}`));
    setUtterances((prev) => {
      const first = prev.findIndex((u) => replaced.has(u.key));
      const rest = prev.filter((u) => !replaced.has(u.key));
      if (!m.text) return rest;
      const next: Utterance = {
        key: `c${m.id}`, text: m.text, stage: "clean", startSec: m.startSec, latencySec: m.latencySec,
        before: m.replaces.length ? before : undefined,
        speaker: m.speaker ?? undefined,
        speakers: m.speakers,
      };
      // 置き換えた速報の位置に入れる。対応する速報がなければ、開始時刻の順に入れる
      const at = first !== -1
        ? prev.slice(0, first).filter((u) => !replaced.has(u.key)).length
        : (() => {
            const j = rest.findIndex((u) => (u.startSec ?? Infinity) > m.startSec);
            return j === -1 ? rest.length : j;
          })();
      return [...rest.slice(0, at), next, ...rest.slice(at)];
    });
  }

  function onMessage(ev: MessageEvent<string>) {
    const m = JSON.parse(ev.data) as ServerMessage;
    switch (m.type) {
      case "ready":
        setModels(m.models);
        setTwoPass(m.twoPass === true);
        setSpeakers(m.speakers === true);
        setStatus("recording");
        setStartedAt(Date.now());
        setNow(Date.now());
        break;
      case "vad":
        setSpeaking(m.speaking);
        break;
      case "partial":
        upsertFast(m.id, m.text, "partial");
        break;
      case "final":
        if (m.text) {
          fastTextRef.current.set(m.id, m.text);
          setStats((s) => ({ ...s, fastLatencies: [...s.fastLatencies, m.latencySec] }));
        }
        upsertFast(m.id, m.text, "fast", m.startSec, m.latencySec);
        break;
      case "speaker": {
        fastSpeakerRef.current.set(m.id, m.speaker);
        const key = `f${m.id}`;
        setUtterances((prev) => prev.map((u) => (u.key === key ? { ...u, speaker: m.speaker } : u)));
        break;
      }
      case "clean":
        applyClean(m);
        break;
      case "relabel_start":
        setRelabel({ state: "running", audioSec: m.audioSec, truncated: m.truncated });
        break;
      case "relabel_progress":
        setRelabel((r) => (r?.state === "running" ? { ...r, phase: m.phase, done: m.done, total: m.total } : r));
        break;
      case "relabel": {
        const byKey = new Map(m.utterances.map((u) => [u.id, u]));
        setUtterances((prev) =>
          prev.map((u) => {
            const r = byKey.get(u.key);
            return r ? { ...u, speaker: r.speaker, speakers: r.speakers, relabeled: true } : u;
          }),
        );
        setRelabel((r) => ({
          state: "done", numSpeakers: m.numSpeakers, elapsedSec: m.elapsedSec,
          audioSec: r?.state === "running" ? r.audioSec : 0, truncated: r?.state === "running" && r.truncated,
        }));
        break;
      }
      case "relabel_error":
        setRelabel({ state: "error", message: m.message });
        break;
      case "topic":
        setTopic({
          title: m.title, current: m.current, summary: m.summary, keywords: m.keywords,
          history: m.history, atSec: m.atSec, utterances: m.utterances, latencyMs: m.latencyMs,
        });
        break;
      case "compare_start":
        setCompare({
          audioSec: m.audioSec, truncated: m.truncated, realtime: m.realtime, configs: m.configs,
          results: {}, done: false,
        });
        setView("compare");
        break;
      case "compare_result": {
        const r: CompareResult = m.error !== undefined
          ? { key: m.key, error: m.error }
          : { key: m.key, text: m.text, elapsedSec: m.elapsedSec };
        setCompare((c) => (c ? { ...c, results: { ...c.results, [m.key]: r } } : c));
        break;
      }
      case "compare_done":
        setCompare((c) => (c ? { ...c, done: true } : c));
        break;
      case "error":
        setError(m.message);
        setStatus("error");
        break;
    }
  }

  async function start(src: Source) {
    setError(null);
    setSource(src);
    setStatus("connecting");
    setUtterances([]);
    setTopic(null);
    setCompare(null);
    setRelabel(null);
    setSpeakerNames({});
    setView("transcript");
    setStats(EMPTY_STATS);
    setStartedAt(null);
    setEndedAt(null);
    fastTextRef.current.clear();
    fastSpeakerRef.current.clear();
    try {
      const stream = await captureAudio(src);
      const ctx = new AudioContext();
      audioRef.current = { ctx, stream };
      await ctx.audioWorklet.addModule("/audio-capture-worklet.js");

      const source = ctx.createMediaStreamSource(new MediaStream(stream.getAudioTracks()));
      const lowpass = new BiquadFilterNode(ctx, { type: "lowpass", frequency: 7000 });
      const capture = new AudioWorkletNode(ctx, "audio-capture");
      const mute = new GainNode(ctx, { gain: 0 }); // 処理を回し続けるため出力先につなぐ（音は出さない）
      source.connect(lowpass).connect(capture).connect(mute).connect(ctx.destination);

      // ブラウザ側の「共有を停止」やマイクの切断でも、正しく停止させる
      stream.getAudioTracks()[0].addEventListener("ended", () => stop());

      const ws = new WebSocket(WS_URL);
      ws.binaryType = "arraybuffer";
      wsRef.current = ws;
      const n = Number(numSpeakers);
      const given = numSpeakers !== "" && Number.isInteger(n) && n >= 1 && n <= MAX_SPEAKERS ? n : null;
      ws.onopen = () =>
        ws.send(JSON.stringify({ type: "config", agenda: "", compare: compareMode, numSpeakers: given }));
      ws.onmessage = onMessage;
      ws.onerror = () => {
        setError(`文字起こしワーカー（${WS_URL}）に接続できません。起動しているか確認してください。`);
        setStatus("error");
      };
      ws.onclose = () => {
        setEndedAt((t) => t ?? Date.now());
        teardown();
        setSpeaking(false);
        setStatus((s) => (s === "error" ? s : "idle"));
      };

      capture.port.onmessage = (e: MessageEvent<Float32Array>) => {
        if (ws.readyState === WebSocket.OPEN) ws.send(e.data.buffer);
      };
    } catch (e) {
      teardown();
      setError(e instanceof Error ? e.message : String(e));
      setStatus("error");
    }
  }

  function stop() {
    // 音声の取り込みは即座に止め、確定待ちの発話とまとめの最終更新を受け取ってから接続が閉じる
    releaseAudio();
    setEndedAt(Date.now());
    const ws = wsRef.current;
    if (ws?.readyState === WebSocket.OPEN) {
      setStatus("stopping");
      ws.send(JSON.stringify({ type: "stop" }));
    } else if (ws) {
      teardown();
    }
  }

  const running = status === "connecting" || status === "recording" || status === "stopping";
  const elapsedSec = startedAt === null ? 0 : Math.max(0, ((endedAt ?? now) - startedAt) / 1000);
  // 文字起こしに出てきた話者（番号順）
  const speakerIds = [...new Set(utterances.flatMap((u) => u.speakers ?? (u.speaker !== undefined ? [u.speaker] : [])))]
    .sort((a, b) => a - b);
  const exportable = !running && utterances.some((u) => u.stage !== "partial" && u.text);

  /** 議事録を Markdown で書き出す（ブラウザの中で作り、ダウンロードする。どこにも送らない）。 */
  function exportMinutes() {
    const md = buildMinutes({
      startedAt: startedAt === null ? null : new Date(startedAt),
      durationSec: elapsedSec,
      lines: utterances
        .filter((u) => u.stage !== "partial")
        .map((u) => ({
          startSec: u.startSec, text: u.text,
          speakers: u.speakers ?? (u.speaker !== undefined ? [u.speaker] : []),
        })),
      speakerNames,
      withSpeakers: speakers,
      topic,
      asrModel: models ? shortName(models.asr) : undefined,
    });
    const url = URL.createObjectURL(new Blob([md], { type: "text/markdown;charset=utf-8" }));
    const a = document.createElement("a");
    a.href = url;
    a.download = minutesFileName(startedAt === null ? null : new Date(startedAt));
    a.click();
    URL.revokeObjectURL(url);
  }

  return (
    <div className="flex min-h-0 flex-1 flex-col gap-3">
      {/* 操作部 */}
      <div className="flex shrink-0 flex-wrap items-center gap-3">
        {running ? (
          <button
            className="rounded bg-zinc-800 px-4 py-2 text-white disabled:opacity-50 dark:bg-zinc-200 dark:text-black"
            onClick={stop}
            disabled={status !== "recording"}
          >
            停止
          </button>
        ) : (
          <>
            <button className="rounded bg-red-600 px-4 py-2 text-white" onClick={() => start("tab")}>
              タブの音声を文字起こし
            </button>
            <button
              className="rounded border border-zinc-300 px-4 py-2 dark:border-zinc-700"
              onClick={() => start("mic")}
            >
              マイクで文字起こし
            </button>
            <label
              className="flex items-center gap-1 text-sm"
              title="停止後に話者を付け直すときに使います。空欄なら人数を推定します"
            >
              参加者数
              <input
                type="number"
                inputMode="numeric"
                min={1}
                max={MAX_SPEAKERS}
                step={1}
                placeholder="推定"
                className="w-16 rounded border border-zinc-300 px-1.5 py-1 dark:border-zinc-700 dark:bg-zinc-900"
                value={numSpeakers}
                onChange={(e) => setNumSpeakers(e.target.value)}
              />
            </label>
            <label
              className="flex items-center gap-1 text-sm"
              title="セッションの間だけ音声をメモリに保持し、停止後に時間をかけた文字起こしと並べて比べます（ディスクには保存しません。上限20分）"
            >
              <input type="checkbox" checked={compareMode} onChange={(e) => setCompareMode(e.target.checked)} />
              比較モード
            </label>
          </>
        )}
        <span className="flex items-center gap-2 text-sm text-zinc-600 dark:text-zinc-400">
          <span
            className={`inline-block size-2.5 rounded-full ${
              status === "recording" ? (speaking ? "bg-red-500" : "bg-green-500") : "bg-zinc-400"
            }`}
          />
          {status === "connecting" && (source === "tab" ? "共有するタブを選んでください…" : "接続中…")}
          {status === "recording" && `${source === "tab" ? "タブ音声" : "マイク"}：${speaking ? "発話を検出中" : "待機中"}`}
          {status === "stopping" &&
            (relabel?.state === "running"
              ? `話者を付け直し中…${relabelProgress(relabel)}`
              : compare && !compare.done
                ? `清書中…（${Object.keys(compare.results).length}/${compare.configs.length}）`
                : "確定待ち…")}
          {status === "recording" && compareMode && <span className="text-xs text-amber-700">比較モード：音声をメモリに保持中</span>}
          {status === "idle" && "停止中"}
          {status === "error" && "エラー"}
        </span>
        <span className="ml-auto flex flex-wrap gap-x-3 text-xs text-zinc-500">
          {models ? (
            <>
              <span title={models.asr}>文字起こし: {shortName(models.asr)}</span>
              <span>{twoPass ? "2段構え: オン" : "2段構え: オフ"}</span>
              <span title={models.llm ?? undefined}>LLM: {models.llm ? shortName(models.llm) : "なし"}</span>
              <span>話者の区別: {models.speaker ?? "なし"}</span>
            </>
          ) : (
            <span>モデル: 開始後に表示</span>
          )}
        </span>
      </div>

      {error && (
        <p className="shrink-0 rounded bg-red-50 p-2 text-sm text-red-700 dark:bg-red-950 dark:text-red-300">{error}</p>
      )}

      <div className="grid min-h-0 flex-1 gap-4 lg:grid-cols-[minmax(0,1fr)_20rem]">
        {/* 左：文字起こし（または比較結果） */}
        <div className="flex min-h-0 flex-col gap-2">
          <div className="flex shrink-0 flex-wrap items-center gap-2 text-sm">
            {compare ? (
              <div className="flex gap-1" role="tablist">
                {(["transcript", "compare"] as const).map((v) => (
                  <button
                    key={v}
                    role="tab"
                    aria-selected={view === v}
                    className={`rounded px-3 py-1 ${view === v ? "bg-zinc-800 text-white dark:bg-zinc-200 dark:text-black" : "border border-zinc-300 dark:border-zinc-700"}`}
                    onClick={() => setView(v)}
                  >
                    {v === "transcript" ? "文字起こし" : "比較結果"}
                  </button>
                ))}
              </div>
            ) : (
              <h2 className="font-semibold">文字起こし</h2>
            )}
            {view === "transcript" && (
              <button
                className="rounded border border-zinc-300 px-2 py-0.5 text-xs disabled:opacity-40 dark:border-zinc-700"
                onClick={exportMinutes}
                disabled={!exportable}
                title={running ? "停止すると書き出せます" : "日時・参加者・話題のまとめと発言を Markdown で保存します"}
              >
                議事録を書き出す（.md）
              </button>
            )}
            {view === "transcript" && twoPass && (
              <div className="ml-auto flex flex-wrap items-center gap-3 text-xs text-zinc-500">
                <span>
                  <span className="text-zinc-400">薄い文字</span>＝速報（数秒後に清書へ置き換え）
                </span>
                <label className="flex items-center gap-1">
                  <input type="checkbox" checked={showDiff} onChange={(e) => setShowDiff(e.target.checked)} />
                  清書で直した文字を表示（
                  <del className="rounded-sm bg-red-100 text-red-700 dark:bg-red-950 dark:text-red-300">消えた</del>
                  <ins className="rounded-sm bg-emerald-100 no-underline dark:bg-emerald-900/60">加わった</ins>）
                </label>
              </div>
            )}
          </div>

          {view === "transcript" && relabel && relabel.state !== "running" && (
            <p
              className={`shrink-0 rounded px-2 py-1 text-xs ${relabel.state === "error" ? "bg-red-50 text-red-700 dark:bg-red-950 dark:text-red-300" : "bg-zinc-100 text-zinc-600 dark:bg-zinc-900 dark:text-zinc-400"}`}
            >
              {relabel.state === "error"
                ? `話者の付け直しに失敗しました（会議中の話者のまま表示しています）：${relabel.message}`
                : `会議全体の音声で話者を付け直しました（${relabel.numSpeakers} 人・${relabel.elapsedSec.toFixed(0)} 秒）。` +
                  (relabel.truncated ? `最初の ${mmss(relabel.audioSec)} までが対象で、それ以降は会議中の話者のままです。` : "")}
            </p>
          )}

          {compare && view === "compare" ? (
            <CompareView state={compare} />
          ) : (
            /* 新しい発話を上に表示する（降順）。スクロールはこの一覧の中だけで起き、上部の操作部は常に見える */
            <ol className="min-h-0 flex-1 overflow-y-auto rounded border border-zinc-200 px-3 py-1 dark:border-zinc-800">
              {utterances.length === 0 && <li className="py-2 text-sm text-zinc-400">ここに文字起こしが表示されます</li>}
              {utterances.toReversed().map((u) => (
                <UtteranceRow
                  key={u.key} u={u} twoPass={twoPass} showDiff={showDiff} speakers={speakers} names={speakerNames}
                />
              ))}
            </ol>
          )}
        </div>

        {/* 右：検証の数値と、何について話しているか */}
        <aside className="flex min-h-0 flex-col gap-4 overflow-y-auto">
          {speakers && speakerIds.length > 0 && (
            <section className="flex flex-col gap-2 rounded border border-zinc-200 p-3 dark:border-zinc-800">
              <h2 className="font-semibold">参加者</h2>
              <p className="text-xs text-zinc-500">名前を入れると、文字起こしと書き出す議事録に反映されます。</p>
              <ul className="flex flex-col gap-1.5">
                {speakerIds.map((k) => (
                  <li key={k} className="flex items-center gap-2">
                    <span
                      className={`w-12 shrink-0 rounded px-1 text-center text-[11px] leading-5 ${SPEAKER_CLASS[k % SPEAKER_CLASS.length]}`}
                    >
                      話者{k + 1}
                    </span>
                    <input
                      type="text"
                      maxLength={30}
                      placeholder="名前"
                      aria-label={`話者${k + 1}の名前`}
                      className="min-w-0 flex-1 rounded border border-zinc-300 px-1.5 py-0.5 text-sm dark:border-zinc-700 dark:bg-zinc-900"
                      value={speakerNames[k] ?? ""}
                      onChange={(e) => setSpeakerNames((n) => ({ ...n, [k]: e.target.value }))}
                    />
                  </li>
                ))}
              </ul>
            </section>
          )}

          <MetricsPanel stats={stats} elapsedSec={elapsedSec} twoPass={twoPass || !models} />

          {/* 何について話しているか（LLM が一定量の発話ごとに更新する） */}
          <section className="flex flex-col gap-2 rounded border border-sky-200 bg-sky-50/50 p-3 dark:border-sky-900 dark:bg-sky-950/30">
            <div className="flex items-baseline gap-2">
              <h2 className="font-semibold">話題</h2>
              {topic && (
                <span
                  className="ml-auto shrink-0 text-xs text-zinc-500"
                  title={`${topic.utterances} 発話をもとに更新 / 更新にかかった時間 ${(topic.latencyMs / 1000).toFixed(1)}秒`}
                >
                  {mmss(topic.atSec)} 時点
                </span>
              )}
            </div>
            {topic ? (
              <>
                <p className="font-medium">{topic.title}</p>
                {topic.current && (
                  <p className="text-sm">
                    <span className="mr-1 text-xs text-zinc-500">いまの話題</span>
                    {topic.current}
                  </p>
                )}
                {topic.summary && <p className="text-sm text-zinc-700 dark:text-zinc-300">{topic.summary}</p>}
                {topic.keywords.length > 0 && (
                  <ul className="flex flex-wrap gap-1">
                    {topic.keywords.map((k) => (
                      <li key={k} className="rounded bg-white px-1.5 py-0.5 text-xs text-sky-800 dark:bg-zinc-900 dark:text-sky-300">
                        {k}
                      </li>
                    ))}
                  </ul>
                )}
                {topic.history.length > 1 && (
                  <ol className="flex flex-col gap-0.5 text-xs text-zinc-500">
                    <span>話題の流れ</span>
                    {topic.history.map((h, i) => (
                      <li key={`${h.atSec}-${i}`}>
                        <span className="mr-1 font-mono tabular-nums">{mmss(h.atSec)}</span>
                        {h.current}
                      </li>
                    ))}
                  </ol>
                )}
              </>
            ) : (
              <p className="text-sm text-zinc-500">
                {running ? "聞き取った内容がたまると表示します…" : "何について話しているかをここに表示します"}
              </p>
            )}
          </section>

          <p className="text-[11px] leading-relaxed text-zinc-500">
            音声は保存されません（すべてローカルで処理）。タブの音声は Chrome / Edge で、共有時に「タブの音声も共有」をオンにしてください。
          </p>
        </aside>
      </div>
    </div>
  );
}
