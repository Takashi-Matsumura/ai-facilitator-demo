"use client";

import { useEffect, useRef, useState } from "react";

import CompareView, { type CompareConfig, type CompareResult, type CompareState } from "./compare-view";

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
};

type Models = { asr: string; embedding: string | null; llm: string | null };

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
  | { type: "ready"; models: Models; twoPass?: boolean }
  | { type: "vad"; speaking: boolean }
  | { type: "partial"; id: number; text: string }
  | { type: "final"; id: number; text: string; startSec: number; audioSec: number; latencySec: number }
  | { type: "clean"; id: number; replaces: number[]; text: string; startSec: number; audioSec: number; latencySec: number }
  | ({ type: "topic" } & Topic)
  | { type: "label" } // 議題が空のときは届かない（議題関連度の判定は現在使っていない）
  | { type: "compare_start"; audioSec: number; truncated: boolean; realtime: string; configs: CompareConfig[] }
  | ({ type: "compare_result"; name: string; model: string } & CompareResult)
  | { type: "compare_done" }
  | { type: "error"; message: string };

type Audio = { ctx: AudioContext; stream: MediaStream };

// "mlx-community/whisper-large-v3-turbo" → "whisper-large-v3-turbo"（完全な名前は title で表示）
// 2 段構えでは、速報は薄く表示し、清書に置き換わったら通常の濃さにする
const STAGE_CLASS: Record<Stage, string> = {
  partial: "text-zinc-400 italic",
  fast: "text-zinc-500 dark:text-zinc-400",
  clean: "",
};

const shortName = (repo: string) => repo.split("/").pop() ?? repo;

const mmss = (sec: number) => {
  const s = Math.max(0, Math.floor(sec));
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
};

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
  const [topic, setTopic] = useState<Topic | null>(null);
  const [compareMode, setCompareMode] = useState(false);
  const [compare, setCompare] = useState<CompareState | null>(null);
  const [view, setView] = useState<"transcript" | "compare">("transcript");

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
      const next: Utterance = { key, text, stage, startSec, latencySec };
      if (i === -1) return [...prev, next];
      if (prev[i].stage !== "partial") return prev; // 確定後に遅れて届いた途中結果は無視
      const copy = prev.slice();
      copy[i] = next;
      return copy;
    });
  }

  /** 清書で、対応する速報をまとめて置き換える。 */
  function applyClean(m: Extract<ServerMessage, { type: "clean" }>) {
    const replaced = new Set(m.replaces.map((id) => `f${id}`));
    setUtterances((prev) => {
      const first = prev.findIndex((u) => replaced.has(u.key));
      const rest = prev.filter((u) => !replaced.has(u.key));
      if (!m.text) return rest;
      const next: Utterance = { key: `c${m.id}`, text: m.text, stage: "clean", startSec: m.startSec, latencySec: m.latencySec };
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
        setStatus("recording");
        break;
      case "vad":
        setSpeaking(m.speaking);
        break;
      case "partial":
        upsertFast(m.id, m.text, "partial");
        break;
      case "final":
        upsertFast(m.id, m.text, "fast", m.startSec, m.latencySec);
        break;
      case "clean":
        applyClean(m);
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
    setView("transcript");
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
      ws.onopen = () => ws.send(JSON.stringify({ type: "config", agenda: "", compare: compareMode }));
      ws.onmessage = onMessage;
      ws.onerror = () => {
        setError(`文字起こしワーカー（${WS_URL}）に接続できません。起動しているか確認してください。`);
        setStatus("error");
      };
      ws.onclose = () => {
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
    const ws = wsRef.current;
    if (ws?.readyState === WebSocket.OPEN) {
      setStatus("stopping");
      ws.send(JSON.stringify({ type: "stop" }));
    } else if (ws) {
      teardown();
    }
  }

  const running = status === "connecting" || status === "recording" || status === "stopping";

  return (
    <div className="flex min-h-0 flex-1 flex-col gap-4">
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
              title="セッションの間だけ音声をメモリに保持し、停止後に時間をかけた文字起こしと並べて比べます（ディスクには保存しません。上限20分）"
            >
              <input type="checkbox" checked={compareMode} onChange={(e) => setCompareMode(e.target.checked)} />
              比較モード（検証用）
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
            (compare && !compare.done
              ? `清書中…（${Object.keys(compare.results).length}/${compare.configs.length}）`
              : "確定待ち…")}
          {status === "recording" && compareMode && <span className="text-xs text-amber-700">比較モード：音声をメモリに保持中</span>}
          {status === "idle" && "停止中"}
          {status === "error" && "エラー"}
        </span>
      </div>

      <div className="flex shrink-0 flex-wrap items-center gap-x-4 gap-y-1 text-xs text-zinc-500">
        <span>
          {twoPass && "薄い文字は速報で、数秒後に清書（区切り直して起こし直した結果）に置き換わります。"}
          音声は保存されません（すべてローカルで処理）。タブの音声は Chrome / Edge で、共有時に「タブの音声も共有」をオンにしてください。
        </span>
        <span className="ml-auto flex flex-wrap gap-x-3">
          {models ? (
            <>
              <span title={models.llm ?? undefined}>LLM: {models.llm ? shortName(models.llm) : "なし"}</span>
              <span title={models.asr}>文字起こし: {shortName(models.asr)}</span>
            </>
          ) : (
            <span>モデル: 開始後に表示</span>
          )}
        </span>
      </div>

      {error && (
        <p className="shrink-0 rounded bg-red-50 p-2 text-sm text-red-700 dark:bg-red-950 dark:text-red-300">{error}</p>
      )}

      {/* 何について話しているか（常に表示。LLM が一定量の発話ごとに更新する） */}
      <section className="flex max-h-[40%] shrink-0 flex-col gap-2 overflow-y-auto rounded border border-sky-200 bg-sky-50/50 p-3 dark:border-sky-900 dark:bg-sky-950/30">
        {topic ? (
          <>
            <div className="flex items-baseline gap-2">
              <h2 className="text-lg font-semibold">{topic.title}</h2>
              <span
                className="ml-auto shrink-0 text-xs text-zinc-500"
                title={`${topic.utterances} 発話をもとに更新 / 更新にかかった時間 ${(topic.latencyMs / 1000).toFixed(1)}秒`}
              >
                {mmss(topic.atSec)} 時点
              </span>
            </div>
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
              <ol className="flex flex-wrap items-center gap-x-1 text-xs text-zinc-500">
                <span className="mr-1">話題の流れ</span>
                {topic.history.map((h, i) => (
                  <li key={`${h.atSec}-${i}`} className="flex items-center gap-1">
                    {i > 0 && <span aria-hidden>→</span>}
                    <span>
                      {mmss(h.atSec)} {h.current}
                    </span>
                  </li>
                ))}
              </ol>
            )}
          </>
        ) : (
          <p className="text-sm text-zinc-500">
            {running ? "聞き取った内容がたまると、何について話しているかをここに表示します…" : "何について話しているかをここに表示します"}
          </p>
        )}
      </section>

      {compare && (
        <div className="flex shrink-0 gap-1 text-sm" role="tablist">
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
      )}

      {compare && view === "compare" ? (
        <CompareView state={compare} />
      ) : (
      /* 新しい発話を上に表示する（降順）。スクロールはこの一覧の中だけで起き、上部の操作部は常に見える */
      <ol className="flex min-h-0 flex-1 flex-col gap-2 overflow-y-auto rounded border border-zinc-200 p-3 dark:border-zinc-800">
        {utterances.length === 0 && <li className="text-sm text-zinc-400">ここに文字起こしが表示されます</li>}
        {utterances.toReversed().map((u) => (
          <li key={u.key} className={STAGE_CLASS[u.stage]}>
            {u.text}
            {u.stage !== "partial" && u.latencySec !== undefined && (
              <span
                className="ml-2 text-xs text-zinc-400"
                title={u.stage === "clean" ? "清書の区切りが決まってから結果が出るまで" : "文字起こしにかかった時間"}
              >
                {twoPass && (u.stage === "clean" ? "清書 " : "速報 ")}
                {u.latencySec.toFixed(2)}s
              </span>
            )}
          </li>
        ))}
      </ol>
      )}
    </div>
  );
}
