"use client";

import { useEffect, useRef, useState } from "react";

const WS_URL = process.env.NEXT_PUBLIC_ASR_WS_URL ?? "ws://127.0.0.1:8765/ws";

type Source = "mic" | "tab";

type Utterance = {
  id: number;
  text: string;
  final: boolean;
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
  | { type: "ready"; models: Models }
  | { type: "vad"; speaking: boolean }
  | { type: "partial"; id: number; text: string }
  | { type: "final"; id: number; text: string; audioSec: number; latencySec: number }
  | ({ type: "topic" } & Topic)
  | { type: "label" } // 議題が空のときは届かない（議題関連度の判定は現在使っていない）
  | { type: "error"; message: string };

type Audio = { ctx: AudioContext; stream: MediaStream };

// "mlx-community/whisper-large-v3-turbo" → "whisper-large-v3-turbo"（完全な名前は title で表示）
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
  const [topic, setTopic] = useState<Topic | null>(null);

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

  function upsert(id: number, text: string, final: boolean, latencySec?: number) {
    setUtterances((prev) => {
      const i = prev.findIndex((u) => u.id === id);
      if (final && !text) return i === -1 ? prev : prev.filter((u) => u.id !== id);
      const next: Utterance = { id, text, final, latencySec };
      if (i === -1) return [...prev, next];
      if (prev[i].final) return prev; // 確定後に遅れて届いた途中結果は無視
      const copy = prev.slice();
      copy[i] = next;
      return copy;
    });
  }

  function onMessage(ev: MessageEvent<string>) {
    const m = JSON.parse(ev.data) as ServerMessage;
    switch (m.type) {
      case "ready":
        setModels(m.models);
        setStatus("recording");
        break;
      case "vad":
        setSpeaking(m.speaking);
        break;
      case "partial":
        upsert(m.id, m.text, false);
        break;
      case "final":
        upsert(m.id, m.text, true, m.latencySec);
        break;
      case "topic":
        setTopic({
          title: m.title, current: m.current, summary: m.summary, keywords: m.keywords,
          history: m.history, atSec: m.atSec, utterances: m.utterances, latencyMs: m.latencyMs,
        });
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
      ws.onopen = () => ws.send(JSON.stringify({ type: "config", agenda: "" }));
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
          {status === "stopping" && "確定待ち…"}
          {status === "idle" && "停止中"}
          {status === "error" && "エラー"}
        </span>
      </div>

      <div className="flex shrink-0 flex-wrap items-center gap-x-4 gap-y-1 text-xs text-zinc-500">
        <span>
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

      {/* 新しい発話を上に表示する（降順）。スクロールはこの一覧の中だけで起き、上部の操作部は常に見える */}
      <ol className="flex min-h-0 flex-1 flex-col gap-2 overflow-y-auto rounded border border-zinc-200 p-3 dark:border-zinc-800">
        {utterances.length === 0 && <li className="text-sm text-zinc-400">ここに文字起こしが表示されます</li>}
        {utterances.toReversed().map((u) => (
          <li key={u.id} className={u.final ? "" : "text-zinc-400 italic"}>
            {u.text}
            {u.final && u.latencySec !== undefined && (
              <span className="ml-2 text-xs text-zinc-400">{u.latencySec.toFixed(2)}s</span>
            )}
          </li>
        ))}
      </ol>
    </div>
  );
}
