"use client";

import { useEffect, useRef, useState } from "react";

const WS_URL = process.env.NEXT_PUBLIC_ASR_WS_URL ?? "ws://127.0.0.1:8765/ws";

type Utterance = {
  id: number;
  text: string;
  final: boolean;
  latencySec?: number;
};

type Status = "idle" | "connecting" | "recording" | "stopping" | "error";

type ServerMessage =
  | { type: "ready" }
  | { type: "vad"; speaking: boolean }
  | { type: "partial"; id: number; text: string }
  | { type: "final"; id: number; text: string; audioSec: number; latencySec: number }
  | { type: "error"; message: string };

type Audio = { ctx: AudioContext; stream: MediaStream };

export default function LiveTranscriber() {
  const [agenda, setAgenda] = useState("");
  const [status, setStatus] = useState<Status>("idle");
  const [speaking, setSpeaking] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [utterances, setUtterances] = useState<Utterance[]>([]);

  const wsRef = useRef<WebSocket | null>(null);
  const audioRef = useRef<Audio | null>(null);
  const bottomRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ block: "end" });
  }, [utterances]);

  // 画面を離れたらマイクと接続を必ず閉じる
  useEffect(() => () => teardown(), []);

  function teardown() {
    const a = audioRef.current;
    audioRef.current = null;
    a?.stream.getTracks().forEach((t) => t.stop());
    void a?.ctx.close();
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
      case "error":
        setError(m.message);
        setStatus("error");
        break;
    }
  }

  async function start() {
    setError(null);
    setStatus("connecting");
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: true },
      });
      const ctx = new AudioContext();
      audioRef.current = { ctx, stream };
      await ctx.audioWorklet.addModule("/audio-capture-worklet.js");

      const source = ctx.createMediaStreamSource(stream);
      const lowpass = new BiquadFilterNode(ctx, { type: "lowpass", frequency: 7000 });
      const capture = new AudioWorkletNode(ctx, "audio-capture");
      const mute = new GainNode(ctx, { gain: 0 }); // 処理を回し続けるため出力先につなぐ（音は出さない）
      source.connect(lowpass).connect(capture).connect(mute).connect(ctx.destination);

      const ws = new WebSocket(WS_URL);
      ws.binaryType = "arraybuffer";
      wsRef.current = ws;
      ws.onopen = () => ws.send(JSON.stringify({ type: "config", agenda }));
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
    setStatus("stopping");
    // マイクは即座に止め、サーバ側で確定待ちの発話を受け取ってから接続が閉じる
    const a = audioRef.current;
    audioRef.current = null;
    a?.stream.getTracks().forEach((t) => t.stop());
    void a?.ctx.close();
    const ws = wsRef.current;
    if (ws?.readyState === WebSocket.OPEN) ws.send(JSON.stringify({ type: "stop" }));
    else teardown();
  }

  const running = status === "connecting" || status === "recording" || status === "stopping";

  return (
    <div className="flex flex-1 flex-col gap-4">
      <label className="flex flex-col gap-1 text-sm">
        <span className="font-medium">議題（文字起こしのヒントとして使います）</span>
        <textarea
          className="min-h-20 rounded border border-zinc-300 p-2 dark:border-zinc-700 dark:bg-zinc-900"
          value={agenda}
          onChange={(e) => setAgenda(e.target.value)}
          disabled={running}
          maxLength={1000}
          placeholder="例：来月の社内勉強会の企画。テーマ、会場、講師、参加者への案内"
        />
      </label>

      <div className="flex items-center gap-3">
        {running ? (
          <button
            className="rounded bg-zinc-800 px-4 py-2 text-white disabled:opacity-50 dark:bg-zinc-200 dark:text-black"
            onClick={stop}
            disabled={status !== "recording"}
          >
            停止
          </button>
        ) : (
          <button className="rounded bg-red-600 px-4 py-2 text-white" onClick={start}>
            文字起こし開始
          </button>
        )}
        <span className="flex items-center gap-2 text-sm text-zinc-600 dark:text-zinc-400">
          <span
            className={`inline-block size-2.5 rounded-full ${
              status === "recording" ? (speaking ? "bg-red-500" : "bg-green-500") : "bg-zinc-400"
            }`}
          />
          {status === "connecting" && "接続中…"}
          {status === "recording" && (speaking ? "発話を検出中" : "待機中")}
          {status === "stopping" && "確定待ち…"}
          {status === "idle" && "停止中"}
          {status === "error" && "エラー"}
        </span>
        <span className="ml-auto text-xs text-zinc-500">音声は保存されません（ローカルで処理）</span>
      </div>

      {error && <p className="rounded bg-red-50 p-2 text-sm text-red-700 dark:bg-red-950 dark:text-red-300">{error}</p>}

      <ol className="flex flex-1 flex-col gap-2 overflow-y-auto rounded border border-zinc-200 p-3 dark:border-zinc-800">
        {utterances.length === 0 && <li className="text-sm text-zinc-400">ここに文字起こしが表示されます</li>}
        {utterances.map((u) => (
          <li key={u.id} className={u.final ? "" : "text-zinc-400 italic"}>
            {u.text}
            {u.final && u.latencySec !== undefined && (
              <span className="ml-2 text-xs text-zinc-400">{u.latencySec.toFixed(2)}s</span>
            )}
          </li>
        ))}
        <div ref={bottomRef} />
      </ol>
    </div>
  );
}
