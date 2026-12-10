"use client";

import { useEffect, useRef, useState } from "react";

const WS_URL = process.env.NEXT_PUBLIC_ASR_WS_URL ?? "ws://127.0.0.1:8765/ws";

type Label = {
  label: "topic" | "chat" | "progress" | "backchannel";
  kind: "内容" | "決定" | "ToDo" | "質問" | null;
  agenda: number | null;
  score: number | null;
  stage: "A" | "B" | "C";
  latencyMs: number;
};

type Models = { asr: string; embedding: string | null; llm: string | null };

// "mlx-community/whisper-large-v3-turbo" → "whisper-large-v3-turbo"（完全な名前は title で表示）
const shortName = (repo: string) => repo.split("/").pop() ?? repo;

type Utterance = {
  id: number;
  text: string;
  final: boolean;
  latencySec?: number;
  label?: Label;
};

type Status = "idle" | "connecting" | "recording" | "stopping" | "error";

type ServerMessage =
  | { type: "ready"; agenda: string[]; relevance: boolean; models: Models }
  | { type: "vad"; speaking: boolean }
  | { type: "partial"; id: number; text: string }
  | { type: "final"; id: number; text: string; audioSec: number; latencySec: number }
  | ({ type: "label"; id: number } & Label)
  | { type: "error"; message: string };

// 議題に関係しない発話（薄く表示し、まとめて隠せる）
const isNoise = (l?: Label) => l?.label === "chat" || l?.label === "backchannel";

function chip(l: Label): { text: string; className: string } {
  switch (l.label) {
    case "chat":
      return { text: "雑談", className: "bg-zinc-100 text-zinc-500 dark:bg-zinc-800" };
    case "backchannel":
      return { text: "相づち", className: "bg-zinc-100 text-zinc-500 dark:bg-zinc-800" };
    case "progress":
      return { text: "進行", className: "bg-violet-100 text-violet-700 dark:bg-violet-950 dark:text-violet-300" };
    case "topic":
      switch (l.kind) {
        case "決定":
          return { text: "決定", className: "bg-green-100 text-green-800 dark:bg-green-950 dark:text-green-300" };
        case "ToDo":
          return { text: "ToDo", className: "bg-blue-100 text-blue-800 dark:bg-blue-950 dark:text-blue-300" };
        case "質問":
          return { text: "質問", className: "bg-amber-100 text-amber-800 dark:bg-amber-950 dark:text-amber-300" };
        default:
          return { text: "議題", className: "bg-sky-50 text-sky-800 dark:bg-sky-950 dark:text-sky-300" };
      }
  }
}

type Audio = { ctx: AudioContext; stream: MediaStream };

export default function LiveTranscriber() {
  const [agenda, setAgenda] = useState("");
  const [status, setStatus] = useState<Status>("idle");
  const [speaking, setSpeaking] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [utterances, setUtterances] = useState<Utterance[]>([]);
  const [agendaItems, setAgendaItems] = useState<string[]>([]);
  const [relevance, setRelevance] = useState<boolean | null>(null);
  const [hideNoise, setHideNoise] = useState(false);
  const [models, setModels] = useState<Models | null>(null);

  const wsRef = useRef<WebSocket | null>(null);
  const audioRef = useRef<Audio | null>(null);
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
        setAgendaItems(m.agenda);
        setRelevance(m.relevance);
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
      case "label": {
        const label: Label = {
          label: m.label, kind: m.kind, agenda: m.agenda, score: m.score, stage: m.stage, latencyMs: m.latencyMs,
        };
        setUtterances((prev) => prev.map((u) => (u.id === m.id ? { ...u, label } : u)));
        break;
      }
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
    <div className="flex min-h-0 flex-1 flex-col gap-4">
      <label className="flex shrink-0 flex-col gap-1 text-sm">
        <span className="font-medium">
          議題（1行に1つ。文字起こしのヒントと、議題に関係する発話かの判定に使います）
        </span>
        <textarea
          className="min-h-20 rounded border border-zinc-300 p-2 dark:border-zinc-700 dark:bg-zinc-900"
          value={agenda}
          onChange={(e) => setAgenda(e.target.value)}
          disabled={running}
          maxLength={1000}
          placeholder={"例：\n勉強会のテーマ\n会場と日程\n講師の選定"}
        />
      </label>

      <div className="flex shrink-0 items-center gap-3">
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
        <label className="ml-auto flex items-center gap-1 text-sm">
          <input type="checkbox" checked={hideNoise} onChange={(e) => setHideNoise(e.target.checked)} />
          雑談・相づちを隠す
        </label>
      </div>

      <div className="flex shrink-0 flex-wrap items-center gap-x-4 gap-y-1 text-xs text-zinc-500">
        <span>
          音声は保存されません（すべてローカルで処理）。
          {relevance === false && " 議題が未入力のため、議題に関係するかの判定は行っていません。"}
        </span>
        <span className="ml-auto flex flex-wrap gap-x-3">
          {models ? (
            <>
              <span title={models.llm ?? undefined}>LLM: {models.llm ? shortName(models.llm) : "なし（判定無効）"}</span>
              <span title={models.asr}>文字起こし: {shortName(models.asr)}</span>
              {models.embedding && <span title={models.embedding}>埋め込み: {shortName(models.embedding)}</span>}
            </>
          ) : (
            <span>モデル: 開始後に表示</span>
          )}
        </span>
      </div>

      {error && <p className="shrink-0 rounded bg-red-50 p-2 text-sm text-red-700 dark:bg-red-950 dark:text-red-300">{error}</p>}

      {/* 新しい発話を上に表示する（降順）。スクロールはこの一覧の中だけで起き、上部の操作部は常に見える */}
      <ol className="flex min-h-0 flex-1 flex-col gap-2 overflow-y-auto rounded border border-zinc-200 p-3 dark:border-zinc-800">
        {utterances.length === 0 && <li className="text-sm text-zinc-400">ここに文字起こしが表示されます</li>}
        {utterances
          .filter((u) => !(hideNoise && isNoise(u.label)))
          .toReversed()
          .map((u) => {
            const c = u.label && chip(u.label);
            const agendaName = u.label?.agenda != null ? agendaItems[u.label.agenda] : undefined;
            return (
              <li
                key={u.id}
                className={`flex items-baseline gap-2 ${!u.final ? "text-zinc-400 italic" : isNoise(u.label) ? "text-zinc-400" : ""}`}
              >
                <span
                  className={`w-12 shrink-0 rounded px-1.5 py-0.5 text-center text-xs not-italic ${c ? c.className : "text-zinc-300"}`}
                  title={u.label ? `段階 ${u.label.stage} / 類似度 ${u.label.score ?? "-"} / ${u.label.latencyMs}ms` : undefined}
                >
                  {c ? c.text : u.final && relevance ? "判定中" : ""}
                </span>
                <span className="flex-1">
                  {u.text}
                  {agendaName && <span className="ml-2 text-xs text-sky-700 dark:text-sky-400">#{agendaName}</span>}
                  {u.final && u.latencySec !== undefined && (
                    <span className="ml-2 text-xs text-zinc-400">{u.latencySec.toFixed(2)}s</span>
                  )}
                </span>
              </li>
            );
          })}
      </ol>
    </div>
  );
}
