import LiveTranscriber from "./live-transcriber";

export default function Home() {
  return (
    <main className="mx-auto flex h-dvh w-full max-w-7xl flex-col gap-4 p-6">
      <h1 className="shrink-0 text-xl font-semibold">リアルタイム文字起こし（検証用）</h1>
      <LiveTranscriber />
    </main>
  );
}
