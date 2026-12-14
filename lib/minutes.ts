/** 文字起こしから議事録（Markdown）を組み立てる。 */

export type MinutesLine = {
  startSec?: number;
  text: string;
  speakers: number[]; // 話した順。空なら話者が分からない
};

export type MinutesTopic = {
  title: string;
  summary: string;
  keywords: string[];
  history: { atSec: number; current: string }[];
};

export type MinutesInput = {
  startedAt: Date | null;
  durationSec: number;
  lines: MinutesLine[];
  speakerNames: Record<number, string>;
  withSpeakers: boolean; // 話者の区別が有効だったか
  topic: MinutesTopic | null;
  asrModel?: string;
};

export const mmss = (sec: number) => {
  const s = Math.max(0, Math.floor(sec));
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  const ss = String(s % 60).padStart(2, "0");
  return h ? `${h}:${String(m).padStart(2, "0")}:${ss}` : `${m}:${ss}`;
};

/** 話者の表示名。名前が入っていなければ「話者 N」。 */
export const speakerLabel = (k: number, names: Record<number, string>) => names[k]?.trim() || `話者${k + 1}`;

/** 文字起こしや名前に含まれる Markdown の記号を、そのまま表示されるようにする。 */
export const escapeMd = (s: string) => s.replace(/[\\`*_[\]<>#|~]/g, (c) => `\\${c}`);

const pad = (n: number) => String(n).padStart(2, "0");
const ymd = (d: Date) => `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())}`;
const hm = (d: Date) => `${pad(d.getHours())}:${pad(d.getMinutes())}`;

/** 書き出すファイルの名前（例：議事録-20261215-1030.md）。 */
export function minutesFileName(startedAt: Date | null): string {
  const d = startedAt ?? new Date();
  return `議事録-${d.getFullYear()}${pad(d.getMonth() + 1)}${pad(d.getDate())}-${pad(d.getHours())}${pad(d.getMinutes())}.md`;
}

export function buildMinutes(m: MinutesInput): string {
  const out: string[] = [];
  const title = m.topic?.title.trim() || "会議の記録";
  out.push(`# ${escapeMd(title)}`, "");

  if (m.startedAt) {
    const end = new Date(m.startedAt.getTime() + m.durationSec * 1000);
    out.push(`- 日時：${ymd(m.startedAt)} ${hm(m.startedAt)}〜${hm(end)}（${Math.max(1, Math.round(m.durationSec / 60))} 分）`);
  }
  const spoken = [...new Set(m.lines.flatMap((l) => l.speakers))].sort((a, b) => a - b);
  if (m.withSpeakers && spoken.length) {
    out.push(`- 参加者：${spoken.map((k) => escapeMd(speakerLabel(k, m.speakerNames))).join("、")}`);
  }
  out.push(
    `- 文字起こし：自動${m.asrModel ? `（${escapeMd(m.asrModel)}）` : ""}。誤りを含むことがあります` +
      (m.withSpeakers ? "。話者は声の特徴から推定しています" : ""),
    "",
  );

  if (m.topic && (m.topic.summary || m.topic.keywords.length)) {
    out.push("## 概要", "");
    if (m.topic.summary) out.push(escapeMd(m.topic.summary), "");
    if (m.topic.keywords.length) out.push(`キーワード：${m.topic.keywords.map(escapeMd).join("、")}`, "");
  }
  if (m.topic && m.topic.history.length > 1) {
    out.push("## 話題の流れ", "");
    for (const h of m.topic.history) out.push(`- ${mmss(h.atSec)} ${escapeMd(h.current)}`);
    out.push("");
  }

  out.push("## 発言", "");
  // 同じ話者（の組み合わせ）が続く発言は、1 つの段落にまとめる
  let prev: string | null = null;
  let para: string[] = [];
  const flush = () => {
    if (para.length) out.push(para.join(""), "");
    para = [];
  };
  for (const l of m.lines) {
    const text = l.text.trim();
    if (!text) continue;
    const who = m.withSpeakers
      ? l.speakers.length
        ? l.speakers.map((k) => escapeMd(speakerLabel(k, m.speakerNames))).join("・")
        : "（話者不明）"
      : "";
    if (prev === null || who !== prev || !m.withSpeakers) {
      flush();
      const at = l.startSec !== undefined ? mmss(l.startSec) : "";
      if (m.withSpeakers) out.push(`**${who}**${at ? `（${at}）` : ""}\\`); // 行末の \ で改行（CommonMark）
      else if (at) para.push(`\`${at}\` `);
    }
    para.push(escapeMd(text));
    prev = who;
  }
  flush();
  return `${out.join("\n").trimEnd()}\n`;
}
