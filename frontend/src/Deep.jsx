import { motion } from "framer-motion";
import { useEffect, useState } from "react";
import {
  ACOUSTIC, AI, Attention, BandMap, Bars, HUMAN, Plot, Spectrogram, Spectrum, Timeline,
  cardList, fmt, line, nearest, pct, secs, ticks, BandBars, LayerBars,
} from "./Details.jsx";

/* ================= small numeric helpers ================= */
const mean = (a) => a.reduce((s, v) => s + v, 0) / (a.length || 1);
const median = (a) => { const s = [...a].sort((x, y) => x - y), m = s.length >> 1; return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2; };
const corr = (a, b) => {
  const ma = mean(a), mb = mean(b); let n = 0, da = 0, db = 0;
  a.forEach((v, i) => { n += (v - ma) * (b[i] - mb); da += (v - ma) ** 2; db += (b[i] - mb) ** 2; });
  return da && db ? n / Math.sqrt(da * db) : 0;
};
const sec = (v) => `${(+v).toFixed(1)} s`;
const side = (v) => (v >= 0 ? "human" : "AI");
const by = (f) => (a, b) => f(b) - f(a);

/* ================= extra charts for the deep pages ================= */
function SortedWindows({ r }) {
  const ws = r.windows.filter((w) => w.speech).length ? r.windows.filter((w) => w.speech) : r.windows;
  const s = ws.map((w, i) => ({ ...w, i })).sort((a, b) => a.p_real - b.p_real), n = s.length, mid = (n - 1) / 2;
  return (
    <Plot x={[0, n]} y={[0, 1]} yTicks={[0, 0.5, 1]} yFmt={pct} xTicks={[0.5, n - 0.5]} xFmt={(v) => (v < 1 ? "most AI-like" : "most human-like")}
      xLabel="speech windows, sorted" yLabel="chance of a human voice" color="#8a3f86"
      pick={(p, { X, Y }) => {
        const k = Math.floor(p.x); if (k < 0 || k >= n) return null; const w = s[k];
        return { color: w.p_real >= 0.5 ? HUMAN : AI, mark: { rect: { x: X(k + 0.12), y: Y(w.p_real), width: X(0.76) - X(0), height: Y(0) - Y(w.p_real) } },
          tip: { title: `${w.t0}–${w.t1} s: ${pct(w.p_real)} human`, lines: [
            `Rank ${k + 1} of ${n} from most AI-like to most human-like.`,
            Math.abs(k - mid) < 1 ? "This is the middle window: the final score is read from here." : k < mid ? "Below the middle, so it pulls the median towards AI." : "Above the middle, so it pulls the median towards human.",
            "Moving any window across the middle line is the only way to change the verdict."] } };
      }}>
      {({ X, Y }) => (
        <>
          <line x1={X(0)} x2={X(n)} y1={Y(0.5)} y2={Y(0.5)} className="mid" />
          {s.map((w, k) => <motion.rect key={k} x={X(k + 0.12)} width={X(0.76) - X(0)} rx="3" fill={w.p_real >= 0.5 ? HUMAN : AI} opacity={Math.abs(k - mid) < 1 ? 1 : 0.6}
            initial={{ y: Y(0), height: 0 }} animate={{ y: Y(w.p_real), height: Y(0) - Y(w.p_real) }} transition={{ type: "spring", stiffness: 90, damping: 16, delay: k * 0.03 }} />)}
          <line x1={X(mid + 0.5)} x2={X(mid + 0.5)} y1={Y(1)} y2={Y(0)} stroke="#3a2c17" strokeWidth="1.5" strokeDasharray="3 3" />
        </>
      )}
    </Plot>
  );
}

/** Per-window value as bars, coloured by the window's verdict. */
function WindowBars({ d, vals, yLabel, explain, yMax }) {
  const n = vals.length, m = yMax || Math.max(...vals, 1e-6) * 1.15;
  return (
    <Plot x={[0, n]} y={[0, m]} yTicks={ticks(0, m, 2)} yFmt={(v) => v.toFixed(m < 2 ? 2 : 0)} xTicks={ticks(0, n - 1, Math.min(n - 1, 5)).map(Math.round).map((i) => i + 0.5)}
      xFmt={(i) => sec(d.centres[Math.floor(i)])} xLabel="window centre" yLabel={yLabel} color="#8a5a10"
      pick={(p, { X, Y }) => {
        const i = Math.floor(p.x); if (i < 0 || i >= n) return null;
        return { color: d.scores[i] >= 0 ? HUMAN : AI, mark: { rect: { x: X(i + 0.12), y: Y(vals[i]), width: X(0.76) - X(0), height: Y(0) - Y(vals[i]) } }, tip: explain(i) };
      }}>
      {({ X, Y }) => vals.map((v, i) => <motion.rect key={i} x={X(i + 0.12)} width={X(0.76) - X(0)} rx="3" fill={d.scores[i] >= 0 ? HUMAN : AI} opacity=".75"
        initial={{ y: Y(0), height: 0 }} animate={{ y: Y(v), height: Y(0) - Y(v) }} transition={{ type: "spring", stiffness: 90, damping: 16, delay: i * 0.03 }} />)}
    </Plot>
  );
}

/** Low / mid / high band groups over time, three lines. */
const GROUPS = [["0–2 kHz", [0, 1], "#2f8a6e"], ["2–4 kHz", [2, 3], "#c07c12"], ["4–8 kHz", [4, 5, 6, 7], "#7a4fb0"]];
function GroupLines({ d }) {
  const n = d.centres.length, g = GROUPS.map(([, ix]) => d.band_map.map((row) => ix.reduce((s, b) => s + row[b], 0)));
  const m = Math.max(0.1, ...g.flat().map(Math.abs)) * 1.1;
  return (
    <Plot x={[0, n - 1 || 1]} y={[-m, m]} yTicks={[-m, 0, m].map((v) => +v.toFixed(2))} yFmt={(v) => v.toFixed(1)} xTicks={ticks(0, n - 1 || 1, Math.min(n - 1, 5) || 1).map(Math.round)}
      xFmt={(i) => sec(d.centres[i] ?? 0)} xLabel="window centre" yLabel="effect on score" color="#7a6a3a"
      pick={(p, { X, Y }) => {
        const i = Math.max(0, Math.min(n - 1, Math.round(p.x)));
        const parts = GROUPS.map(([name], k) => `${name}: ${fmt(g[k][i], 2)} (${side(g[k][i])})`);
        const top = GROUPS[[0, 1, 2].sort((a, b) => Math.abs(g[b][i]) - Math.abs(g[a][i]))[0]][0];
        return { mark: { vline: X(i) }, tip: { title: `Window at ${sec(d.centres[i])}`, lines: [...parts, `The ${top} range mattered most at this moment.`] } };
      }}>
      {({ X, Y }) => (
        <>
          <line x1={X(0)} x2={X(n - 1 || 1)} y1={Y(0)} y2={Y(0)} className="mid solid" />
          {GROUPS.map(([name, , c], k) => (
            <motion.path key={name} d={line(g[k].map((v, i) => [X(i), Y(v)]))} fill="none" stroke={c} strokeWidth="2.2"
              initial={{ pathLength: 0 }} animate={{ pathLength: 1 }} transition={{ duration: 1.3, delay: k * 0.2 }} />
          ))}
        </>
      )}
    </Plot>
  );
}

/** Loudness over time with the pauses shaded. */
function PauseMap({ d }) {
  const { t, env } = d.attention, T = t.at(-1) || 1, q = env.map((e) => e < 0.1);
  return (
    <Plot x={[0, T]} y={[0, 1]} yTicks={[0, 0.5, 1]} yFmt={pct} xTicks={ticks(0, T)} xFmt={secs(T)} xLabel="time" yLabel="loudness" color="#6e7a3a"
      pick={(p, { X }) => {
        const i = nearest(t, p.x);
        return { mark: { vline: X(t[i]) }, tip: { title: `${sec(t[i])}: loudness ${pct(env[i])}`, lines: [
          q[i] ? "A pause: the speaker is silent or breathing here." : "Speech is happening here.",
          "Shaded columns are pauses. Real speakers pause unevenly, between thoughts and to breathe; some voice clones pause in suspiciously regular, short gaps."] } };
      }}>
      {({ X, Y }) => (
        <>
          {t.map((v, i) => q[i] && <rect key={i} x={X(v)} y={Y(1)} width={Math.max(1, X(t[1] || 0.02) - X(0))} height={Y(0) - Y(1)} fill="#e6dcc4" />)}
          <path d={line(t.map((v, i) => [X(v), Y(env[i])])) + `L${X(T)},${Y(0)}L${X(0)},${Y(0)}Z`} fill="#6e7a3a" opacity=".25" />
          <path d={line(t.map((v, i) => [X(v), Y(env[i])]))} fill="none" stroke="#6e7a3a" strokeWidth="1.4" />
        </>
      )}
    </Plot>
  );
}

/* ================= what each page says ================= */
const BAND_ROLE = [
  "The base of the voice: pitch and the first vowel resonance.",
  "Vowel colour: the second resonance that tells an \"ee\" from an \"oo\".",
  "Clarity and presence: what makes a voice sound close and intelligible.",
  "Consonant edges such as t, k and the start of s sounds.",
  "Fricatives (s, sh, f) and the noise of breath.",
  "Breath, lip noise and the fine texture of the recording.",
  "Air and room noise; low-bitrate codecs start removing detail here.",
  "The top edge of 16 kHz audio, where vocoders and codecs leave artefacts.",
];

function timelinePage(r) {
  const all = r.windows, ws = all.filter((w) => w.speech).length ? all.filter((w) => w.speech) : all;
  const ai = ws.filter((w) => w.p_real < 0.5).length, hu = ws.length - ai, med = median(ws.map((w) => w.p_real));
  const flips = Math.floor(Math.abs(ai - hu) / 2) + 1, major = ai >= hu ? "AI" : "human";
  const decisive = [...ws].sort(by((w) => Math.abs(w.p_real - 0.5))).slice(0, 6);
  const jumps = all.slice(1).map((w, i) => ({ a: all[i], b: w, d: w.p_real - all[i].p_real })).sort(by((j) => Math.abs(j.d))).slice(0, 3);
  let run = [], best = [];
  all.forEach((w) => { if (w.speech && w.p_real < 0.5) { run.push(w); if (run.length > best.length) best = [...run]; } else run = []; });
  const middle = [...ws].sort(by((w) => -Math.abs(w.p_real - med)))[0];
  return {
    lede: `VoxTrace never judges the whole file at once. It listens to overlapping 4-second windows and takes the middle value of the speech windows as the final answer, so the verdict reflects what most of the recording sounds like rather than one loud moment.`,
    stats: [["Windows", all.length, `${ws.length} contain speech`], ["Lean AI", ai, "speech windows below 50%"], ["Lean human", hu, "speech windows above 50%"],
      ["Middle window", pct(med), "the value the verdict is read from"]],
    charts: [["Confidence over time", "Every window in order. Hover any point.", <Timeline r={r} />], ["Windows sorted by score", "The same windows from most AI-like to most human-like. The dark dashed line is the middle; the bar on it decides the verdict.", <SortedWindows r={r} />]],
    sections: [
      ["How the verdict was decided", [
        `${ai} of ${ws.length} speech windows lean AI and ${hu} lean human, so the middle of the sorted list falls on the ${major} side at ${pct(med)} human. That is why the file is judged ${major === "AI" ? "AI-generated" : "human"} with a final score of ${pct(r.p_real)} human.`,
        `For the verdict to flip, about ${flips} window${flips > 1 ? "s" : ""} on the ${major} side would have to change sides. ${flips >= 3 ? "That is a comfortable margin." : "That is a narrow margin, so treat this verdict with some caution."}`,
        middle && `The window closest to the middle value is ${middle.t0}–${middle.t1} s (${pct(middle.p_real)} human).`]],
      ["The windows that spoke most clearly", decisive.map((w) => [`${w.t0}–${w.t1} s: ${pct(w.p_real)} human`,
        `${Math.abs(w.p_real - 0.5) > 0.4 ? "A very confident" : "A clear"} ${w.p_real >= 0.5 ? "human" : "AI"} reading. ${w.p_real >= 0.5 ? "The voice here keeps the small irregularities of a real speaker." : "Something in this stretch, usually texture or rhythm, matched what the model learned from cloned voices."}`,
        w.p_real >= 0.5 ? HUMAN : AI])],
      ["Biggest changes between neighbouring windows", jumps.map((j) => [`${j.a.t0}–${j.a.t1} s to ${j.b.t0}–${j.b.t1} s: ${fmt(j.d * 100, 0)} points`,
        j.d > 0 ? "The voice suddenly sounded more natural, often a laugh, a breath or a change in how the person was speaking." : "The voice suddenly sounded more synthetic. If someone edited real speech with a cloned phrase, a jump like this is where it shows.",
        j.d > 0 ? HUMAN : AI])],
      best.length > 1 && ["Longest AI-sounding stretch", [`From ${best[0].t0} s to ${best.at(-1).t1} s, ${best.length} windows in a row leaned AI. A long run like this is stronger evidence than scattered single windows, because it means the effect is steady rather than a passing noise.`]],
    ].filter(Boolean),
  };
}

function spectrogramPage(r) {
  const d = r.diagnostics, { rows, cols, v, dur } = d.spec, at = (y, x) => v[y * cols + x];
  const rowM = Array.from({ length: rows }, (_, y) => mean(Array.from({ length: cols }, (_, x) => at(y, x))));
  const peak = Math.max(...rowM), cut = rowM.reduce((k, m, y) => (m >= 0.35 * peak ? y : k), 0), cutHz = (cut + 1) * 125;
  const colE = Array.from({ length: cols }, (_, x) => mean(rowM.map((_, y) => at(y, x)))), quiet = colE.filter((e) => e < 20).length / cols;
  const hiShare = d.centres.map((c) => {
    const x0 = Math.max(0, Math.floor(((c - 2) / dur) * cols)), x1 = Math.min(cols, Math.ceil(((c + 2) / dur) * cols));
    let hi = 0, all = 0; for (let x = x0; x < x1; x++) for (let y = 0; y < rows; y++) { all += at(y, x); if (y >= 32) hi += at(y, x); }
    return all ? hi / all : 0;
  });
  const rho = corr(hiShare, d.scores), aiW = d.scores.map((s, i) => [s, i]).filter(([s]) => s < 0).map(([, i]) => i);
  const hiAI = aiW.length ? mean(aiW.map((i) => hiShare[i])) : null, hiAll = mean(hiShare);
  return {
    lede: "A spectrogram is a picture of sound: time runs left to right, pitch runs bottom to top, and brighter colour means more energy. Cloned voices and compression both leave marks here that are easy to see once you know where to look.",
    stats: [["Detail reaches", `${(cutHz / 1000).toFixed(1)} kHz`, "above this, the file is nearly empty"], ["Pauses", pct(quiet), "of the timeline is near-silent"],
      ["High-frequency share", pct(hiAll), "energy above 4 kHz, average per window"], ["Link to verdict", rho.toFixed(2), "correlation of that share with the window score"]],
    charts: [["Spectrogram", "Hover the picture for pitch and energy, or the strip on top for each window's score.", <Spectrogram d={d} />],
      ["High-frequency share per window", "How much of each window's energy sits above 4 kHz. Blue bars are human-leaning windows, red are AI-leaning.", <WindowBars d={d} vals={hiShare} yLabel="share above 4 kHz" yMax={Math.max(...hiShare, 0.05) * 1.2}
        explain={(i) => ({ title: `Window at ${sec(d.centres[i])}: ${pct(hiShare[i])} above 4 kHz`, lines: [
          `Model score ${fmt(d.scores[i])}, ${side(d.scores[i])}-leaning.`,
          hiShare[i] < hiAll * 0.8 ? "Less high-frequency detail than the rest of the file: smoother and duller here." : hiShare[i] > hiAll * 1.2 ? "More high-frequency detail than usual: breath, hiss or sharp consonants." : "About the file's usual amount of high-frequency detail.",
          "Synthetic voices often have too-tidy upper frequencies; compression removes them too, which is why VoxTrace adjusts for the source app."] })} />]],
    sections: [
      ["What this recording shows", [
        `Energy fades out above about ${(cutHz / 1000).toFixed(1)} kHz. ${cutHz <= 4500 ? "That is typical of phone calls and low-bitrate voice notes, which keep only the core of the voice." : cutHz <= 7000 ? "That is typical of compressed messaging audio, which trims the very top." : "Almost the full range is present, so this file was lightly compressed or not at all."}`,
        `${pct(quiet)} of the timeline is close to silent. ${quiet > 0.35 ? "That is a lot of silence; the model ignores silent windows, so fewer windows carry the decision." : "Most of the file contains sound, which gives the model plenty to listen to."}`,
        hiAI !== null && `AI-leaning windows carry ${pct(hiAI)} of their energy above 4 kHz, against ${pct(hiAll)} on average. ${hiAI < hiAll * 0.85 ? "So the suspicious stretches are noticeably duller up top, a common trace of voice cloning." : hiAI > hiAll * 1.15 ? "So the suspicious stretches are brighter up top, which can come from vocoder hiss." : "So high frequencies alone do not separate the suspicious windows; the model is relying on other cues."}`,
        `Correlation between high-frequency share and window score: ${rho.toFixed(2)}. ${Math.abs(rho) < 0.3 ? "Weak, so the verdict is not simply about brightness." : rho > 0 ? "Positive: brighter windows sounded more human here." : "Negative: brighter windows sounded more AI-like here."}`,
      ].filter(Boolean)],
      ["How to read the picture", [
        "Horizontal stripes low down are the voice's pitch and its harmonics; a real voice wobbles slightly, while some clones draw them unnaturally smooth.",
        "Vertical streaks are consonants and breaths. Missing breaths between phrases can point to synthesis.",
        "A sharp flat ceiling across the whole file is the codec cutting off the top, not the speaker.",
      ]],
    ],
  };
}

function bandmapPage(r) {
  const d = r.diagnostics, n = d.centres.length;
  const cells = d.band_map.flatMap((row, i) => row.map((v, b) => ({ i, b, v }))).sort(by((c) => Math.abs(c.v))).slice(0, 6);
  const perBand = d.bands.map((name, b) => ({ name, b, ai: d.band_map.filter((row) => row[b] < 0).length / n }));
  const swings = d.bands.flatMap((name, b) => d.band_map.slice(1).map((row, i) => ({ name, i, d: row[b] - d.band_map[i][b] }))).sort(by((s) => Math.abs(s.d))).slice(0, 3);
  const steady = perBand.filter((p) => p.ai >= 0.75 || p.ai <= 0.25);
  return {
    lede: "To find out which pitches mattered, VoxTrace silences one 1 kHz band at a time in each window and measures how much the score moves. A band whose removal makes the file sound less human was evidence for a real voice (blue); one whose removal makes it sound more human was evidence for AI (red).",
    stats: [["Windows tested", n, "each with 8 bands silenced in turn"], ["Strongest single effect", fmt(cells[0]?.v || 0, 2), cells[0] ? `${d.bands[cells[0].b]} at ${sec(d.centres[cells[0].i])}` : ""],
      ["Consistent bands", steady.length, "bands that point the same way in 3 of 4 windows or more"], ["Most AI-leaning band", perBand.sort(by((p) => p.ai))[0].name, "pushes towards AI most often"]],
    charts: [["The full map", "Every window and every band. Hover any cell.", <BandMap d={d} />],
      ["Low, mid and high ranges over time", "The map folded into three ranges so the trend is easier to follow. Above zero pushes towards human, below towards AI.",
        <><GroupLines d={d} /><div className="legend">{GROUPS.map(([n, , c]) => <span key={n}><i style={{ borderColor: c }} />{n}</span>)}</div></>]],
    sections: [
      ["The strongest moments", cells.map((c) => [`${d.bands[c.b]} at ${sec(d.centres[c.i])}: ${fmt(c.v, 2)}`,
        `${c.v >= 0 ? "Real-voice evidence" : "AI evidence"}. ${BAND_ROLE[c.b]} ${c.v >= 0 ? "Without this band the window sounded less human." : "Without this band the window sounded more human, so something in it is synthetic."}`, c.v >= 0 ? HUMAN : AI])],
      ["How each band behaved across the file", d.bands.map((name, b) => {
        const p = d.band_map.filter((row) => row[b] < 0).length / n;
        return [`${name}: AI-leaning in ${pct(p)} of windows`, `${BAND_ROLE[b]} ${p >= 0.75 ? "It points to AI almost throughout, a steady trace rather than a one-off." : p <= 0.25 ? "It supports a real voice almost throughout." : "It changes its mind over the file, so it matters only at certain moments."}`, p >= 0.5 ? AI : HUMAN];
      })],
      ["Major changes", swings.map((s) => [`${s.name} between ${sec(d.centres[s.i])} and ${sec(d.centres[s.i + 1])}: ${fmt(s.d, 2)}`,
        "A sudden swing in one band usually marks a change in what is being said or how: a new speaker, a pasted phrase, background noise starting, or a burst of compression.", s.d >= 0 ? HUMAN : AI])],
    ],
  };
}

function bandsPage(r) {
  const d = r.diagnostics, tot = d.band_mean.reduce((s, v) => s + Math.abs(v), 0) || 1;
  const order = d.band_mean.map((v, b) => ({ v, b })).sort(by((x) => Math.abs(x.v)));
  const hu = d.band_mean.filter((v) => v >= 0).length, low = d.band_mean.slice(0, 4).reduce((s, v) => s + Math.abs(v), 0) / tot;
  return {
    lede: "This is the band-by-band influence averaged over all the speech in the file. It answers a simple question: across the whole recording, which parts of the sound made VoxTrace think human, and which made it think AI?",
    stats: [["Top band", d.bands[order[0].b], `${pct(Math.abs(order[0].v) / tot)} of all influence`], ["Bands for human", hu, "of 8"], ["Bands for AI", 8 - hu, "of 8"], ["Below 4 kHz", pct(low), "share of influence in the voice's core range"]],
    charts: [["Average effect of each band", "Blue bars supported a real voice, red bars supported AI. Hover a bar.", <BandBars d={d} />]],
    sections: [
      ["Reading the result", [
        `The ${d.bands[order[0].b]} band carried the most weight, ${pct(Math.abs(order[0].v) / tot)} of the total, and it pointed towards ${side(order[0].v)}. ${BAND_ROLE[order[0].b]}`,
        low > 0.6 ? "Most of the decision came from below 4 kHz, the core of the voice. The model is judging how the voice itself is formed rather than background texture." : "A large part of the decision came from above 4 kHz, where breath, hiss and synthesis artefacts live. Heavy compression would weaken this evidence, which is why the source app matters.",
      ]],
      ["Every band, ranked", order.map(({ v, b }, k) => [`${k + 1}. ${d.bands[b]}: ${fmt(v, 2)}, ${pct(Math.abs(v) / tot)} of influence`, `${BAND_ROLE[b]} ${v >= 0 ? "Here it supported a real voice." : "Here it supported an AI voice."}`, v >= 0 ? HUMAN : AI])],
    ],
  };
}

const LAYER_ROLE = (i) => i === 0
  ? "Output of WavLM's convolutional front end, which turns raw 16 kHz audio into 50 frames per second. Pure sound texture: timbre, noise and codec traces."
  : i <= 4 ? "Early transformer layer. In WavLM these keep acoustic and speaker detail: who is speaking and how the recording sounds."
  : i <= 8 ? "Middle transformer layer. In WavLM these are strongest at phonetics: how individual speech sounds are formed and joined."
  : "Upper transformer layer. In WavLM these lean towards words, rhythm and meaning; in VoxTrace they were retrained to spot synthetic speech patterns.";

function layersPage(r) {
  const d = r.diagnostics, L = d.layer_drop.length, name = (i) => (i ? `Layer ${i}` : "CNN front end");
  const order = d.layer_drop.map((v, i) => ({ v, i })).sort(by((x) => Math.abs(x.v))), top = order[0];
  const lowS = mean(d.layer_drop.slice(0, 7)), highS = mean(d.layer_drop.slice(7)), wTop = d.layer_weight.map((w, i) => ({ w, i })).sort(by((x) => x.w))[0];
  const tot = d.layer_drop.reduce((s, v) => s + Math.abs(v), 0) || 1;
  return {
    lede: "VoxTrace is built on WavLM-Base+, a speech model pretrained by Microsoft on 94,000 hours of audio. It hears sound through a convolutional front end followed by 12 transformer layers. VoxTrace does not use only the last layer: it blends all 13 outputs with weights it learned during training, and a second judge looks only at the lower texture layers.",
    stats: [["Most decisive", name(top.i), `${fmt(top.v, 2)}, towards ${side(top.v)}`], ["Layers for human", d.layer_drop.filter((v) => v >= 0).length, `of ${L}`],
      ["Layers for AI", d.layer_drop.filter((v) => v < 0).length, `of ${L}`], ["Most trusted overall", name(wTop.i), `${pct(wTop.w)} of the learned blend`]],
    charts: [["Effect of each layer on this file", "How much the score changes when that layer is removed. Blue supported a real voice, red supported AI.", <LayerBars d={d} n={L} />],
      ["How much VoxTrace trusts each layer", "The blend weights learned in training. These are the same for every file; the chart above is specific to this one.", <Bars vals={d.layer_weight} labels={Array.from({ length: L }, (_, i) => (i ? String(i) : "CNN"))} xLabel="WavLM layer" yLabel="share of the blend" positive color="#8a3f86"
        explain={(i, v, rank) => ({ title: `${name(i)}: ${pct(v)} of the blend`, lines: [`Rank ${rank} of ${L} in how much VoxTrace relies on it, for every file.`, LAYER_ROLE(i)] })} />]],
    sections: [
      ["How the layers reach a decision", [
        "Step 1: the convolutional front end converts the waveform into short frames. Step 2: each of the 12 transformer layers rereads all frames together and passes a richer description up. Step 3: VoxTrace mixes the 13 descriptions using its learned weights, pools them over time with attention (the \"Where the model listens\" chart), and a small classifier turns that into a human-or-AI score.",
        "In parallel, a texture judge blends only the CNN output and layers 1–6 with its own weights and gives a second score. The two scores are added. This makes VoxTrace hard to fool with a clone that has convincing words and rhythm but slightly wrong sound texture.",
        "During training the CNN and layers 1–4 were kept exactly as Microsoft trained them; layers 5–12 were fine-tuned on real and cloned speech, including compressed WhatsApp-style audio.",
      ]],
      ["What happened in this file", [
        `${name(top.i)} had the largest effect: removing it moves the score by ${fmt(-top.v, 2)}, so it argued for ${side(top.v)} more strongly than any other layer (${pct(Math.abs(top.v) / tot)} of all layer influence).`,
        `Texture layers (CNN to 6) average ${fmt(lowS, 2)} and content layers (7 to 12) average ${fmt(highS, 2)}. ${Math.sign(lowS) === Math.sign(highS) ? `Both groups agree on ${side(lowS)}, which makes the verdict more trustworthy.` : `They disagree: the texture layers lean ${side(lowS)} while the content layers lean ${side(highS)}. Disagreement like this is typical of good clones, which copy what is said convincingly but not every detail of how it sounds.`}`,
        `The CNN front end on its own moved the score by ${fmt(-d.layer_drop[0], 2)} (${side(d.layer_drop[0])}). We keep it in the blend and in the texture judge because it is the last place the raw sound texture survives untouched: upper layers are trained to ignore noise and recording quirks, which is exactly where vocoder and codec traces hide.`,
      ]],
      ["All 13 layers", d.layer_drop.map((v, i) => [`${name(i)}: ${fmt(v, 2)} on this file, ${pct(d.layer_weight[i])} of the blend`,
        `${LAYER_ROLE(i)} ${i <= 4 ? "Frozen in VoxTrace." : "Fine-tuned in VoxTrace."}${i <= 6 ? " Also feeds the texture judge." : ""} Rank ${order.findIndex((o) => o.i === i) + 1} of ${L} by effect here.`, v >= 0 ? HUMAN : AI])],
    ],
  };
}

function attentionPage(r) {
  const d = r.diagnostics, { t, att, env } = d.attention;
  const peaks = att.map((a, i) => ({ a, i })).filter(({ a, i }) => a >= (att[i - 1] ?? 0) && a >= (att[i + 1] ?? 0) && a > 0.2).sort(by((p) => p.a)).slice(0, 6);
  const tot = att.reduce((s, a) => s + a, 0) || 1, inQuiet = att.reduce((s, a, i) => s + (env[i] < 0.1 ? a : 0), 0) / tot;
  const rho = corr(att, env), top10 = [...att].sort((a, b) => b - a).slice(0, Math.max(1, Math.round(att.length / 10))).reduce((s, a) => s + a, 0) / tot;
  return {
    lede: "After the layers describe every 20 ms frame, VoxTrace must decide which frames matter. It uses attentive pooling: it scores every frame, then averages the frames weighted by those scores. This chart shows those weights, so you can see exactly which moments the verdict was built from.",
    stats: [["Focus", pct(top10), "of attention went to the top 10% of moments"], ["On silence", pct(inQuiet), "of attention landed on near-silent frames"],
      ["Follows loudness", rho.toFixed(2), "correlation between attention and loudness"], ["Peaks", peaks.length, "clear moments of high attention"]],
    charts: [["Attention and loudness", "Hover anywhere along the line.", <Attention d={d} />]],
    sections: [
      ["What the pattern means", [
        top10 > 0.5 ? "Attention is concentrated: a few short moments carry most of the decision. The model found specific spots that gave the voice away (or proved it real)." : "Attention is spread out: the decision draws on most of the recording rather than a few spots.",
        inQuiet > 0.25 ? `A notable ${pct(inQuiet)} of attention lands on near-silent frames. Breaths, room tone and the edges of words carry information about how audio was made, and cloned audio often has unnaturally clean silences.` : "Little attention goes to silence; the model is mostly listening to the voice itself.",
        `Correlation with loudness is ${rho.toFixed(2)}: ${Math.abs(rho) < 0.3 ? "the model is not simply following the loudest parts, it is choosing moments by content." : rho > 0 ? "it tends to listen hardest when the voice is loudest." : "it tends to listen hardest in quieter moments."}`,
      ]],
      ["The moments it listened to most", peaks.map(({ a, i }) => [`${sec(t[i])}: attention ${pct(a)}, loudness ${pct(env[i])}`,
        env[i] < 0.1 ? "A quiet moment, likely a breath or the gap between words." : env[i] > 0.6 ? "A loud moment in full speech, likely a stressed syllable or vowel." : "Ordinary speech; something in how this sound was formed caught the model's interest.", "#c07c12"])],
    ],
  };
}

function spectrumPage(r) {
  const d = r.diagnostics, { f, db } = d.spectrum, at = (lo, hi) => mean(db.filter((_, i) => f[i] >= lo && f[i] < hi));
  const core = at(300, 3400), top = at(4000, 8000), tilt = (top - at(100, 1000)) / 5;
  let cut = 8000; for (let i = 0; i < f.length; i++) if (f[i] > 2000 && db[i] < core - 30) { cut = f[i]; break; }
  const peaks = db.map((v, i) => ({ v, i })).filter(({ v, i }) => f[i] > 80 && f[i] < 4000 && v > (db[i - 2] ?? -1e9) && v > (db[i + 2] ?? -1e9)).sort(by((p) => p.v)).slice(0, 4).sort((a, b) => f[a.i] - f[b.i]);
  return {
    lede: "This is the long-term spectrum: the whole recording averaged into one curve, showing how much energy each pitch carries overall. It is a fingerprint of the voice, the microphone and the compression together.",
    stats: [["Voice core", `${core.toFixed(0)} dB`, "average level 300–3,400 Hz"], ["Above 4 kHz", `${(top - core).toFixed(0)} dB`, "relative to the core"],
      ["Slope", `${tilt.toFixed(1)} dB/kHz`, "how fast energy falls with pitch"], ["Cut-off", cut < 8000 ? `${(cut / 1000).toFixed(1)} kHz` : "none", "where the level collapses"]],
    charts: [["Average level by pitch", "Hover the curve.", <Spectrum d={d} />]],
    sections: [
      ["What the curve says", [
        cut < 8000 ? `The level collapses at about ${(cut / 1000).toFixed(1)} kHz. That clean cliff is the fingerprint of a codec or a phone line, not of the speaker.` : "There is no sharp cliff, so the top of the range was not cut away by heavy compression.",
        `Energy above 4 kHz sits ${Math.abs(top - core).toFixed(0)} dB ${top < core ? "below" : "above"} the voice core. ${top - core < -35 ? "Very little fine detail survives, so VoxTrace has to rely on the lower bands." : "Enough fine detail survives for texture cues to count."}`,
        `The overall slope is ${tilt.toFixed(1)} dB per kHz. Natural speech falls off gradually with pitch; a curve that is too smooth or has an unusual bump high up can come from the vocoder that generated a cloned voice.`,
      ]],
      ["Main resonances", peaks.map(({ v, i }) => [`${Math.round(f[i])} Hz: ${v.toFixed(1)} dB`,
        f[i] < 300 ? "Near the speaker's pitch: the base tone of the voice." : f[i] < 1000 ? "A first-formant region: shapes the openness of vowels." : f[i] < 2500 ? "A second-formant region: shapes vowel colour." : "A higher resonance: adds brightness and presence.", "#4a52b0"])],
    ],
  };
}

function acousticPage(r) {
  const d = r.diagnostics, a = d.acoustic;
  const more = {
    pause_ratio: "Measured as the share of 20 ms frames well below the file's typical loudness. People pause to think and breathe at irregular moments; text-to-speech tends to place short, even pauses at punctuation.",
    loudness_range_db: "The gap between the quiet and loud parts of speech, ignoring silence. Real speech rises and falls with emphasis and emotion; many clones keep an even loudness.",
    energy_above_4k_pct: "Breath, s and sh sounds and recording texture live here. Compression removes some of it, so compare files from the same app when you can.",
    energy_below_300hz_pct: "Holds the speaker's pitch and the body of the voice, plus room rumble. Phone lines remove most of it; studio-clean synthetic audio can have it in an unusually tidy amount.",
    spectral_flatness: "How noise-like the sound is overall, from 0 (pure tones) to 1 (pure noise). Speech sits low; unusually high values can mean heavy noise or vocoder hiss.",
    spectral_centroid_hz: "The balance point of the spectrum. Higher means a brighter, thinner sound; lower means darker or muffled.",
    centroid_variability_hz: "How much that balance point moves while speaking. Natural speech moves it constantly between vowels and consonants; a steady value can mean flat, synthetic delivery.",
  };
  return {
    lede: "These seven measurements describe the recording with simple signal statistics, independent of the neural model. They do not decide the verdict, but they help explain it and are easy to compare between a known real recording and a suspicious one.",
    stats: ACOUSTIC.slice(0, 4).map(([k, n, f]) => [n, f(a[k]), ""]),
    charts: [["Pauses through the recording", "Loudness over time; shaded columns are pauses. Hover anywhere.", <PauseMap d={d} />]],
    sections: [["Every measurement explained", ACOUSTIC.map(([k, n, f, why]) => [`${n}: ${f(a[k])}`, `${why} ${more[k]}`, "#7a6a3a"])]],
  };
}

const PAGES = { timeline: timelinePage, spectrogram: spectrogramPage, bandmap: bandmapPage, bands: bandsPage, layers: layersPage, attention: attentionPage, spectrum: spectrumPage, acoustic: acousticPage };

/* ================= the page that a card flips into ================= */
function DeepBody({ id, r }) {
  const card = cardList(r).find((c) => c[0] === id), P = PAGES[id](r);
  const rise = (k) => ({ initial: { y: 30, opacity: 0 }, animate: { y: 0, opacity: 1 }, transition: { type: "spring", stiffness: 80, damping: 18, delay: 0.75 + k * 0.08 } });
  return (
    <div className="deep-in">
      <motion.header className="deep-head" {...rise(0)}>
        <p className="muted">How VoxTrace reached this verdict</p>
        <h1>{card[1]}</h1>
        <p className="lede-l">{P.lede}</p>
      </motion.header>
      <div className="tiles">
        {P.stats.map(([k, v, h], i) => <motion.div key={k} className="tile glass pop" {...rise(1 + i * 0.5)}><span>{k}</span><b>{v}</b>{h && <small>{h}</small>}</motion.div>)}
      </div>
      {P.charts.map(([t, n, el], i) => (
        <motion.article key={t} className="chart glass pop big" {...rise(3 + i)}><h3>{t}</h3><p className="note">{n}</p>{el}</motion.article>
      ))}
      {P.sections.map(([t, items], i) => (
        <motion.section key={t} className="explain glass pop" {...rise(4 + i)}>
          <h3>{t}</h3>
          {items.map((it, k) => (Array.isArray(it)
            ? <div key={k} className="item" style={{ "--c": it[2] }}><b>{it[0]}</b><p>{it[1]}</p></div>
            : <p key={k}>{it}</p>))}
        </motion.section>
      ))}
    </div>
  );
}

const rectOf = (id) => {
  const r = document.querySelector(`[data-card="${id}"]`)?.getBoundingClientRect();
  return r || { left: innerWidth * 0.3, top: innerHeight * 0.3, width: innerWidth * 0.4, height: innerHeight * 0.4 };
};
/** Where the page sits when it is "inside" its card: shrunk onto the card and turned edge-on. Transforms only, so it stays smooth. */
const tf = (x, y, s, deg) => `perspective(2200px) translate(${x}, ${y}) scale(${s}) rotateY(${deg}deg)`;
const onCard = (id) => {
  const c = rectOf(id);
  return { transform: tf(`${c.left + c.width / 2 - innerWidth / 2}px`, `${c.top + c.height / 2 - innerHeight / 2}px`, c.width / innerWidth, -90) };
};
// The card on the details page turns its first 90 degrees (Details.jsx); this page turns the last 90 and grows, and the reverse on Back.
export const FLIP = { half: 0.4, page: 0.75 };
// All page motion is one CSS transform, so it runs on the compositor and is not held up by rendering.
const pageVariants = {
  closed: ({ id }) => onCard(id),
  open: { transform: tf("0px", "0px", 1, 0), transition: { delay: FLIP.half - 0.02, duration: FLIP.page, ease: [0.16, 0.8, 0.3, 1] } },
  gone: ({ id, mode }) => mode === "slide"
    ? { transform: tf("-105vw", "0px", 0.9, 0), transition: { duration: 0.95, ease: [0.22, 1.06, 0.36, 1] } }
    : { ...onCard(id), transition: { duration: 0.55, ease: [0.6, 0, 0.84, 0.2] } },
};

export default function Deep({ id, r }) {
  // Build the heavy page while the card is still turning edge-on, not in the same frame as the click.
  const [ready, setReady] = useState(false);
  useEffect(() => { const t = setTimeout(() => setReady(true), 240); return () => clearTimeout(t); }, []);
  return (
    <motion.div className="deep" custom={{ id, mode: "flip" }} variants={pageVariants} initial="closed" animate="open" exit="gone">
      <div className="scroll">{ready && <DeepBody id={id} r={r} />}</div>
    </motion.div>
  );
}
