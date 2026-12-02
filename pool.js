// 整条去纹流程，重的两步（相似色块、亮度分档）分给几个 Worker 并行算
import * as E from "./engine.js?v=01f7a898bc";
import * as F from "./flatten.js?v=01f7a898bc";

export function makePool(n) {
  const ws = [], waits = new Map(); let seq = 0;
  for (let i = 0; i < n; i++) {
    const w = new Worker(new URL("./worker.js?v=01f7a898bc", import.meta.url), { type: "module" });
    w.onmessage = (e) => { const p = waits.get(e.data.id); waits.delete(e.data.id); e.data.err ? p.rej(new Error(e.data.err)) : p.res(e.data.res); };
    w.onerror = (e) => { for (const p of waits.values()) p.rej(new Error(e.message || "计算线程出错")); waits.clear(); };
    ws.push(w);
  }
  const call = (k, op, a, tr = []) => new Promise((res, rej) => { const id = ++seq; waits.set(id, { res, rej }); ws[k].postMessage({ id, op, a }, tr); });
  return { n, call, close: () => ws.forEach((w) => w.terminate()) };
}

// img: { w, h, R, G, B, alpha|null }；返回 RGBA 字节
export async function run(pool, img, hue, eyes, onStep) {
  const { w, h, R, G, B, alpha } = img, N = w * h, n = pool.n;
  onStep("看哪里是线稿", 0.02);
  const edge = await pool.call(0, "edge", { R: R.slice(), G: G.slice(), B: B.slice(), w, h });
  const ed = E.editableMask(edge, alpha, w, h);

  onStep("抹掉整张图的细波纹", 0.06);
  const base = [new Float32Array(N), new Float32Array(N), new Float32Array(N)];
  const bands = [], step = Math.ceil(h / n);
  for (let k = 0; k < n; k++) {
    const y0 = k * step, y1 = Math.min(h, y0 + step); if (y0 >= y1) continue;
    const a0 = Math.max(0, y0 - 8), a1 = Math.min(h, y1 + 8), sl = (p) => p.slice(a0 * w, a1 * w);
    bands.push(pool.call(k, "patches", { R: sl(R), G: sl(G), B: sl(B), edge: sl(edge), w, h: a1 - a0, y0: y0 - a0, y1: y1 - a0 })
      .then((out) => { for (let c = 0; c < 3; c++) base[c].set(out[c], y0 * w); }));
  }
  await Promise.all(bands);
  for (let i = 0; i < N; i++) if (!ed[i]) { base[0][i] = R[i]; base[1][i] = G[i]; base[2][i] = B[i]; }

  onStep("把细波纹抹匀", 0.38);
  const Lb = new Float32Array(N); for (let i = 0; i < N; i++) Lb[i] = base[0][i] * 0.2126 + base[1][i] * 0.7152 + base[2][i] * 0.0722;
  const conf = E.lumaConf(edge, ed);
  const cnt = E.LUMA_CENTERS.map((c) => { let s = 0; for (let i = 0; i < N; i += 7) if (Math.abs(Lb[i] - c) < 7 && conf[i] > 0.01) s++; return [c, s]; });
  const loads = Array.from({ length: n }, () => ({ s: 0, cs: [] }));
  for (const [c, s] of cnt.sort((a, b) => b[1] - a[1])) { const t = loads.reduce((m, x) => (x.s < m.s ? x : m)); t.cs.push(c); t.s += s + 2000; }
  const corr = new Float32Array(N), tot = new Float32Array(N);
  await Promise.all(loads.map((ld, k) => ld.cs.length && pool.call(k, "luma", { Lb: Lb.slice(), conf: conf.slice(), w, h, centers: ld.cs })
    .then((r) => { for (let i = 0; i < N; i++) { corr[i] += r.corr[i]; tot[i] += r.tot[i]; } })));
  const clean = E.lumaApply(base, conf, corr, tot, ed, [R, G, B]);

  onStep("顺着头发梳，皮肤眼白也梳一遍", 0.55);
  const r = await pool.call(0, "after", { rgb: clean, w, h, hue, eyes, alpha: alpha ? alpha.slice() : null }, clean.map((p) => p.buffer));
  const rgb = await stripeFlatten(pool, r.rgb, w, h, eyes, onStep);
  const px = E.dither(rgb, w, h);
  if (alpha) for (let i = 0; i < N; i++) px[i * 4 + 3] = alpha[i];
  onStep("梳好了", 1);
  return px;
}

// 起伏图分行给几个 Worker 算
async function fieldPar(pool, L, line, w, h, need = null) {
  const out = new Float32Array(w * h), n = pool.n, parts = Array.from({ length: n }, () => []);
  for (let y = 0; y < h; y++) {
    if (need) { let any = 0; for (let x = 0; x < w; x++) if (need[y * w + x]) { any = 1; break; } if (!any) { out.fill(NaN, y * w, y * w + w); continue; } }
    parts[(y >> 3) % n].push(y);
  }
  await Promise.all(parts.map((rows, k) => rows.length && pool.call(k, "fieldRows", { L, line, w, h, rows, need })
    .then((o) => rows.forEach((y, i) => out.set(o.subarray(i * w, (i + 1) * w), y * w)))));
  return out;
}
// 斜纹抹平 + 贴线光晕抹平（flatten.js）
export async function stripeFlatten(pool, rgb, w, h, eyes, onStep) {
  const N = w * h;
  onStep("找斜着的纹", 0.7);
  let L = F.luma3(...rgb); const line0 = F.lineMask(L, w, h);
  const res0 = await fieldPar(pool, L, line0, w, h);
  const iris = F.irisMask(w, h, eyes), nearLine = F.dilate(line0, w, h, 1);
  const valid = new Uint8Array(N), R0 = new Float32Array(N);
  for (let i = 0; i < N; i++) { const r = res0[i]; if (r === r) { R0[i] = r; valid[i] = Math.abs(r) < 12 && !nearLine[i] && !iris[i] ? 1 : 0; } }
  const rowsAll = []; for (let y0 = 0; y0 + F.WIN <= h; y0 += F.WIN / 2) rowsAll.push(y0);
  const parts = Array.from({ length: pool.n }, () => []); rowsAll.forEach((y, i) => parts[i % pool.n].push(y));
  const fitsParts = await Promise.all(parts.map((rows, k) => rows.length ? pool.call(k, "fit", { L: L.slice(), R: R0.slice(), valid: valid.slice(), w, h, rows }) : new Float64Array(0)));
  const all = new Float64Array(fitsParts.reduce((s, p) => s + p.length, 0)); let o = 0; for (const p of fitsParts) { all.set(p, o); o += p.length; }
  const cover = F.stripeCover(all, w, h);
  onStep("把有纹的地方抹平", 0.8);
  let keep = F.shineKeep(L, line0, w, h, ...F.KEEP_FLAT);
  const needF = new Uint8Array(N); for (let i = 0; i < N; i++) needF[i] = cover[i] > 0 && !nearLine[i] && !iris[i] ? 1 : 0;
  for (let k = 0; k < F.FLAT[2]; k++) {
    L = F.luma3(...rgb); const res = await fieldPar(pool, L, F.lineMask(L, w, h), w, h, needF);
    F.flatPass(rgb, res, (i) => (nearLine[i] || iris[i] ? 0 : cover[i]), F.FLAT[0], F.FLAT[1], keep);
  }
  onStep("抹掉贴着线的光晕", 0.9);
  const ring = F.dilate(line0, w, h, F.HALO[0]);
  for (let i = 0; i < N; i++) if (line0[i] || iris[i]) ring[i] = 0;
  keep = F.shineKeep(F.luma3(...rgb), line0, w, h, ...F.KEEP_HALO);
  for (let k = 0; k < F.HALO[3]; k++) {
    L = F.luma3(...rgb); const res = await fieldPar(pool, L, F.lineMask(L, w, h), w, h, ring);
    F.flatPass(rgb, res, (i) => ring[i], F.HALO[1], F.HALO[2], keep);
  }
  return rgb;
}
