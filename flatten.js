// 斜纹抹平 + 贴线光晕抹平（同 二次元复刻_1130/tools/stripe_flatten.py，2026-12-01）
// 起伏图 = 亮度 − 同色块双边平滑（σs 8、σr 12，线稿不算）。重的两块（起伏图、小窗拟合）按行分给 Worker。
import { gradMag, gauss, box, LW } from "./engine.js?v=01f7a898bc";

export const WIN = 64, LO_P = 14, HI_P = 34;
export const FIT = { r2: 0.05, need: 1, r2nb: 0.04, ampLo: 0.8, ampHi: 8 };
export const GROW = 24, FLAT = [5, 10, 3], HALO = [3, 6, 12, 3], KEEP_FLAT = [8, 14], KEEP_HALO = [8, 12];

export function luma3(R, G, B) {
  const L = new Float32Array(R.length);
  for (let i = 0; i < L.length; i++) L[i] = R[i] * LW[0] + G[i] * LW[1] + B[i] * LW[2];
  return L;
}
export function lineMask(L, w, h) {
  const g = gradMag(L, w, h, 1.0), m = new Uint8Array(w * h);
  for (let i = 0; i < m.length; i++) m[i] = g[i] > 14 || L[i] < 70 ? 1 : 0;
  return m;
}
// 起伏图的 y0..y1 行（np.roll 的环绕边界）；线稿处 NaN
// 亮度差的权重 exp(-d²/288) 查表：每 1/64 级一格，线性插值；差超过 60 级权重 < 4e-6，当 0
const RQ = 64, RMAX = 60, RLUT = new Float64Array(RMAX * RQ + 2);
for (let k = 0; k < RLUT.length; k++) { const d = k / RQ; RLUT[k] = Math.exp(-d * d / 288); }
// 只算 rows 里这些行（按顺序拼起来返回），给多个 Worker 均匀分活
const XS = new Map();
function xsTables(w) {                                               // 每个 dx 的环绕列下标
  if (!XS.has(w)) { const t = []; for (let dx = -16; dx <= 16; dx += 2) { const a = new Int32Array(w); for (let x = 0; x < w; x++) { let xx = (x - dx) % w; if (xx < 0) xx += w; a[x] = xx; } t.push(a); } XS.set(w, t); }
  return XS.get(w);
}
export function fieldRowList(L, line, w, h, rows, need = null) {
  const out = new Float32Array(rows.length * w).fill(NaN), tabs = xsTables(w), xl = new Int32Array(w);
  const num = new Float64Array(w), den = new Float64Array(w);
  for (let k = 0; k < rows.length; k++) {
    const y = rows[k], ro = y * w; let m = 0;
    for (let x = 0; x < w; x++) if (!line[ro + x] && (!need || need[ro + x])) xl[m++] = x;
    if (!m) continue;
    num.fill(0); den.fill(0);
    for (let a = 0, dy = -16; dy <= 16; dy += 2) {
      let yy = (y - dy) % h; if (yy < 0) yy += h; const so = yy * w;
      for (let b = 0, dx = -16; dx <= 16; dx += 2, b++) {
        const sp = Math.exp(-(dx * dx + dy * dy) / 128), xs = tabs[b];
        for (let q = 0; q < m; q++) {
          const x = xl[q], j = so + xs[x]; if (line[j]) continue;
          const v = L[j], t = Math.abs(v - L[ro + x]) * RQ; if (t >= RMAX * RQ) continue;
          const kk = t | 0, wt = sp * (RLUT[kk] + (RLUT[kk + 1] - RLUT[kk]) * (t - kk));
          num[x] += wt * v; den[x] += wt;
        }
      }
    }
    for (let q = 0; q < m; q++) { const x = xl[q]; out[k * w + x] = L[ro + x] - num[x] / Math.max(den[x], 1e-6); }
  }
  return out;
}
export function fieldRows(L, line, w, h, y0, y1, need = null) {      // need：只算这些像素（其余照样是 NaN/0，不会被用到）
  const n = (y1 - y0) * w, num = new Float64Array(n), den = new Float64Array(n), out = new Float32Array(n);
  const xs = new Int32Array(w), rowOn = new Uint8Array(h);
  for (let y = y0; y < y1; y++) { if (!need) { rowOn[y] = 1; continue; } for (let x = 0; x < w; x++) if (need[y * w + x]) { rowOn[y] = 1; break; } }
  for (let dy = -16; dy <= 16; dy += 2) for (let dx = -16; dx <= 16; dx += 2) {
    const sp = Math.exp(-(dx * dx + dy * dy) / 128);
    for (let x = 0; x < w; x++) { let xx = (x - dx) % w; if (xx < 0) xx += w; xs[x] = xx; }
    for (let y = y0; y < y1; y++) {
      if (!rowOn[y]) continue;
      let yy = (y - dy) % h; if (yy < 0) yy += h;
      const ro = y * w, so = yy * w, oo = (y - y0) * w;
      for (let x = 0; x < w; x++) {
        if (need && !need[ro + x]) continue;
        const j = so + xs[x]; if (line[j]) continue;
        const v = L[j], t = Math.abs(v - L[ro + x]) * RQ; if (t >= RMAX * RQ) continue;
        const k = t | 0, f = t - k, wt = sp * (RLUT[k] + (RLUT[k + 1] - RLUT[k]) * f);
        num[oo + x] += wt * v; den[oo + x] += wt;
      }
    }
  }
  for (let y = y0; y < y1; y++) for (let x = 0; x < w; x++) {
    const i = y * w + x, o = (y - y0) * w + x;
    out[o] = line[i] ? NaN : L[i] - num[o] / Math.max(den[o], 1e-6);
  }
  return out;
}
// 交叉结构元的二值膨胀（scipy binary_dilation 默认），边界外当 0
export function dilate(m, w, h, it) {
  let a = m;
  for (let k = 0; k < it; k++) {
    const b = new Uint8Array(a.length);
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      const i = y * w + x;
      b[i] = a[i] || (x > 0 && a[i - 1]) || (x < w - 1 && a[i + 1]) || (y > 0 && a[i - w]) || (y < h - 1 && a[i + w]) ? 1 : 0;
    }
    a = b;
  }
  return a;
}
export function irisMask(w, h, eyes) {
  const m = new Uint8Array(w * h);
  for (const [cy, cx, r] of eyes) {
    const rr = (0.62 * r) ** 2;
    for (let y = Math.max(0, Math.floor(cy - r)); y < Math.min(h, Math.ceil(cy + r) + 1); y++)
      for (let x = Math.max(0, Math.floor(cx - r)); x < Math.min(w, Math.ceil(cx + r) + 1); x++)
        if ((y - cy) ** 2 + (x - cx) ** 2 <= rr) m[y * w + x] = 1;
  }
  return m;
}
// scipy.ndimage.sobel（mode reflect）
function corr1d(a, w, h, k, axis) {
  const out = new Float32Array(a.length);
  const refl = (j, n) => (j < 0 ? -j - 1 : j >= n ? 2 * n - j - 1 : j);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    let s = 0;
    for (let t = -1; t <= 1; t++) s += k[t + 1] * (axis === 1 ? a[y * w + refl(x + t, w)] : a[refl(y + t, h) * w + x]);
    out[y * w + x] = s;
  }
  return out;
}
export function sobel(L, w, h, axis) {
  return corr1d(corr1d(L, w, h, [-1, 0, 1], axis), w, h, [1, 2, 1], axis === 1 ? 0 : 1);
}
let BASIS = null;
export function basis() {
  if (BASIS) return BASIS;
  const n = WIN * WIN, angs = [], pers = [];
  for (let a = 0; a < 180; a += 5) angs.push(a);
  for (let p = LO_P; p <= HI_P + 0.05; p += 2) pers.push(p);
  const NB = angs.length * pers.length, C = new Float64Array(NB * n), S = new Float64Array(NB * n), BA = new Float64Array(NB), BP = new Float64Array(NB);
  let b = 0;
  for (const a of angs) {
    const t = a * Math.PI / 180, st = Math.sin(t), ct = Math.cos(t);
    for (const P of pers) {
      for (let yy = 0; yy < WIN; yy++) for (let xx = 0; xx < WIN; xx++) {
        const u = (xx - WIN / 2) * st + (yy - WIN / 2) * ct, ph = 2 * Math.PI * u / P;
        C[b * n + yy * WIN + xx] = Math.cos(ph); S[b * n + yy * WIN + xx] = Math.sin(ph);
      }
      BA[b] = a; BP[b] = P; b++;
    }
  }
  BASIS = { C, S, BA, BP, NB, n };
  return BASIS;
}
// 小窗拟合：rows = 这个 Worker 负责的 y0 列表。返回 Float64Array，每窗 7 个数 [y0, x0, b, R2, amp, A, B]
export function fitWindows(L, R, valid, w, h, rows) {
  const { C, S, BA, NB, n } = basis();
  const gx = sobel(L, w, h, 1), gy = sobel(L, w, h, 0);
  const out = [];
  const idx = new Int32Array(n), rv = new Float64Array(n);
  for (const y0 of rows) {
    for (let x0 = 0; x0 + WIN <= w; x0 += WIN / 2) {
      let m = 0;
      for (let yy = 0; yy < WIN; yy++) for (let xx = 0; xx < WIN; xx++) { const i = (y0 + yy) * w + x0 + xx; if (valid[i]) { idx[m] = yy * WIN + xx; rv[m] = R[i]; m++; } }
      if (m < 0.35 * n) continue;
      // 去常数 + 斜面（3×3 正规方程）
      let s00 = 0, s01 = 0, s02 = 0, s11 = 0, s12 = 0, s22 = 0, b0 = 0, b1 = 0, b2 = 0;
      for (let k = 0; k < m; k++) {
        const p = idx[k], X = ((p % WIN) - WIN / 2) / WIN, Y = (((p / WIN) | 0) - WIN / 2) / WIN, r = rv[k];
        s00 += 1; s01 += X; s02 += Y; s11 += X * X; s12 += X * Y; s22 += Y * Y; b0 += r; b1 += X * r; b2 += Y * r;
      }
      const M = [[s00, s01, s02], [s01, s11, s12], [s02, s12, s22]], v = [b0, b1, b2];
      const c = solve3(M, v);
      let v0 = 0;
      for (let k = 0; k < m; k++) {
        const p = idx[k], X = ((p % WIN) - WIN / 2) / WIN, Y = (((p / WIN) | 0) - WIN / 2) / WIN;
        rv[k] -= c[0] + c[1] * X + c[2] * Y; v0 += rv[k] * rv[k];
      }
      if (v0 < 1e-6) continue;
      let j0 = 0, j1 = 0, j2 = 0;
      for (let yy = 0; yy < WIN; yy++) for (let xx = 0; xx < WIN; xx++) { const i = (y0 + yy) * w + x0 + xx; j0 += gx[i] * gx[i]; j1 += gy[i] * gy[i]; j2 += gx[i] * gy[i]; }
      let pa = (180 - (0.5 * Math.atan2(2 * j2, j0 - j1) * 180 / Math.PI + 90)) % 180; if (pa < 0) pa += 180;
      const pc = Math.sqrt((j0 - j1) ** 2 + 4 * j2 * j2) / (j0 + j1 + 1e-6);
      let best = -Infinity, bb = 0, bA = 0, bB = 0;
      for (let b = 0; b < NB; b++) {
        let dd = Math.abs((((BA[b] - pa) + 90) % 180 + 180) % 180 - 90);
        const allowed = dd > 25 || pc < 0.3;
        const o = b * n; let cc = 0, ss = 0, cs = 0, cr = 0, sr = 0;
        for (let k = 0; k < m; k++) { const p = o + idx[k], cv = C[p], sv = S[p], r = rv[k]; cc += cv * cv; ss += sv * sv; cs += cv * sv; cr += cv * r; sr += sv * r; }
        const det = cc * ss - cs * cs + 1e-9, A = (ss * cr - cs * sr) / det, B = (cc * sr - cs * cr) / det;
        const e = allowed ? A * cr + B * sr : -1;
        if (e > best) { best = e; bb = b; bA = A; bB = B; }
      }
      out.push(y0, x0, bb, best / v0, Math.hypot(bA, bB), bA, bB);
    }
  }
  return Float64Array.from(out);
}
function solve3(M, v) {
  const a = M.map((r, i) => [...r, v[i]]);
  for (let c = 0; c < 3; c++) {
    let p = c; for (let r = c + 1; r < 3; r++) if (Math.abs(a[r][c]) > Math.abs(a[p][c])) p = r;
    [a[c], a[p]] = [a[p], a[c]];
    for (let r = 0; r < 3; r++) if (r !== c) { const f = a[r][c] / a[c][c]; for (let k = c; k < 4; k++) a[r][k] -= f * a[c][k]; }
  }
  return [a[0][3] / a[0][0], a[1][3] / a[1][1], a[2][3] / a[2][2]];
}
export function stripeCover(fits, w, h) {
  const { BA, BP } = basis(), st = WIN / 2;
  const hann = new Float64Array(WIN);
  for (let i = 0; i < WIN; i++) hann[i] = 0.5 - 0.5 * Math.cos(2 * Math.PI * (i + 1) / (WIN + 1));
  const full = new Float32Array(w * h), wsum = new Float32Array(w * h);
  const add = (arr, y0, x0) => { for (let yy = 0; yy < WIN; yy++) for (let xx = 0; xx < WIN; xx++) arr[(y0 + yy) * w + x0 + xx] += hann[yy] * hann[xx]; };
  for (let y0 = 0; y0 + WIN <= h; y0 += st) for (let x0 = 0; x0 + WIN <= w; x0 += st) add(full, y0, x0);
  const pos = new Map();
  for (let k = 0; k < fits.length; k += 7) pos.set(fits[k] * 100000 + fits[k + 1], k);
  for (let k = 0; k < fits.length; k += 7) {
    const y0 = fits[k], x0 = fits[k + 1], b = fits[k + 2], R2 = fits[k + 3], amp = fits[k + 4];
    if (R2 < FIT.r2 || amp < FIT.ampLo || amp > FIT.ampHi) continue;
    let nn = 0;
    for (const dy of [-st, 0, st]) for (const dx of [-st, 0, st]) {
      if (!dy && !dx) continue;
      const q = pos.get((y0 + dy) * 100000 + x0 + dx); if (q === undefined) continue;
      const da = Math.abs((((BA[fits[q + 2]] - BA[b]) + 90) % 180 + 180) % 180 - 90);
      if (da <= 10 && Math.abs(BP[fits[q + 2]] - BP[b]) <= 2 && fits[q + 3] >= FIT.r2nb) nn++;
    }
    if (nn >= FIT.need) add(wsum, y0, x0);
  }
  const cov = new Float32Array(w * h);
  for (let i = 0; i < cov.length; i++) cov[i] = Math.min(1, Math.max(0, wsum[i] / Math.max(0.5 * full[i], 1e-6)));
  // maximum_filter(size=GROW+1, mode nearest) → gaussian σ=GROW/2
  const r = GROW / 2, tmp = new Float32Array(w * h), mx = new Float32Array(w * h);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) { let v = -Infinity; for (let t = -r; t <= r; t++) { const xx = Math.min(w - 1, Math.max(0, x + t)); if (cov[y * w + xx] > v) v = cov[y * w + xx]; } tmp[y * w + x] = v; }
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) { let v = -Infinity; for (let t = -r; t <= r; t++) { const yy = Math.min(h - 1, Math.max(0, y + t)); if (tmp[yy * w + x] > v) v = tmp[yy * w + x]; } mx[y * w + x] = v; }
  const g = gauss(mx, w, h, GROW / 2);
  for (let i = 0; i < g.length; i++) g[i] = Math.min(1, Math.max(0, g[i]));
  return g;
}
export function shineKeep(L, line, w, h, lo, hi) {
  const N = w * h, wf = new Float32Array(N), lw = new Float32Array(N);
  for (let i = 0; i < N; i++) { wf[i] = line[i] ? 0 : 1; lw[i] = L[i] * wf[i]; }
  const num = box(lw, w, h, 15), den = box(wf, w, h, 15), dev = new Float32Array(N), neg = new Float32Array(N);
  for (let i = 0; i < N; i++) { dev[i] = (L[i] - num[i] / Math.max(den[i], 1e-3)) * wf[i]; neg[i] = -dev[i]; }
  const cmax = (a) => { const o = new Float32Array(N); for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) { const i = y * w + x; let v = a[i]; if (x > 0 && a[i - 1] > v) v = a[i - 1]; if (x < w - 1 && a[i + 1] > v) v = a[i + 1]; if (y > 0 && a[i - w] > v) v = a[i - w]; if (y < h - 1 && a[i + w] > v) v = a[i + w]; o[i] = v; } return o; };
  const up = cmax(dev), dn = cmax(neg), kd = new Float32Array(N), kl = new Float32Array(N);
  for (let i = 0; i < N; i++) { kd[i] = 1 - Math.min(1, Math.max(0, (up[i] - lo) / (hi - lo))); kl[i] = 1 - Math.min(1, Math.max(0, (dn[i] - lo) / (hi - lo))); }
  return [kd, kl];
}
// 一轮抹平：sel(i, res) 给出这一点的权重
export function flatPass(rgb, res, sel, lo, hi, keep) {
  const [R, G, B] = rgb, [kd, kl] = keep, N = R.length, d = new Float32Array(N);
  for (let i = 0; i < N; i++) {
    const r = res[i]; let v = 0;
    if (r === r) {                                                     // 不是 NaN
      const s = sel(i);
      if (s) { v = -r * Math.min(1, Math.max(0, (hi - Math.abs(r)) / (hi - lo))) * s; v = v < 0 ? v * kd[i] : v * kl[i]; }
    }
    d[i] = v;                                                          // 同 Python：每轮所有像素都截到 0–255
    R[i] = Math.min(255, Math.max(0, R[i] + v)); G[i] = Math.min(255, Math.max(0, G[i] + v)); B[i] = Math.min(255, Math.max(0, B[i] + v));
  }
  return d;
}
