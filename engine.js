// 去纹引擎：把 二次元复刻_1130/tools 里 Python 版的整条流程原样搬到浏览器里。
// 去纹(浮点，号主原来的去波纹算法) → 去条纹(顺着发丝梳) → 去亮斑 → 头发只改亮度平滑 → 蓝噪声转 8 位。
// 全部是纯函数，浏览器 Worker 和 Node 都能跑（Node 里用来和 Python 逐步对照）。
// 图像一律是按行展开的 Float32Array，RGB 分成三个平面。

export const LW = [0.2126, 0.7152, 0.0722];

// ---------- 基础：高斯（和 scipy.ndimage 一致：truncate 4，边界 reflect，导数核同 scipy） ----------
const kcache = new Map();
export function gkernel(sigma, order) {
  const key = sigma + ":" + order;
  if (kcache.has(key)) return kcache.get(key);
  const r = Math.floor(4 * sigma + 0.5), s2 = sigma * sigma;
  const k = new Float64Array(2 * r + 1);
  let sum = 0;
  for (let x = -r; x <= r; x++) { k[x + r] = Math.exp(-0.5 / s2 * x * x); sum += k[x + r]; }
  for (let i = 0; i < k.length; i++) k[i] /= sum;
  if (order === 1) for (let x = -r; x <= r; x++) k[x + r] *= -x / s2;
  if (order === 2) for (let x = -r; x <= r; x++) k[x + r] *= x * x / (s2 * s2) - 1 / s2;
  const out = { r, k };
  kcache.set(key, out);
  return out;
}
function reflIdx(n, r) {            // scipy 'reflect'：d c b a | a b c d | d c b a
  const idx = new Int32Array(n + 2 * r);
  for (let i = -r; i < n + r; i++) {
    let j = i;
    while (j < 0 || j >= n) j = j < 0 ? -j - 1 : 2 * n - j - 1;
    idx[i + r] = j;
  }
  return idx;
}
// out[y,x] = Σ_t K(t)·in[y, x−t]
export function convX(src, w, h, K, dst = new Float32Array(w * h), rows = null) {
  const { r, k } = K, idx = reflIdx(w, r), buf = new Float64Array(w + 2 * r), n = 2 * r;
  for (let y = 0; y < h; y++) {
    if (rows && !rows[y]) continue;
    const o = y * w;
    for (let i = 0; i < w + n; i++) buf[i] = src[o + idx[i]];
    for (let x = 0; x < w; x++) {
      let s = 0;
      for (let j = 0; j <= n; j++) s += k[n - j] * buf[x + j];   // buf[x+j] = in[x + j − r]，对应 t = r − j
      dst[o + x] = s;
    }
  }
  return dst;
}
export function convY(src, w, h, K, dst = new Float32Array(w * h)) {
  const { r, k } = K, idx = reflIdx(h, r), acc = new Float64Array(w);
  for (let y = 0; y < h; y++) {
    acc.fill(0);
    for (let t = -r; t <= r; t++) {
      const c = k[t + r]; if (c === 0) continue;
      const o = idx[y - t + r] * w;
      for (let x = 0; x < w; x++) acc[x] += c * src[o + x];
    }
    const o = y * w;
    for (let x = 0; x < w; x++) dst[o + x] = acc[x];
  }
  return dst;
}
export function gauss(src, w, h, sigma, oy = 0, ox = 0) {
  return convY(convX(src, w, h, gkernel(sigma, ox)), w, h, gkernel(sigma, oy));
}
export function gradMag(L, w, h, sigma) {
  const gx = gauss(L, w, h, sigma, 0, 1), gy = gauss(L, w, h, sigma, 1, 0);
  for (let i = 0; i < gx.length; i++) gx[i] = Math.sqrt(gx[i] * gx[i] + gy[i] * gy[i]);
  return gx;
}
// uniform_filter(size = 2r+1)，mode: 'reflect' 或 'mirror'
export function box(src, w, h, r, mode = "reflect") {
  const mk = (n) => { if (mode === "reflect") return reflIdx(n, r);
    const idx = new Int32Array(n + 2 * r);
    for (let i = -r; i < n + r; i++) { let j = i; while (j < 0 || j >= n) j = j < 0 ? -j : 2 * n - j - 2; idx[i + r] = j; }
    return idx; };
  const ix = mk(w), iy = mk(h), n = 2 * r + 1, tmp = new Float32Array(w * h), out = new Float32Array(w * h);
  for (let y = 0; y < h; y++) {
    const o = y * w; let s = 0;
    for (let i = 0; i < n; i++) s += src[o + ix[i]];
    for (let x = 0; x < w; x++) { tmp[o + x] = s / n; s += src[o + ix[x + n]] - src[o + ix[x]]; }
  }
  const acc = new Float64Array(w);
  for (let i = 0; i < n; i++) { const o = iy[i] * w; for (let x = 0; x < w; x++) acc[x] += tmp[o + x]; }
  for (let y = 0; y < h; y++) {
    const o = y * w, a = iy[y + n] * w, b = iy[y] * w;
    for (let x = 0; x < w; x++) { out[o + x] = acc[x] / n; if (y + 1 < h) acc[x] += tmp[a + x] - tmp[b + x]; }
  }
  return out;
}
function luma(R, G, B) {
  const L = new Float32Array(R.length);
  for (let i = 0; i < L.length; i++) L[i] = R[i] * LW[0] + G[i] * LW[1] + B[i] * LW[2];
  return L;
}
function median(arr, mask) {
  let n = 0; for (let i = 0; i < mask.length; i++) if (mask[i]) n++;
  const v = new Float32Array(n); n = 0;
  for (let i = 0; i < mask.length; i++) if (mask[i]) v[n++] = arr[i];
  v.sort();
  return n % 2 ? v[(n - 1) / 2] : (v[n / 2 - 1] + v[n / 2]) / 2;
}

// ---------- 距离变换（精确的平方欧氏距离，Felzenszwalb） ----------
function dt1d(f, n, d, v, z) {
  let k = 0; v[0] = 0; z[0] = -Infinity; z[1] = Infinity;
  for (let q = 1; q < n; q++) {
    if (f[q] === Infinity) continue;
    if (f[v[k]] === Infinity) { v[k] = q; continue; }
    let s = ((f[q] + q * q) - (f[v[k]] + v[k] * v[k])) / (2 * q - 2 * v[k]);
    while (s <= z[k]) { k--; s = ((f[q] + q * q) - (f[v[k]] + v[k] * v[k])) / (2 * q - 2 * v[k]); }
    k++; v[k] = q; z[k] = s; z[k + 1] = Infinity;
  }
  if (f[v[0]] === Infinity) { for (let q = 0; q < n; q++) d[q] = Infinity; return; }
  k = 0;
  for (let q = 0; q < n; q++) { while (z[k + 1] < q) k++; d[q] = (q - v[k]) * (q - v[k]) + f[v[k]]; }
}
// 到「feat 为真」的像素的平方距离；outsideFeat = 图外也算特征点（用来做边界为 0 的腐蚀）
function edt(feat, w, h, outsideFeat = false) {
  const W = outsideFeat ? w + 2 : w, H = outsideFeat ? h + 2 : h, p = outsideFeat ? 1 : 0;
  const g = new Float64Array(W * H).fill(Infinity);
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    const ix = x - p, iy = y - p;
    if (ix < 0 || iy < 0 || ix >= w || iy >= h) { if (outsideFeat) g[y * W + x] = 0; }
    else if (feat[iy * w + ix]) g[y * W + x] = 0;
  }
  const n = Math.max(W, H), f = new Float64Array(n), d = new Float64Array(n), v = new Int32Array(n), z = new Float64Array(n + 1);
  for (let x = 0; x < W; x++) {
    for (let y = 0; y < H; y++) f[y] = g[y * W + x];
    dt1d(f, H, d, v, z);
    for (let y = 0; y < H; y++) g[y * W + x] = d[y];
  }
  const out = new Float64Array(w * h);
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) f[x] = g[y * W + x];
    dt1d(f, W, d, v, z);
    const iy = y - p; if (iy < 0 || iy >= h) continue;
    for (let x = p; x < W - p; x++) out[iy * w + x - p] = d[x];
  }
  return out;
}
// 城市街区距离（十字结构元反复膨胀的次数）
function l1dist(feat, w, h) {
  const BIG = 1e9, d = new Float64Array(w * h);
  for (let i = 0; i < d.length; i++) d[i] = feat[i] ? 0 : BIG;
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const i = y * w + x; let v = d[i];
    if (x > 0 && d[i - 1] + 1 < v) v = d[i - 1] + 1;
    if (y > 0 && d[i - w] + 1 < v) v = d[i - w] + 1;
    d[i] = v;
  }
  for (let y = h - 1; y >= 0; y--) for (let x = w - 1; x >= 0; x--) {
    const i = y * w + x; let v = d[i];
    if (x < w - 1 && d[i + 1] + 1 < v) v = d[i + 1] + 1;
    if (y < h - 1 && d[i + w] + 1 < v) v = d[i + w] + 1;
    d[i] = v;
  }
  return d;
}
function erodeCross(m, w, h) {         // binary_erosion(iterations=1)，图外当 0
  const o = new Uint8Array(w * h);
  for (let y = 1; y < h - 1; y++) for (let x = 1; x < w - 1; x++) {
    const i = y * w + x;
    o[i] = m[i] && m[i - 1] && m[i + 1] && m[i - w] && m[i + w] ? 1 : 0;
  }
  return o;
}

// ---------- 第一步：号主的去波纹算法（浮点版） ----------
export function edgeStrength(R, G, B, w, h) {
  const out = new Float32Array(w * h);
  for (const C of [R, G, B]) {
    const g = gauss(C, w, h, 0.8);
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      const i = y * w + x;
      const dx = x === 0 ? g[i + 1] - g[i] : x === w - 1 ? g[i] - g[i - 1] : (g[i + 1] - g[i - 1]) / 2;
      const dy = y === 0 ? g[i + w] - g[i] : y === h - 1 ? g[i] - g[i - w] : (g[i + w] - g[i - w]) / 2;
      const e = dx * dx + dy * dy; if (e > out[i]) out[i] = e;
    }
  }
  for (let i = 0; i < out.length; i++) out[i] = Math.sqrt(out[i]);
  return out;
}
function mirrorIdx(n, r) { const idx = new Int32Array(n + 2 * r); for (let i = -r; i < n + r; i++) { let j = i; while (j < 0 || j >= n) j = j < 0 ? -j : 2 * n - j - 2; idx[i + r] = j; } return idx; }
// 13×13 邻域里找相似 3×3 色块求平均；y0..y1 只算这几行（多线程分块用）
export function patches(R, G, B, edge, w, h, y0 = 0, y1 = h) {
  const ix = mirrorIdx(w, 6), iy = mirrorIdx(h, 6);
  const a0 = Math.max(0, y0 - 1), a1 = Math.min(h, y1 + 1), hh = a1 - a0;   // 3×3 均值要多算上下各一行
  const n = (y1 - y0) * w;
  const nR = new Float64Array(n), nG = new Float64Array(n), nB = new Float64Array(n), den = new Float64Array(n).fill(1);
  for (let y = y0; y < y1; y++) for (let x = 0; x < w; x++) { const i = y * w + x, j = (y - y0) * w + x; nR[j] = R[i]; nG[j] = G[i]; nB[j] = B[i]; }
  const dist = new Float32Array(hh * w), rowS = new Float32Array(hh * w);
  const im = mirrorIdx(w, 1), jm = mirrorIdx(h, 1);
  for (let dy = -6; dy <= 6; dy++) for (let dx = -6; dx <= 6; dx++) {
    if (!dx && !dy) continue;
    // 每个像素与平移后邻居的颜色差（三通道均值）
    for (let y = a0; y < a1; y++) {
      const ny = iy[y + dy + 6] * w, o = (y - a0) * w, oo = y * w;
      for (let x = 0; x < w; x++) {
        const k = ny + ix[x + dx + 6], i = oo + x;
        const dr = R[i] - R[k], dg = G[i] - G[k], db = B[i] - B[k];
        dist[o + x] = (dr * dr + dg * dg + db * db) / 3;
      }
    }
    // 3×3 均值（mirror 边界）：先横后竖
    for (let y = 0; y < hh; y++) { const o = y * w; for (let x = 0; x < w; x++) rowS[o + x] = dist[o + im[x]] + dist[o + x] + dist[o + im[x + 2]]; }
    const sp = (dx * dx + dy * dy) / 32;
    for (let y = y0; y < y1; y++) {
      const ym = jm[y] - a0, yp = jm[y + 2] - a0, yc = y - a0, ny = iy[y + dy + 6] * w;
      for (let x = 0; x < w; x++) {
        const dd = (rowS[ym * w + x] + rowS[yc * w + x] + rowS[yp * w + x]) / 9;
        const wt = Math.exp(-Math.max(dd - 1, 0) / 6.25 - sp);
        const k = ny + ix[x + dx + 6], j = (y - y0) * w + x;
        nR[j] += R[k] * wt; nG[j] += G[k] * wt; nB[j] += B[k] * wt; den[j] += wt;
      }
    }
  }
  const out = [new Float32Array(n), new Float32Array(n), new Float32Array(n)];
  for (let y = y0; y < y1; y++) for (let x = 0; x < w; x++) {
    const i = y * w + x, j = (y - y0) * w + x, e = edge[i] / 3.2, gate = 1 / (1 + e * e * e * e);
    const src = [R[i], G[i], B[i]], num = [nR[j], nG[j], nB[j]];
    for (let c = 0; c < 3; c++) {
      let d = (num[c] / den[j] - src[c]) * gate; d = d < -5 ? -5 : d > 5 ? 5 : d;
      const v = src[c] + d; out[c][j] = v < 0 ? 0 : v > 255 ? 255 : v;
    }
  }
  return out;
}
// 亮度分档拟合局部平面；只算 centers 里的这几档（多线程按档分工），返回 corr、tot 的累加
export function lumaBins(Lb, conf, w, h, radius, centers) {
  const N = w * h, corr = new Float32Array(N), tot = new Float32Array(N);
  const K0 = gkernel(radius, 0), K1 = gkernel(radius, 1), K2 = gkernel(radius, 2), r = K0.r, r2 = radius * radius;
  const W = new Float32Array(N), WL = new Float32Array(N);
  const xs = [new Float32Array(N), new Float32Array(N), new Float32Array(N), new Float32Array(N), new Float32Array(N)];
  const ry = reflIdx(h, r), rx = reflIdx(w, r);
  const need = new Uint8Array(h), bufW = new Float64Array(w + 2 * r), bufL = new Float64Array(w + 2 * r);
  for (const c of centers) {
    let any = false, ylo = h, yhi = -1;
    const selRows = new Uint8Array(h);
    for (let i = 0; i < N; i++) {
      const l = Lb[i], sep = Math.abs(l - c);
      const t = (l - c) / 6.5, wt = conf[i] * Math.exp(-0.5 * t * t);
      W[i] = wt; WL[i] = wt * l;
      if (sep < 7 && conf[i] > 0.01) { any = true; const y = (i / w) | 0; selRows[y] = 1; }
    }
    if (!any) continue;
    // 横向卷积只需要在「上下 r 行内有被选中像素」的行上做；离这一档太远的像素权重 < e^-12.5，当 0 跳过（散射着加）
    need.fill(0);
    for (let y = 0; y < h; y++) if (selRows[y]) for (let t = -r; t <= r; t++) need[ry[y + t + r]] = 1;
    scatterX(W, WL, Lb, c, w, h, r, K0.k, K1.k, K2.k, need, rx, bufW, bufL, xs);
    const k0 = K0.k, k1 = K1.k, k2 = K2.k;
    for (let y = 0; y < h; y++) {
      if (!selRows[y]) continue;
      for (let x = 0; x < w; x++) {
        const i = y * w + x, l = Lb[i], sep = Math.abs(l - c);
        if (!(sep < 7 && conf[i] > 0.01)) continue;
        // 竖向卷积只在被选中的像素上算：G(W)、Gx、Gy、Gxx、Gyy、Gxy；G(WL)、Gx、Gy
        let m = 0, gx = 0, gy = 0, gxx = 0, gyy = 0, gxy = 0, b = 0, bx = 0, by = 0;
        for (let t = -r; t <= r; t++) {
          const o = ry[y - t + r] * w + x, c0 = k0[t + r], c1 = k1[t + r], c2 = k2[t + r];
          const w0 = xs[0][o], w1 = xs[1][o], w2 = xs[2][o], l0 = xs[3][o], l1 = xs[4][o];
          m += c0 * w0; gx += c0 * w1; gxx += c0 * w2; gy += c1 * w0; gyy += c2 * w0; gxy += c1 * w1;
          b += c0 * l0; bx += c0 * l1; by += c1 * l0;
        }
        const mass = Math.max(m, 1e-4);
        const sx = radius * gx, sy = radius * gy;
        let vx = mass + r2 * gxx - sx * sx / mass, vy = mass + r2 * gyy - sy * sy / mass;
        const cxy = r2 * gxy - sx * sy / mass, cxl = radius * bx - sx * b / mass, cyl = radius * by - sy * b / mass;
        vx += 0.015 * mass; vy += 0.015 * mass;
        const det = Math.max(vx * vy - cxy * cxy, 1e-10);
        const slx = (vy * cxl - cxy * cyl) / det, sly = (vx * cyl - cxy * cxl) / det;
        const est = (b - sx * slx - sy * sly) / mass;
        const ms = mass / 0.12, bl = (1 - sep / 7) * (ms < 0 ? 0 : ms > 1 ? 1 : ms);
        let d = est - l; d = d < -4 ? -4 : d > 4 ? 4 : d;
        corr[i] += d * bl; tot[i] += bl;
      }
    }
  }
  return { corr, tot };
}
function scatterX(W, WL, Lb, c, w, h, r, k0, k1, k2, need, rx, bufW, bufL, xs) {
  const [o0, o1, o2, o3, o4] = xs, n = w + 2 * r, cut = 6.5 * 5;
  for (let y = 0; y < h; y++) {
    if (!need[y]) continue;
    const o = y * w;
    for (let x = 0; x < w; x++) { o0[o + x] = 0; o1[o + x] = 0; o2[o + x] = 0; o3[o + x] = 0; o4[o + x] = 0; }
    for (let p = 0; p < n; p++) {
      const i = o + rx[p];
      if (W[i] === 0 || Math.abs(Lb[i] - c) > cut) continue;
      const a = W[i], b = WL[i];
      // 输出 x = p + t − r，t 从 −r 到 r
      const t0 = Math.max(-r, r - p), t1 = Math.min(r, w - 1 + r - p);
      for (let t = t0; t <= t1; t++) {
        const q = o + p + t - r, k = t + r, c0 = k0[k], c1 = k1[k];
        o0[q] += c0 * a; o1[q] += c1 * a; o2[q] += k2[k] * a; o3[q] += c0 * b; o4[q] += c1 * b;
      }
    }
  }
}
export const LUMA_CENTERS = (() => { const a = []; for (let c = -4; c < 263; c += 7) a.push(c); return a; })();
export function lumaConf(edge, ed) {
  const conf = new Float32Array(edge.length);
  for (let i = 0; i < conf.length; i++) {
    if (!ed[i] || edge[i] > 7) continue;
    const e = edge[i] / 2.2; conf[i] = 1 / (1 + e * e * e * e);
  }
  return conf;
}
export function lumaApply(base, conf, corr, tot, ed, src) {
  const [R, G, B] = base, out = [src[0].slice(), src[1].slice(), src[2].slice()];
  for (let i = 0; i < conf.length; i++) {
    if (!ed[i]) continue;
    const s = conf[i] * corr[i] / Math.max(tot[i], 0.001);
    for (let c = 0; c < 3; c++) { const v = base[c][i] + s; out[c][i] = v < 0 ? 0 : v > 255 ? 255 : v; }
  }
  return out;
}

// ---------- 头发遮罩（PIL 的 HSV 换算） ----------
export function hsvOf(r, g, b) {
  r = Math.min(255, Math.max(0, Math.trunc(r))); g = Math.min(255, Math.max(0, Math.trunc(g))); b = Math.min(255, Math.max(0, Math.trunc(b)));
  const mx = Math.max(r, g, b), mn = Math.min(r, g, b);
  if (mx === mn) return [0, 0, mx];
  const cr = mx - mn, s = Math.fround(cr / mx);
  const rc = Math.fround((mx - r) / cr), gc = Math.fround((mx - g) / cr), bc = Math.fround((mx - b) / cr);
  let hh = r === mx ? Math.fround(bc - gc) : g === mx ? Math.fround(2 + rc - bc) : Math.fround(4 + gc - rc);
  hh = (hh / 6 + 1) % 1;
  return [Math.min(255, Math.max(0, Math.trunc(hh * 255))), Math.min(255, Math.max(0, Math.trunc(s * 255))), mx];
}
export function hairMask(R, G, B, w, h, hue, eyes = []) {
  const [h0, h1] = hue, m = new Uint8Array(w * h);
  for (let i = 0; i < m.length; i++) {
    const [H, S, V] = hsvOf(R[i], G[i], B[i]);
    const hd = H * 360 / 255;
    const inH = h0 <= h1 ? hd >= h0 && hd <= h1 : hd >= h0 || hd <= h1;
    m[i] = inH && S / 255 > 0.25 && V / 255 > 0.25 ? 1 : 0;
  }
  for (const [cy, cx, r] of eyes) {
    const y0 = Math.max(0, Math.floor(cy - r)), y1 = Math.min(h - 1, Math.ceil(cy + r));
    const x0 = Math.max(0, Math.floor(cx - r)), x1 = Math.min(w - 1, Math.ceil(cx + r));
    for (let y = y0; y <= y1; y++) for (let x = x0; x <= x1; x++) if ((y - cy) ** 2 + (x - cx) ** 2 < r * r) m[y * w + x] = 0;
  }
  return m;
}
// 眼睛圈里只排除虹膜：和圈外头发连不通的同色块，再加 0.6r 的小圈兜底；垂在眼前的刘海保留
export function hairNearEyes(R, G, B, w, h, hue, eyes, iris = 0.6, edge = 20, line = 0.62) {
  const allh = hairMask(R, G, B, w, h, hue, []);
  if (!eyes.length) return allh;
  const N = w * h, big = new Uint8Array(N), small = new Uint8Array(N);
  for (const [cy, cx, r] of eyes) for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const d2 = (y - cy) ** 2 + (x - cx) ** 2;
    if (d2 < r * r) big[y * w + x] = 1; if (d2 < (iris * r) ** 2) small[y * w + x] = 1;
  }
  const L = luma(R, G, B), g = gradMag(L, w, h, 1.0), med = median(L, allh);
  const conn = new Uint8Array(N);
  for (let i = 0; i < N; i++) conn[i] = allh[i] && L[i] >= line * med && g[i] < edge ? 1 : 0;
  // 从圈外的 conn 像素出发，沿 4 邻接泛洪
  const keep = new Uint8Array(N), q = new Int32Array(N); let qh = 0, qt = 0;
  for (let i = 0; i < N; i++) if (conn[i] && !big[i]) { keep[i] = 1; q[qt++] = i; }
  while (qh < qt) {
    const i = q[qh++], x = i % w;
    const nb = [x > 0 ? i - 1 : -1, x < w - 1 ? i + 1 : -1, i - w, i + w];
    for (const j of nb) if (j >= 0 && j < N && conn[j] && !keep[j]) { keep[j] = 1; q[qt++] = j; }
  }
  const dk = l1dist(keep, w, h), out = new Uint8Array(N);
  for (let i = 0; i < N; i++) out[i] = allh[i] && (!big[i] || (dk[i] <= 2 && !small[i])) ? 1 : 0;
  return out;
}

// ---------- 第二步：去条纹（顺着发丝梳） ----------
export function stripeDelta(R, G, B, hair, w, h, o = {}) {
  const sigma = o.sigma ?? 14, width = o.width ?? 10, fade = o.fade ?? 4, edge = o.edge ?? 20, cap = o.cap ?? 45, line = o.line ?? 0.62, stepKeep = o.stepKeep ?? 7;
  const N = w * h, L = luma(R, G, B), g = gradMag(L, w, h, 1.0), med = median(L, hair);
  const pre = new Uint8Array(N);
  for (let i = 0; i < N; i++) pre[i] = hair[i] && !(L[i] < line * med) ? 1 : 0;
  const m = erodeCross(pre, w, h);
  for (let i = 0; i < N; i++) if (!(g[i] < edge)) m[i] = 0;
  const mf = new Float32Array(N); for (let i = 0; i < N; i++) mf[i] = m[i];
  // 每点所在发束的半宽：能盖住它的最大内切圆半径（圆盘开运算的粒度）
  const Rr = Math.ceil(width + fade), half = new Float32Array(N);
  const nonm = new Uint8Array(N); for (let i = 0; i < N; i++) nonm[i] = m[i] ? 0 : 1;
  const dIn = edt(nonm, w, h, true);
  for (let r = 1; r <= Rr; r++) {
    const er = new Uint8Array(N); let any = false;
    for (let i = 0; i < N; i++) if (dIn[i] >= r * r + 1) { er[i] = 1; any = true; }
    if (!any) break;
    const dd = edt(er, w, h, false);
    for (let i = 0; i < N; i++) if (dd[i] <= r * r) half[i] = r;
  }
  let wgt = new Float32Array(N);
  for (let i = 0; i < N; i++) { const v = (width + fade - half[i]) / fade; wgt[i] = (v < 0 ? 0 : v > 1 ? 1 : v) * mf[i]; }
  { const a = gauss(wgt, w, h, 3), b = gauss(mf, w, h, 3); for (let i = 0; i < N; i++) wgt[i] = a[i] / Math.max(b[i], 1e-3) * mf[i]; }
  const pos = new Uint8Array(N); let anyPos = false; for (let i = 0; i < N; i++) if (wgt[i] > 0) { pos[i] = 1; anyPos = true; }
  if (!anyPos) return new Float32Array(N);
  const dl = l1dist(pos, w, h), reach = Math.trunc(2.5 * sigma);
  const act = []; for (let i = 0; i < N; i++) if (dl[i] <= reach && m[i]) act.push(i);
  const nA = act.length, ay = new Int32Array(nA), ax = new Int32Array(nA);
  for (let k = 0; k < nA; k++) { ay[k] = (act[k] / w) | 0; ax[k] = act[k] % w; }
  // 发丝走向：结构张量主方向转 90°
  const gx = gauss(L, w, h, 1.5, 0, 1), gy = gauss(L, w, h, 1.5, 1, 0);
  const jxx = new Float32Array(N), jyy = new Float32Array(N), jxy = new Float32Array(N);
  for (let i = 0; i < N; i++) { jxx[i] = gx[i] * gx[i]; jyy[i] = gy[i] * gy[i]; jxy[i] = gx[i] * gy[i]; }
  const Jxx = gauss(jxx, w, h, 5), Jyy = gauss(jyy, w, h, 5), Jxy = gauss(jxy, w, h, 5);
  const tx = new Float32Array(nA), ty = new Float32Array(nA);
  for (let k = 0; k < nA; k++) { const i = act[k], th = 0.5 * Math.atan2(2 * Jxy[i], Jxx[i] - Jyy[i]) + Math.PI / 2; tx[k] = Math.cos(th); ty[k] = Math.sin(th); }
  // 双线性取样（map_coordinates order=1, mode nearest）：预先算好四个角和权重
  const mkS = (dy, dx) => {
    const i00 = new Int32Array(nA), i01 = new Int32Array(nA), i10 = new Int32Array(nA), i11 = new Int32Array(nA);
    const fx = new Float32Array(nA), fy = new Float32Array(nA);
    for (let k = 0; k < nA; k++) {
      let cy = ay[k] + dy * ty[k], cx = ax[k] + dx * tx[k];
      cy = Math.min(Math.max(cy, 0), h - 1); cx = Math.min(Math.max(cx, 0), w - 1);
      const y0 = Math.floor(cy), x0 = Math.floor(cx), y1 = Math.min(y0 + 1, h - 1), x1 = Math.min(x0 + 1, w - 1);
      fy[k] = cy - y0; fx[k] = cx - x0;
      i00[k] = y0 * w + x0; i01[k] = y0 * w + x1; i10[k] = y1 * w + x0; i11[k] = y1 * w + x1;
    }
    return { i00, i01, i10, i11, fx, fy };
  };
  const at = (S, A, k) => { const fx = S.fx[k], fy = S.fy[k]; return (A[S.i00[k]] * (1 - fx) + A[S.i01[k]] * fx) * (1 - fy) + (A[S.i10[k]] * (1 - fx) + A[S.i11[k]] * fx) * fy; };
  const samp = {};
  for (const step of [1, 2]) {
    samp[step] = [];
    for (const sgn of [1, -1]) {
      const S = mkS(sgn * step, sgn * step), wv = new Float32Array(nA), ok = new Float32Array(nA);
      const S1 = step === 2 ? mkS(sgn, sgn) : null;
      for (let k = 0; k < nA; k++) {
        const ww = Math.fround(at(S, mf, k)); wv[k] = ww;
        const wmin = S1 ? Math.min(ww, Math.fround(at(S1, mf, k))) : ww;
        ok[k] = wmin > 0.8 ? 1 : 0;
      }
      samp[step].push({ S, wv, ok });
    }
  }
  const U = L.slice(), Um = new Float32Array(N), nu = new Float32Array(nA);
  let vr = 0, it = 0;
  while (vr < sigma * sigma) {
    const step = it < 4 ? 1 : 2;
    for (let i = 0; i < N; i++) Um[i] = U[i] * mf[i];
    for (let k = 0; k < nA; k++) {
      const cur = U[act[k]]; let num = cur, den = 1;
      for (const { S, wv, ok } of samp[step]) {
        if (!ok[k]) continue;
        const v = Math.fround(at(S, Um, k)) / Math.max(wv[k], 1e-3), t = (v - cur) / stepKeep, a = Math.exp(-0.5 * t * t);
        num += a * v; den += a;
      }
      nu[k] = num / den;
    }
    for (let k = 0; k < nA; k++) U[act[k]] = nu[k];
    vr += step * step * 2 / 3; it++;
  }
  let d = new Float32Array(N);
  for (let i = 0; i < N; i++) { let v = U[i] - L[i]; v = v < -cap ? -cap : v > cap ? cap : v; d[i] = v * wgt[i]; }
  const a = gauss(d, w, h, 0.7), b = gauss(mf, w, h, 0.7);
  for (let i = 0; i < N; i++) d[i] = a[i] / Math.max(b[i], 1e-3) * mf[i];
  return d;
}

// ---------- 第三步：去亮斑（测地腐蚀 + 重建） ----------
function greyErode(e, m, w, h, square, BIG) {
  const o = new Float32Array(e.length);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const i = y * w + x;
    if (!m[i]) { o[i] = BIG; continue; }
    let v = e[i];
    const y0 = y > 0 ? -1 : 0, y1 = y < h - 1 ? 1 : 0, x0 = x > 0 ? -1 : 0, x1 = x < w - 1 ? 1 : 0;
    for (let dy = y0; dy <= y1; dy++) for (let dx = x0; dx <= x1; dx++) {
      if (!square && dy && dx) continue;
      const u = e[i + dy * w + dx]; if (u < v) v = u;
    }
    o[i] = v;
  }
  return o;
}
// 形态学重建（8 邻接）：Vincent 的正反扫描 + 队列，结果等于反复「3×3 膨胀再和上限取小」到收敛
function reconstruct(marker, mask, w, h) {
  const N = w * h, J = Float32Array.from(marker);
  for (let i = 0; i < N; i++) if (J[i] > mask[i]) J[i] = mask[i];
  const nbF = [-w - 1, -w, -w + 1, -1], nbB = [w + 1, w, w - 1, 1];
  const ok = (i, d) => { const x = i % w, j = i + d, xj = j % w; return j >= 0 && j < N && Math.abs(xj - x) <= 1; };
  for (let i = 0; i < N; i++) { let v = J[i]; for (const d of nbF) if (ok(i, d) && J[i + d] > v) v = J[i + d]; J[i] = Math.min(v, mask[i]); }
  const q = [];
  for (let i = N - 1; i >= 0; i--) {
    let v = J[i]; for (const d of nbB) if (ok(i, d) && J[i + d] > v) v = J[i + d]; J[i] = Math.min(v, mask[i]);
    for (const d of nbB) if (ok(i, d) && J[i + d] < J[i] && J[i + d] < mask[i + d]) { q.push(i); break; }
  }
  const all = [-w - 1, -w, -w + 1, -1, 1, w - 1, w, w + 1];
  for (let qi = 0; qi < q.length; qi++) {
    const p = q[qi];
    for (const d of all) if (ok(p, d)) { const j = p + d;
      if (J[j] < J[p] && mask[j] !== J[j]) { J[j] = Math.min(J[p], mask[j]); q.push(j); } }
  }
  return J;
}
export function spotDelta(R, G, B, hair, w, h, radius = 8, edge = 6, keep = 60) {
  const N = w * h, BIG = 1e4, L = luma(R, G, B), Ls = gauss(L, w, h, 0.6), g = gradMag(L, w, h, 1.0);
  const m = erodeCross(hair, w, h); for (let i = 0; i < N; i++) if (!(g[i] < edge)) m[i] = 0;
  let e = new Float32Array(N); for (let i = 0; i < N; i++) e[i] = m[i] ? Ls[i] : BIG;
  for (let k = 0; k < radius; k++) e = greyErode(e, m, w, h, k % 2 === 0, BIG);
  const cur = new Float32Array(N), capv = new Float32Array(N);
  for (let i = 0; i < N; i++) { cur[i] = m[i] ? e[i] : -BIG; capv[i] = m[i] ? Ls[i] : -BIG; }
  const rec = reconstruct(cur, capv, w, h);
  const d = new Float32Array(N), mf = new Float32Array(N), dm = new Float32Array(N), Lm = new Float32Array(N);
  for (let i = 0; i < N; i++) {
    if (m[i]) { let v = Ls[i] - Math.min(rec[i], Ls[i]); const c = (1.5 * keep - v) / (0.5 * keep); v *= c < 0 ? 0 : c > 1 ? 1 : c; d[i] = v; }
    mf[i] = m[i]; dm[i] = d[i] * mf[i]; Lm[i] = L[i] * mf[i];
  }
  const cover = gauss(mf, w, h, 1.2), sp = gauss(dm, w, h, 1.2), lo = gauss(Lm, w, h, 2), mo = gauss(mf, w, h, 2);
  const out = new Float32Array(N);
  for (let i = 0; i < N; i++) {
    if (hair[i] && !m[i] && cover[i] > 0.05) {
      const local = lo[i] / Math.max(mo[i], 1e-3), fr = Math.min(1, Math.max(0, L[i] / Math.max(local, 1)));
      out[i] = sp[i] / Math.max(cover[i], 1e-3) * fr;
    } else out[i] = d[i];
  }
  return out;
}


// ---------- 第三步半：头发以外（皮肤、眼白这类淡色区域）也有同样的纹 ----------
function irisOut(mask, w, h, eyes, k = 0.62) {
  for (const [cy, cx, r] of eyes) {
    const rr = (k * r) ** 2, y0 = Math.max(0, Math.floor(cy - r)), y1 = Math.min(h - 1, Math.ceil(cy + r)), x0 = Math.max(0, Math.floor(cx - r)), x1 = Math.min(w - 1, Math.ceil(cx + r));
    for (let y = y0; y <= y1; y++) for (let x = x0; x <= x1; x++) if ((y - cy) ** 2 + (x - cx) ** 2 < rr) mask[y * w + x] = 0;
  }
}
// 要一起处理的地方：不是发色、不饱和（各种颜色的眼珠、衣服色块不碰）、不暗，虹膜圈不碰
export function otherDomain(R, G, B, w, h, hue, eyes, sat = 0.45, low = 100) {
  const N = w * h, hair = hairMask(R, G, B, w, h, hue, []), hd = l1dist(hair, w, h), dom = new Uint8Array(N);
  for (let i = 0; i < N; i++) {
    if (hd[i] <= 1) continue;
    const S = hsvOf(R[i], G[i], B[i])[1] / 255, L = R[i] * LW[0] + G[i] * LW[1] + B[i] * LW[2];
    dom[i] = S < sat && L > low ? 1 : 0;
  }
  irisOut(dom, w, h, eyes);
  return dom;
}
// 贴着线稿那一圈顺着线的方向抹匀：沿线一段亮一段暗（一串珠子）就是这里的纹。只沿到线的等距线走，不跨线。
export function edgeDelta(R, G, B, w, h, hue, eyes, o = {}) {
  const sigma = o.sigma ?? 8, reach = o.reach ?? 8, stepKeep = o.stepKeep ?? 14, cap = o.cap ?? 10, sat = o.sat ?? 0.45;
  const N = w * h, L = luma(R, G, B), hair = hairMask(R, G, B, w, h, hue, []), pale = new Uint8Array(N);
  for (let i = 0; i < N; i++) { if (hair[i]) continue; const [, S, V] = hsvOf(R[i], G[i], B[i]); pale[i] = S / 255 < sat || V / 255 < 0.5 ? 1 : 0; }
  irisOut(pale, w, h, eyes);
  const pl = new Uint8Array(N); let any = false; for (let i = 0; i < N; i++) if (pale[i] && L[i] > 120) { pl[i] = 1; any = true; }
  const ref = any ? median(L, pl) : 200;
  const dark = new Uint8Array(N); for (let i = 0; i < N; i++) dark[i] = L[i] < 0.55 * ref ? 1 : 0;
  const d2 = edt(dark, w, h, false), dist = new Float32Array(N); for (let i = 0; i < N; i++) dist[i] = Math.sqrt(d2[i]);
  const pd = l1dist(pl, w, h), m = new Uint8Array(N), mf = new Float32Array(N); let cnt = 0;
  for (let i = 0; i < N; i++) if (pale[i] && !dark[i] && dist[i] <= reach && pd[i] <= Math.trunc(reach)) { m[i] = 1; mf[i] = 1; cnt++; }
  if (!cnt) return new Float32Array(N);
  const wgt = new Float32Array(N); for (let i = 0; i < N; i++) { const v = (reach - dist[i]) / 3; wgt[i] = (v < 0 ? 0 : v > 1 ? 1 : v) * mf[i]; }
  const ds = gauss(dist, w, h, 1.0);
  const act = []; for (let i = 0; i < N; i++) if (m[i]) act.push(i);
  const nA = act.length, ty = new Float32Array(nA), tx = new Float32Array(nA), d0 = new Float32Array(nA), ay = new Int32Array(nA), ax = new Int32Array(nA);
  for (let k = 0; k < nA; k++) {
    const i = act[k], y = (i / w) | 0, x = i % w; ay[k] = y; ax[k] = x;
    const gy = y === 0 ? ds[i + w] - ds[i] : y === h - 1 ? ds[i] - ds[i - w] : (ds[i + w] - ds[i - w]) / 2;
    const gx = x === 0 ? ds[i + 1] - ds[i] : x === w - 1 ? ds[i] - ds[i - 1] : (ds[i + 1] - ds[i - 1]) / 2;
    const gn = Math.hypot(gx, gy) + 1e-6; tx[k] = -gy / gn; ty[k] = gx / gn; d0[k] = ds[i];
  }
  const bil = (A, cy, cx) => { cy = Math.min(Math.max(cy, 0), h - 1); cx = Math.min(Math.max(cx, 0), w - 1);
    const y0 = Math.floor(cy), x0 = Math.floor(cx), y1 = Math.min(y0 + 1, h - 1), x1 = Math.min(x0 + 1, w - 1), fy = cy - y0, fx = cx - x0;
    return (A[y0 * w + x0] * (1 - fx) + A[y0 * w + x1] * fx) * (1 - fy) + (A[y1 * w + x0] * (1 - fx) + A[y1 * w + x1] * fx) * fy; };
  const samp = [];
  for (const step of [1, 2]) {
    const pts = [];
    for (const sgn of [1, -1]) {
      const cyA = new Float32Array(nA), cxA = new Float32Array(nA), wv = new Float32Array(nA), ok = new Float32Array(nA);
      for (let k = 0; k < nA; k++) {
        const cy = ay[k] + sgn * step * ty[k], cx = ax[k] + sgn * step * tx[k];
        cyA[k] = cy; cxA[k] = cx; const ww = Math.fround(bil(mf, cy, cx)); wv[k] = ww;
        const wmin = step === 1 ? ww : Math.min(ww, Math.fround(bil(mf, ay[k] + sgn * ty[k], ax[k] + sgn * tx[k])));
        const same = Math.abs(Math.fround(bil(ds, cy, cx)) - d0[k]) < 0.35;
        ok[k] = wmin > 0.8 && same ? 1 : 0;
      }
      pts.push({ cyA, cxA, wv, ok });
    }
    samp.push(pts);
  }
  const comb = (F, sig, keep) => {
    const U = F.slice(), Um = new Float32Array(N), nu = new Float32Array(nA); let vr = 0, it = 0;
    while (vr < sig * sig) {
      const step = it < 4 ? 1 : 2;
      for (let i = 0; i < N; i++) Um[i] = U[i] * mf[i];
      for (let k = 0; k < nA; k++) {
        const cur = U[act[k]]; let num = cur, den = 1;
        for (const { cyA, cxA, wv, ok } of samp[step - 1]) {
          if (!ok[k]) continue;
          const v = Math.fround(bil(Um, cyA[k], cxA[k])) / Math.max(wv[k], 1e-3);
          const a = keep ? Math.exp(-0.5 * ((v - cur) / keep) ** 2) : 1;
          num += a * v; den += a;
        }
        nu[k] = num / den;
      }
      for (let k = 0; k < nA; k++) U[act[k]] = nu[k];
      vr += step * step * 2 / 3; it++;
    }
    return U;
  };
  const U = comb(L, sigma, stepKeep), d = new Float32Array(N);
  for (let i = 0; i < N; i++) d[i] = m[i] ? U[i] - L[i] : 0;
  const Bd = comb(d, 3 * sigma, 0);
  for (let i = 0; i < N; i++) {
    let v = m[i] ? d[i] - Bd[i] : 0;
    const f = (15 - Math.abs(v)) / 5; v *= f < 0 ? 0 : f > 1 ? 1 : f;           // 差 10 级以上的当画上去的高光，渐渐放手
    v = v < -cap ? -cap : v > cap ? cap : v; d[i] = v * wgt[i];
  }
  const a = gauss(d, w, h, 0.7), b = gauss(mf, w, h, 0.7);
  for (let i = 0; i < N; i++) d[i] = a[i] / Math.max(b[i], 1e-3) * mf[i];
  return d;
}

// ---------- 第四步：头发只改亮度的保边平滑 + 蓝噪声 ----------
export function guidedSelf(p, w, h, r, eps2) {
  const pp = new Float32Array(p.length); for (let i = 0; i < p.length; i++) pp[i] = p[i] * p[i];
  const m = box(p, w, h, r), v = box(pp, w, h, r), a = new Float32Array(p.length), b = new Float32Array(p.length);
  for (let i = 0; i < p.length; i++) { const vv = v[i] - m[i] * m[i]; a[i] = vv / (vv + eps2); b[i] = m[i] - a[i] * m[i]; }
  const ma = box(a, w, h, r), mb = box(b, w, h, r), out = new Float32Array(p.length);
  for (let i = 0; i < p.length; i++) out[i] = ma[i] * p[i] + mb[i];
  return out;
}
export function blueNoise(w, h, rand = Math.random) {
  const N = w * h, n = new Float32Array(N);
  for (let i = 0; i < N; i += 2) {
    const u = Math.max(rand(), 1e-12), v = rand(), r = Math.sqrt(-2 * Math.log(u));
    n[i] = r * Math.cos(2 * Math.PI * v); if (i + 1 < N) n[i + 1] = r * Math.sin(2 * Math.PI * v);
  }
  const lp = gauss(n, w, h, 1.0);
  for (let i = 0; i < N; i++) n[i] -= lp[i];
  const idx = new Uint32Array(N); for (let i = 0; i < N; i++) idx[i] = i;
  idx.sort((a, b) => n[a] - n[b]);
  const out = new Float32Array(N); for (let r = 0; r < N; r++) out[idx[r]] = (r + 0.5) / N - 0.5;
  return out;
}

// ---------- 整条流程（单线程版；页面里重的两步交给多个 Worker 分着算） ----------
export function editableMask(edge, alpha, w, h) {
  const ed = new Uint8Array(w * h);
  for (let i = 0; i < ed.length; i++) ed[i] = edge[i] < 12 ? 1 : 0;
  if (alpha) { const a = minFilter(alpha, w, h, 7); for (let i = 0; i < ed.length; i++) if (a[i] < 255) ed[i] = 0; }
  return ed;
}
export function minFilter(src, w, h, r) {           // minimum_filter(size=2r+1, mode nearest)
  const tmp = new Float32Array(w * h), out = new Float32Array(w * h);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) { let v = Infinity; for (let t = -r; t <= r; t++) { const xx = Math.min(w - 1, Math.max(0, x + t)); v = Math.min(v, src[y * w + xx]); } tmp[y * w + x] = v; }
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) { let v = Infinity; for (let t = -r; t <= r; t++) { const yy = Math.min(h - 1, Math.max(0, y + t)); v = Math.min(v, tmp[yy * w + x]); } out[y * w + x] = v; }
  return out;
}
// 圆形邻域最大值（maximum_filter, footprint x²+y²≤r²）：每一行先按该行的半宽做一维滑动最大，再竖着取
function discMax(a, w, h, r) {
  const hws = [], rowMax = new Map();
  for (let dy = -r; dy <= r; dy++) { const hw = Math.floor(Math.sqrt(r * r - dy * dy) + 1e-9); hws.push(hw); if (!rowMax.has(hw)) rowMax.set(hw, null); }
  for (const hw of rowMax.keys()) {
    const o = new Float32Array(w * h);
    for (let y = 0; y < h; y++) {
      const b = y * w;
      for (let x = 0; x < w; x++) { let v = -Infinity; const x0 = Math.max(0, x - hw), x1 = Math.min(w - 1, x + hw); for (let t = x0; t <= x1; t++) if (a[b + t] > v) v = a[b + t]; o[b + x] = v; }
    }
    rowMax.set(hw, o);
  }
  const out = new Float32Array(w * h).fill(-Infinity);
  for (let k = 0; k < hws.length; k++) {
    const dy = k - r, m = rowMax.get(hws[k]);
    for (let y = Math.max(0, -dy); y < Math.min(h, h - dy); y++) { const s = (y + dy) * w, b = y * w; for (let x = 0; x < w; x++) if (m[s + x] > out[b + x]) out[b + x] = m[s + x]; }
  }
  return out;
}
// 保护画的高光（同 hair_destripe.hilite_gate）：改动的峰值 lo 级以内照改，到 hi 级渐渐放手，再大不动；
// blobs：一块块的改动（去亮斑）按整块取峰值，免得只保住高光中间、边上削成一圈
export const HILITE = [12, 20, 4], SMOOTH_GATE = [6, 12, 7];
export function hiliteGate(d, w, h, lo = HILITE[0], hi = HILITE[1], r = HILITE[2], blobs = false) {
  const N = w * h, a = new Float32Array(N);
  for (let i = 0; i < N; i++) a[i] = Math.abs(d[i]);
  const peak = discMax(a, w, h, r);
  if (blobs) {
    const lab = new Int32Array(N), stack = new Int32Array(N), cm = [0];
    let n = 0;
    for (let s = 0; s < N; s++) {
      if (a[s] <= 1 || lab[s]) continue;
      n++; let top = 0, mx = 0; stack[top++] = s; lab[s] = n; const members = [];
      while (top) {
        const i = stack[--top]; members.push(i); if (a[i] > mx) mx = a[i];
        const y = (i / w) | 0, x = i - y * w;
        for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
          const yy = y + dy, xx = x + dx; if (yy < 0 || yy >= h || xx < 0 || xx >= w) continue;
          const j = yy * w + xx; if (a[j] > 1 && !lab[j]) { lab[j] = n; stack[top++] = j; }
        }
      }
      for (const i of members) if (mx > peak[i]) peak[i] = mx;
    }
  }
  const out = new Float32Array(N);
  for (let i = 0; i < N; i++) out[i] = d[i] * Math.min(1, Math.max(0, (hi - peak[i]) / (hi - lo)));
  return out;
}
// 画的头发亮面/暗部（同 hair_destripe.shine_keep）：比周围头发（31 像素内平均）亮 lo 级以上的点不许压暗、暗 lo 级以上的不许提亮，hi 级以上完全不动
export const SHINE = [8, 14, 1, 31];
export function shineKeep(R, G, B, hair, w, h, lo = SHINE[0], hi = SHINE[1], r = SHINE[2], size = SHINE[3]) {
  const N = w * h, L = luma(R, G, B), wf = new Float32Array(N), lw = new Float32Array(N);
  for (let i = 0; i < N; i++) { wf[i] = hair[i] ? 1 : 0; lw[i] = L[i] * wf[i]; }
  const num = box(lw, w, h, (size - 1) / 2), den = box(wf, w, h, (size - 1) / 2);
  const dev = new Float32Array(N), neg = new Float32Array(N);
  for (let i = 0; i < N; i++) { dev[i] = (L[i] - num[i] / Math.max(den[i], 1e-3)) * wf[i]; neg[i] = -dev[i]; }
  const up = discMax(dev, w, h, r), dn = discMax(neg, w, h, r), kd = new Float32Array(N), kl = new Float32Array(N);
  for (let i = 0; i < N; i++) {
    kd[i] = 1 - Math.min(1, Math.max(0, (up[i] - lo) / (hi - lo)));
    kl[i] = 1 - Math.min(1, Math.max(0, (dn[i] - lo) / (hi - lo)));
  }
  return [kd, kl];
}
export function applyKeep(d, keep) {
  const out = new Float32Array(d.length), [kd, kl] = keep;
  for (let i = 0; i < d.length; i++) out[i] = d[i] < 0 ? d[i] * kd[i] : d[i] * kl[i];
  return out;
}
// 第一步之后的部分：rgb 是去波纹后的三平面
export function afterClean(rgb, w, h, hue, eyes, alpha = null, opt = {}) {
  let [R, G, B] = rgb.map((c) => c.slice());
  const N = w * h, tm = {};
  let t = Date.now();
  const hair = hairMask(R, G, B, w, h, hue, eyes);
  if (alpha) { const a = minFilter(alpha, w, h, 4); for (let i = 0; i < N; i++) if (a[i] < 255) hair[i] = 0; }
  const hne = hairNearEyes(R, G, B, w, h, hue, eyes);
  const keep = shineKeep(R, G, B, hair, w, h);
  tm.mask = Date.now() - t; t = Date.now();
  const d = applyKeep(hiliteGate(stripeDelta(R, G, B, hne, w, h, opt), w, h), keep);
  for (let i = 0; i < N; i++) { R[i] += d[i]; G[i] += d[i]; B[i] += d[i]; }
  tm.stripe = Date.now() - t; t = Date.now();
  const sp = hiliteGate(spotDelta(R, G, B, hair, w, h), w, h, ...HILITE, true);
  for (let i = 0; i < N; i++) sp[i] = -sp[i];
  const spk = applyKeep(sp, keep);
  for (let i = 0; i < N; i++) sp[i] = -spk[i];
  for (let i = 0; i < N; i++) { R[i] -= sp[i]; G[i] -= sp[i]; B[i] -= sp[i]; }
  tm.spot = Date.now() - t; t = Date.now();
  if (opt.others !== false) {                       // 皮肤、眼白：窄条梳 → 压窄软亮斑 → 贴线那圈沿线抹匀
    const dom = otherDomain(R, G, B, w, h, hue, eyes);
    const o1raw = stripeDelta(R, G, B, dom, w, h, { sigma: 10, line: 0.75 });
    const R1 = R.map((v, i) => v + o1raw[i]), G1 = G.map((v, i) => v + o1raw[i]), B1 = B.map((v, i) => v + o1raw[i]);
    const o1 = hiliteGate(o1raw, w, h), o2 = hiliteGate(spotDelta(R1, G1, B1, dom, w, h, 6, 6, 12), w, h, ...HILITE, true);
    for (let i = 0; i < N; i++) { const s = o1[i] - o2[i]; R[i] += s; G[i] += s; B[i] += s; }
    const e = edgeDelta(R, G, B, w, h, hue, eyes);
    for (let i = 0; i < N; i++) { R[i] += e[i]; G[i] += e[i]; B[i] += e[i]; }
    tm.other = Date.now() - t; t = Date.now();
  }
  const L = luma(R, G, B), hm = hairMask(R, G, B, w, h, hue, eyes), hf = new Float32Array(N);
  for (let i = 0; i < N; i++) hf[i] = hm[i];
  const wm = gauss(hf, w, h, 1.5), gs = guidedSelf(L, w, h, 7, 144);
  for (let i = 0; i < N; i++) gs[i] -= L[i];
  const gg = applyKeep(hiliteGate(gs, w, h, ...SMOOTH_GATE), keep);
  for (let i = 0; i < N; i++) { const s = gg[i] * wm[i]; R[i] += s; G[i] += s; B[i] += s; }
  tm.guided = Date.now() - t;
  return { rgb: [R, G, B], stripe: d, spot: sp, hair, keep, guided: gg, tm };
}
export function cleanFull(R, G, B, w, h, alpha = null) {
  const edge = edgeStrength(R, G, B, w, h), ed = editableMask(edge, alpha, w, h);
  const base = patches(R, G, B, edge, w, h);
  for (let i = 0; i < w * h; i++) if (!ed[i]) { base[0][i] = R[i]; base[1][i] = G[i]; base[2][i] = B[i]; }
  const Lb = luma(base[0], base[1], base[2]), conf = lumaConf(edge, ed);
  const { corr, tot } = lumaBins(Lb, conf, w, h, 9, LUMA_CENTERS);
  return lumaApply(base, conf, corr, tot, ed, [R, G, B]);
}
export function dither(rgb, w, h, rand) {
  const dn = blueNoise(w, h, rand), out = new Uint8ClampedArray(w * h * 4);
  for (let i = 0; i < w * h; i++) {
    for (let c = 0; c < 3; c++) { const v = Math.floor(rgb[c][i] + 0.5 + dn[i]); out[i * 4 + c] = v < 0 ? 0 : v > 255 ? 255 : v; }
    out[i * 4 + 3] = 255;
  }
  return out;
}
