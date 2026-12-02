// 计算线程：主线程把活分成几块，每块发给一个 Worker
import * as E from "./engine.js?v=01f7a898bc";
import * as F from "./flatten.js?v=01f7a898bc";

self.onmessage = (e) => {
  const { id, op, a } = e.data;
  try {
    let res, tr = [];
    if (op === "edge") {
      res = E.edgeStrength(a.R, a.G, a.B, a.w, a.h); tr = [res.buffer];
    } else if (op === "patches") {
      res = E.patches(a.R, a.G, a.B, a.edge, a.w, a.h, a.y0, a.y1); tr = res.map((p) => p.buffer);
    } else if (op === "luma") {
      res = E.lumaBins(a.Lb, a.conf, a.w, a.h, 9, a.centers); tr = [res.corr.buffer, res.tot.buffer];
    } else if (op === "after") {
      const r = E.afterClean(a.rgb, a.w, a.h, a.hue, a.eyes, a.alpha);
      res = { rgb: r.rgb, tm: r.tm }; tr = r.rgb.map((p) => p.buffer);
    } else if (op === "field") {
      res = F.fieldRows(a.L, a.line, a.w, a.h, a.y0, a.y1, a.need); tr = [res.buffer];
    } else if (op === "fieldRows") {
      res = F.fieldRowList(a.L, a.line, a.w, a.h, a.rows, a.need); tr = [res.buffer];
    } else if (op === "fit") {
      res = F.fitWindows(a.L, a.R, a.valid, a.w, a.h, a.rows); tr = [res.buffer];
    } else if (op === "finish") {
      const r = E.afterClean(a.rgb, a.w, a.h, a.hue, a.eyes, a.alpha);
      const px = E.dither(r.rgb, a.w, a.h);
      if (a.alpha) for (let i = 0; i < a.w * a.h; i++) px[i * 4 + 3] = a.alpha[i];
      res = { px, tm: r.tm }; tr = [px.buffer];
    }
    self.postMessage({ id, res }, tr);
  } catch (err) {
    self.postMessage({ id, err: String(err && err.stack || err) });
  }
};
