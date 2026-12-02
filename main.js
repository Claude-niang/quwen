// 页面：传图 → 点头发（可选标眼睛）→ 去纹 → 下载
import * as E from "./engine.js?v=01f7a898bc";
import { makePool, run } from "./pool.js?v=01f7a898bc";

const $ = (id) => document.getElementById(id);
const MAXPX = 4.2e6;                      // 再大就先缩小：一张图要开二三十个同样大小的数组
const st = { img: null, name: "", hueC: null, tol: 30, eyes: [], mode: "hair", mask: null, busy: false, url: null };
const pick = $("pick"), pctx = pick.getContext("2d");
let base = null;                          // 原图画在一张离屏画布上，选头发时叠遮罩用

document.querySelectorAll("[data-rot]").forEach((el) => el.style.setProperty("--rot", el.dataset.rot));
const say = (t, img) => { $("hostSay").textContent = t; if (img) $("hostImg").src = `assets/${img}.webp`; };

// ---------- 读图 ----------
async function load(file) {
  if (!file || st.busy) return;
  if (!/^image\//.test(file.type)) { say("这个不是图片，换一张 PNG 或 JPG。", "claude_think"); return; }
  let bmp;
  try { bmp = await createImageBitmap(file, { colorSpaceConversion: "none", premultiplyAlpha: "none" }); }
  catch { say("这张图打不开，换一张试试。", "claude_think"); return; }
  let w = bmp.width, h = bmp.height, note = "";
  if (w * h > MAXPX) { const s = Math.sqrt(MAXPX / (w * h)); w = Math.round(w * s); h = Math.round(h * s); note = `（太大，先缩到 ${w}×${h}）`; }
  const cv = document.createElement("canvas"); cv.width = w; cv.height = h;
  const cx = cv.getContext("2d", { willReadFrequently: true }); cx.imageSmoothingQuality = "high"; cx.drawImage(bmp, 0, 0, w, h);
  const px = cx.getImageData(0, 0, w, h).data, N = w * h;
  const R = new Float32Array(N), G = new Float32Array(N), B = new Float32Array(N), A = new Float32Array(N);
  let opaque = true;
  for (let i = 0; i < N; i++) { R[i] = px[i * 4]; G[i] = px[i * 4 + 1]; B[i] = px[i * 4 + 2]; A[i] = px[i * 4 + 3]; if (A[i] < 255) opaque = false; }
  st.img = { w, h, R, G, B, alpha: opaque ? null : A }; st.name = file.name.replace(/\.[^.]+$/, "") || "图片";
  st.hueC = null; st.eyes = []; st.mask = null; base = cv;
  $("fileInfo").textContent = `${w}×${h}${note}`;
  $("step2").hidden = false; $("step3").hidden = true; $("goBtn").disabled = true; $("prog").hidden = true;
  $("pickInfo").textContent = "";
  setMode("hair"); draw();
  say("点一下头发。点到的那种颜色会亮起来，亮的地方就是我要梳的。", "claude_teach");
  $("step2").scrollIntoView({ behavior: "smooth", block: "start" });
}
$("file").addEventListener("change", (e) => load(e.target.files[0]));
const drop = $("drop");
["dragenter", "dragover"].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.add("over"); }));
["dragleave", "drop"].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.remove("over"); }));
drop.addEventListener("drop", (e) => load(e.dataTransfer.files[0]));
window.addEventListener("paste", (e) => { const f = [...(e.clipboardData?.files || [])].find((x) => x.type.startsWith("image/")); if (f) load(f); });

// ---------- 选头发 / 标眼睛 ----------
const hueRange = () => [(st.hueC - st.tol + 360) % 360, (st.hueC + st.tol) % 360];
function remask() {
  const { w, h, R, G, B } = st.img;
  st.mask = st.hueC == null ? null : E.hairMask(R, G, B, w, h, hueRange(), st.eyes.map(eyeCircle));
}
const eyeR = () => +$("eyeSize").value / 100 * Math.min(st.img.w, st.img.h);
const eyeCircle = (e) => [e.y, e.x, eyeR()];
function draw() {
  if (!st.img) return;
  const { w, h } = st.img, box = pick.parentElement.getBoundingClientRect();
  const maxH = Math.min(window.innerHeight * 0.62, 760), s = Math.min(box.width / w, maxH / h), dpr = window.devicePixelRatio || 1;
  pick.style.width = `${w * s}px`; pick.style.height = `${h * s}px`;
  pick.width = Math.round(w * s * dpr); pick.height = Math.round(h * s * dpr);
  const k = pick.width / w;
  pctx.imageSmoothingQuality = "high"; pctx.drawImage(base, 0, 0, pick.width, pick.height);
  if (st.mask) {
    // 没选中的地方压暗，选中的头发保持原色，看起来就是「亮起来」
    const mc = document.createElement("canvas"); mc.width = w; mc.height = h;
    const md = mc.getContext("2d"), id = md.createImageData(w, h);
    for (let i = 0; i < w * h; i++) if (!st.mask[i]) { id.data[i * 4] = 20; id.data[i * 4 + 1] = 14; id.data[i * 4 + 2] = 10; id.data[i * 4 + 3] = 175; }
    md.putImageData(id, 0, 0); pctx.drawImage(mc, 0, 0, pick.width, pick.height);
  }
  pctx.lineWidth = 2.5 * dpr;
  for (const e of st.eyes) {
    pctx.beginPath(); pctx.arc(e.x * k, e.y * k, eyeR() * k, 0, Math.PI * 2);
    pctx.strokeStyle = "#ff8a3d"; pctx.setLineDash([7 * dpr, 5 * dpr]); pctx.stroke(); pctx.setLineDash([]);
  }
}
function setMode(m) {
  st.mode = m;
  document.querySelectorAll("[data-mode]").forEach((b) => { const on = b.dataset.mode === m; b.classList.toggle("on", on); b.setAttribute("aria-checked", on); });
  $("eyeSizeRow").hidden = m !== "eye" && !st.eyes.length;
}
document.querySelectorAll("[data-mode]").forEach((b) => b.addEventListener("click", () => {
  setMode(b.dataset.mode);
  if (b.dataset.mode === "eye") say("点一下两只眼睛的中心，我绕开眼珠。垂在眼睛前面的头发、眼睛周围的皮肤照样梳。", "claude_read");
}));
pick.addEventListener("click", (e) => {
  if (!st.img || st.busy) return;
  const r = pick.getBoundingClientRect(), x = (e.clientX - r.left) / r.width * st.img.w, y = (e.clientY - r.top) / r.height * st.img.h;
  if (st.mode === "eye") {
    st.eyes.push({ x, y }); if (st.eyes.length > 2) st.eyes.shift();
    $("undoEye").hidden = false; $("eyeSizeRow").hidden = false;
    remask(); draw(); return;
  }
  // 取点击处 5×5 的中位颜色算色相
  const { w, h, R, G, B } = st.img, hs = [];
  for (let dy = -2; dy <= 2; dy++) for (let dx = -2; dx <= 2; dx++) {
    const xx = Math.min(w - 1, Math.max(0, Math.round(x) + dx)), yy = Math.min(h - 1, Math.max(0, Math.round(y) + dy)), i = yy * w + xx;
    hs.push(E.hsvOf(R[i], G[i], B[i]));
  }
  hs.sort((a, b) => a[2] - b[2]);
  const [H, S, V] = hs[12];
  if (S / 255 <= 0.25 || V / 255 <= 0.25) {
    say(V / 255 <= 0.25 ? "这里太暗了，可能点在线稿上。换一处头发点点看。" : "这里颜色太淡，选不出来。换一处颜色浓一点的头发点。", "claude_think");
    return;
  }
  st.hueC = H * 360 / 255; remask(); draw();
  const n = st.mask.reduce((a, v) => a + v, 0), pct = (n / (w * h) * 100).toFixed(0);
  $("pickInfo").textContent = `选中 ${pct}%`;
  $("goBtn").disabled = false;
  say("亮起来的是头发，皮肤、眼白我会另外一起梳。衣服或背景也亮了，把颜色范围调小；最好切到「标眼睛」点一下两只眼睛，眼珠我一点不碰。", "claude_show");
});
$("undoEye").addEventListener("click", () => { st.eyes = []; $("undoEye").hidden = true; setMode(st.mode); remask(); draw(); });
$("tol").addEventListener("input", (e) => { st.tol = +e.target.value; $("tolOut").textContent = `±${st.tol}°`; if (st.hueC != null) { remask(); draw(); } });
$("eyeSize").addEventListener("input", () => { if (st.eyes.length) { remask(); draw(); } });
window.addEventListener("resize", () => draw());

// ---------- 去纹 ----------
$("goBtn").addEventListener("click", async () => {
  if (st.busy || st.hueC == null) return;
  st.busy = true; $("goBtn").disabled = true; $("prog").hidden = false; $("step3").hidden = true;
  say("梳着呢，电脑上二十秒左右，手机上会久一点。", "claude_think");
  const t0 = performance.now(), n = Math.max(1, Math.min(6, (navigator.hardwareConcurrency || 4) - 1)), pool = makePool(n);
  try {
    const { w, h } = st.img;
    const px = await run(pool, st.img, hueRange(), st.eyes.map(eyeCircle), (t, p) => { $("progText").textContent = t; $("progBar").style.width = `${p * 100}%`; });
    const cv = document.createElement("canvas"); cv.width = w; cv.height = h;
    cv.getContext("2d").putImageData(new ImageData(px, w, h), 0, 0);
    const blob = await new Promise((r) => cv.toBlob(r, "image/png"));
    if (st.url) URL.revokeObjectURL(st.url);
    st.url = URL.createObjectURL(blob);
    $("outImg").src = st.url; $("saveBtn").href = st.url; $("saveBtn").download = `${st.name}_去纹.png`;
    $("doneInfo").textContent = `用了 ${((performance.now() - t0) / 1000).toFixed(0)} 秒`;
    $("step3").hidden = false; $("prog").hidden = true;
    say("梳好了，下载就行。", "claude_cheer");
    $("step3").scrollIntoView({ behavior: "smooth", block: "start" });
  } catch (err) {
    console.error(err);
    say("算到一半出错了。图太大的话手机可能内存不够，换电脑试试。", "claude_think");
    $("progText").textContent = "出错了";
  } finally {
    pool.close(); st.busy = false; $("goBtn").disabled = false;
  }
});
$("againBtn").addEventListener("click", () => { $("file").value = ""; $("file").click(); });

