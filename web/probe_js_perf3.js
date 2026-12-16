/**
 * R3：两级定位 —— 低分辨率粗搜 + 局部高分辨率精修
 *
 * 思路（与 Python 版一致）：
 *   粗搜：baseW=160/200, stride=2  → 约 15~66ms，定位大体位置与尺度
 *   精修：只在预测位置附近的小 ROI 内，用更高分辨率搜索 2~3 个尺度
 *         因为 ROI 小，所以即使分辨率高也不慢
 *
 * 目标：找回被降采样损失的精度，同时保持 <150ms。
 */
const fs = require('fs');

function loadTemplates(binPath) {
  const buf = fs.readFileSync(binPath);
  const n = buf.readUInt32LE(0);
  const out = [];
  for (let i = 0; i < n; i++) {
    const base = 4 + i * 12;
    const w = buf.readUInt32LE(base);
    const h = buf.readUInt32LE(base + 4);
    const off = buf.readUInt32LE(base + 8);
    out.push({ w, h, data: new Uint8Array(buf.buffer, buf.byteOffset + off, w * h) });
  }
  return out;
}

function resizeGray(src, sw, sh, dw, dh) {
  if (dw === sw && dh === sh) return src;
  const dst = new Uint8Array(dw * dh);
  const xr = sw / dw, yr = sh / dh;
  for (let y = 0; y < dh; y++) {
    const sy = Math.min(sh - 1, (y + 0.5) * yr - 0.5);
    const y0 = Math.max(0, Math.floor(sy));
    const y1 = Math.min(sh - 1, y0 + 1);
    const wy = sy - y0;
    for (let x = 0; x < dw; x++) {
      const sx = Math.min(sw - 1, (x + 0.5) * xr - 0.5);
      const x0 = Math.max(0, Math.floor(sx));
      const x1 = Math.min(sw - 1, x0 + 1);
      const wx = sx - x0;
      const v00 = src[y0 * sw + x0], v01 = src[y0 * sw + x1];
      const v10 = src[y1 * sw + x0], v11 = src[y1 * sw + x1];
      const top = v00 + (v01 - v00) * wx;
      const bot = v10 + (v11 - v10) * wx;
      dst[y * dw + x] = top + (bot - top) * wy;
    }
  }
  return dst;
}

const cache = new Map();
function scaledTpl(samp, tw, th) {
  const key = `${samp.w}_${tw}x${th}`;
  let t = cache.get(key);
  if (!t) { t = resizeGray(samp.data, samp.w, samp.h, tw, th); cache.set(key, t); }
  return t;
}

function matchNCC(img, iw, ih, tpl, tw, th, stride, roi) {
  const tn = tw * th;
  let tSum = 0, tSumSq = 0;
  for (let i = 0; i < tn; i++) { const v = tpl[i]; tSum += v; tSumSq += v * v; }
  const tMean = tSum / tn;
  const tVarSqrt = Math.sqrt(Math.max(tSumSq / tn - tMean * tMean, 1e-6));
  const tZero = new Float32Array(tn);
  for (let i = 0; i < tn; i++) tZero[i] = tpl[i] - tMean;

  const W1 = iw + 1;
  const sum = new Float64Array(W1 * (ih + 1));
  const sumSq = new Float64Array(W1 * (ih + 1));
  for (let y = 0; y < ih; y++) {
    let rs = 0, rsq = 0;
    const rb = (y + 1) * W1, pb = y * W1;
    for (let x = 0; x < iw; x++) {
      const v = img[y * iw + x];
      rs += v; rsq += v * v;
      sum[rb + x + 1] = sum[pb + x + 1] + rs;
      sumSq[rb + x + 1] = sumSq[pb + x + 1] + rsq;
    }
  }

  const y0 = roi ? Math.max(0, roi[1]) : 0;
  const x0 = roi ? Math.max(0, roi[0]) : 0;
  const y1 = roi ? Math.min(ih - th, roi[1] + roi[3]) : ih - th;
  const x1 = roi ? Math.min(iw - tw, roi[0] + roi[2]) : iw - tw;

  let best = -1, bestX = 0, bestY = 0;
  for (let y = y0; y <= y1; y += stride) {
    for (let x = x0; x <= x1; x += stride) {
      const a = y * W1 + x, b = y * W1 + x + tw;
      const c = (y + th) * W1 + x, d = (y + th) * W1 + x + tw;
      const s = sum[d] - sum[b] - sum[c] + sum[a];
      const sq = sumSq[d] - sumSq[b] - sumSq[c] + sumSq[a];
      const mean = s / tn;
      const variance = sq / tn - mean * mean;
      if (variance <= 1.0) continue;
      const varSqrt = Math.sqrt(variance);
      let dot = 0;
      for (let ty = 0; ty < th; ty++) {
        const iRow = (y + ty) * iw + x;
        const tRow = ty * tw;
        for (let tx = 0; tx < tw; tx++) {
          dot += (img[iRow + tx] - mean) * tZero[tRow + tx];
        }
      }
      const score = dot / (tn * varSqrt * tVarSqrt);
      if (score > best) { best = score; bestX = x; bestY = y; }
    }
  }
  return { score: best, x: bestX, y: bestY };
}

const PH = 684;
const X0 = 0.194, X1 = 0.811, Y0 = 0.672, Y1 = 0.886;
const G8 = [0.50, 0.57, 0.64, 0.71, 0.78, 0.85, 0.92, 0.99];

function toBBox(best, k, samp) {
  const sc = (best.bh * best.frac) / PH;
  const fullW = (samp.w * sc) / (X1 - X0);
  const fullH = (samp.h * sc) / (Y1 - Y0);
  return {
    bbox: [Math.round((best.x - X0 * fullW) / k),
           Math.round((best.y - Y0 * fullH) / k),
           Math.round(fullW / k), Math.round(fullH / k)],
    frac: best.frac,
  };
}

/** 两级定位 */
function locateTwoStage(frame, W, H, samp, opt = {}) {
  const coarseW = opt.coarseW ?? 200;
  const coarseStride = opt.coarseStride ?? 2;
  const fineW = opt.fineW ?? 480;
  const fineGridN = opt.fineGridN ?? 3;

  // ---- 阶段 1：粗搜 ----
  const bw = Math.min(coarseW, W), k = bw / W, bh = Math.round(H * k);
  const small = resizeGray(frame, W, H, bw, bh);
  let best = { score: -1, x: 0, y: 0, frac: 0, bh };
  for (const fr of G8) {
    const sc = (bh * fr) / PH;
    const tw = Math.round(samp.w * sc), th = Math.round(samp.h * sc);
    if (tw < 8 || th < 4 || tw > bw || th > bh) continue;
    const r = matchNCC(small, bw, bh, scaledTpl(samp, tw, th), tw, th, coarseStride);
    if (r.score > best.score) best = { score: r.score, x: r.x, y: r.y, frac: fr, bh };
  }
  if (best.score < (opt.gate ?? 0.35)) {
    return { score: best.score, bbox: null, stage: 'coarse', ms: 0 };
  }

  // ---- 阶段 2：高分辨率局部精修 ----
  const fw = Math.min(fineW, W), fk = fw / W, fh = Math.round(H * fk);
  const fine = resizeGray(frame, W, H, fw, fh);

  // 预测位置（fine 坐标系）
  const predX = Math.round(best.x / k * fk);
  const predY = Math.round(best.y / k * fk);
  const sc0 = (fh * best.frac) / PH;
  const halfW = Math.ceil(samp.w * sc0 / 2);
  const halfH = Math.ceil(samp.h * sc0 / 2);
  const pad = Math.max(12, Math.round(halfW * 0.15));
  const roi = [predX - halfW - pad, predY - halfH - pad,
               2 * halfW + 2 * pad, 2 * halfH + 2 * pad];

  // 尺度候选：粗搜结果附近
  const cand = [];
  for (let d = -fineGridN; d <= fineGridN; d++) {
    const f = best.frac + d * 0.02;
    if (f > 0.35 && f < 1.0) cand.push(Number(f.toFixed(3)));
  }

  let fb = { score: -1, x: 0, y: 0, frac: best.frac, bh: fh };
  for (const fr of cand) {
    const sc = (fh * fr) / PH;
    const tw = Math.round(samp.w * sc), th = Math.round(samp.h * sc);
    if (tw < 8 || th < 4 || tw > fw || th > fh) continue;
    const r = matchNCC(fine, fw, fh, scaledTpl(samp, tw, th), tw, th, 1, roi);
    if (r.score > fb.score) fb = { score: r.score, x: r.x, y: r.y, frac: fr, bh: fh };
  }
  if (fb.score < 0) return { score: best.score, bbox: null, stage: 'refine-fail', ms: 0 };

  const out = toBBox(fb, fk, samp);
  return { score: Math.max(fb.score, best.score), bbox: out.bbox, frac: out.frac, stage: 'fine' };
}

function makeScene(W, H, tplFull, withPopup, s, bgVal = 180) {
  const frame = new Uint8Array(W * H);
  let seed = 12345;
  const rnd = () => { seed = (seed * 1103515245 + 12345) & 0x7fffffff; return seed / 0x7fffffff; };
  for (let i = 0; i < frame.length; i++) frame[i] = bgVal + Math.floor(rnd() * 40);
  if (!withPopup) return { frame, box: null };
  const pScale = (H * s) / PH;
  const pw = Math.round(tplFull.w * pScale), ph = Math.round(tplFull.h * pScale);
  const px = Math.round((W - pw) / 2), py = Math.round((H - ph) / 2);
  for (let y = 0; y < ph; y++) {
    for (let x = 0; x < pw; x++) {
      const sx = Math.min(tplFull.w - 1, Math.floor(x / pScale));
      const sy = Math.min(tplFull.h - 1, Math.floor(y / pScale));
      frame[(py + y) * W + (px + x)] = tplFull.data[sy * tplFull.w + sx];
    }
  }
  return { frame, box: [px, py, pw, ph] };
}

function iou(a, b) {
  if (!a || !b) return 0;
  const x1 = Math.max(a[0], b[0]), y1 = Math.max(a[1], b[1]);
  const x2 = Math.min(a[0] + a[2], b[0] + b[2]), y2 = Math.min(a[1] + a[3], b[1] + b[3]);
  const i = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
  return i / (a[2] * a[3] + b[2] * b[3] - i);
}

function bench(fn, n = 3) {
  fn();
  const t0 = process.hrtime.bigint();
  for (let i = 0; i < n; i++) fn();
  return Number(process.hrtime.bigint() - t0) / 1e6 / n;
}

function main() {
  const tpls = loadTemplates('/tmp/tpl_raw.bin');
  const tplFull = tpls[0], samp = tpls[1];

  const configs = [
    { coarseW: 160, coarseStride: 4, fineW: 240 },
    { coarseW: 160, coarseStride: 6, fineW: 240 },
    { coarseW: 200, coarseStride: 4, fineW: 240 },
    { coarseW: 200, coarseStride: 4, fineW: 320 },
    { coarseW: 200, coarseStride: 6, fineW: 320 },
    { coarseW: 240, coarseStride: 4, fineW: 320 },
  ];

  for (const [W, H] of [[1920, 1080], [1366, 768]]) {
    console.log('\n' + '='.repeat(80));
    console.log(`分辨率 ${W}x${H}`);
    console.log('='.repeat(80));
    console.log('config                              | 正向  IoU   负向   耗时ms   fps');
    console.log('-'.repeat(80));

    for (const c of configs) {
      let posSum = 0, iouSum = 0, nPos = 0;
      for (const f of [0.60, 0.70, 0.80, 0.90]) {
        const sc = makeScene(W, H, tplFull, true, f);
        const r = locateTwoStage(sc.frame, W, H, samp, c);
        posSum += r.score; iouSum += iou(r.bbox, sc.box); nPos++;
      }
      const nc = makeScene(W, H, tplFull, false, 0.8);
      const nr = locateTwoStage(nc.frame, W, H, samp, c);

      const sc80 = makeScene(W, H, tplFull, true, 0.80);
      const ms = bench(() => locateTwoStage(sc80.frame, W, H, samp, c), 3);

      const label = `c${c.coarseW}/s${c.coarseStride}/f${c.fineW}`;
      console.log(
        `${label.padEnd(35)} | ${(posSum / nPos).toFixed(3)} ${(iouSum / nPos).toFixed(3)} ` +
        `${nr.score.toFixed(3)} ${ms.toFixed(1).padStart(7)} ${(1000 / ms).toFixed(1).padStart(6)}`);
    }
  }
}

main();
