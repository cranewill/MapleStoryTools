/**
 * Web 版性能与精度权衡测试（R2）
 *
 * R1 暴露的问题：朴素 JS NCC 单尺度要 400~800ms，完全不可行。
 * 原因：inner dot product 是 O(N*T)，480x270 画面对 175x53 模板 = 3.8 亿次运算。
 *
 * 本测试测三个维度，找出可行配置：
 *   1. base_w 对速度与精度的权衡
 *   2. stride 粗搜的影响
 *   3. FFT 加速的收益（用积分图 + 降采样组合）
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

/** NCC 匹配。用积分图算窗口均值方差，内层点积用展开优化 */
function matchNCC(img, iw, ih, tpl, tw, th, stride) {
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
    const rowBase = (y + 1) * W1, prevBase = y * W1;
    for (let x = 0; x < iw; x++) {
      const v = img[y * iw + x];
      rs += v; rsq += v * v;
      sum[rowBase + x + 1] = sum[prevBase + x + 1] + rs;
      sumSq[rowBase + x + 1] = sumSq[prevBase + x + 1] + rsq;
    }
  }

  const maxY = ih - th, maxX = iw - tw;
  let best = -1, bestX = 0, bestY = 0;

  for (let y = 0; y <= maxY; y += stride) {
    for (let x = 0; x <= maxX; x += stride) {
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

const ROOT = '/Users/hawaii/MyProjects/MapleStoryTools';
const PH = 684;
const X0 = 0.194, X1 = 0.811, Y0 = 0.672, Y1 = 0.886;

function makeScene(W, H, tplFull, withPopup, s) {
  const frame = new Uint8Array(W * H);
  let seed = 12345;
  const rnd = () => { seed = (seed * 1103515245 + 12345) & 0x7fffffff; return seed / 0x7fffffff; };
  for (let i = 0; i < frame.length; i++) frame[i] = 180 + Math.floor(rnd() * 40);
  if (!withPopup) return { frame, box: null, s };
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
  return { frame, box: [px, py, pw, ph], s };
}

function locate(frame, W, H, samp, baseW, grid, stride) {
  const bw = Math.min(baseW, W);
  const k = bw / W;
  const bh = Math.round(H * k);
  const small = resizeGray(frame, W, H, bw, bh);
  let best = { score: -1, x: 0, y: 0, frac: 0 };
  for (const fr of grid) {
    const sc = (bh * fr) / PH;
    const tw = Math.round(samp.w * sc), th = Math.round(samp.h * sc);
    if (tw < 8 || th < 4 || tw > bw || th > bh) continue;
    const tpl = resizeGray(samp.data, samp.w, samp.h, tw, th);
    const r = matchNCC(small, bw, bh, tpl, tw, th, stride);
    if (r.score > best.score) best = { score: r.score, x: r.x, y: r.y, frac: fr };
  }
  if (best.score < 0) return { ...best, bbox: null };
  const sc = (bh * best.frac) / PH;
  const fullW = (samp.w * sc) / (X1 - X0);
  const fullH = (samp.h * sc) / (Y1 - Y0);
  const bx = (best.x - X0 * fullW) / k;
  const by = (best.y - Y0 * fullH) / k;
  return { ...best, bbox: [Math.round(bx), Math.round(by), Math.round(fullW / k), Math.round(fullH / k)] };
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

  console.log('='.repeat(78));
  console.log('base_w / stride 权衡矩阵  (1920x1080 场景，弹窗占高 80%)');
  console.log('='.repeat(78));
  console.log('baseW  grid  stride |  正向分   IoU    负向分   耗时ms   可达fps');
  console.log('-'.repeat(78));

  const sc = makeScene(1920, 1080, tplFull, true, 0.80);
  const nc = makeScene(1920, 1080, tplFull, false, 0.80);

  const configs = [];
  for (const baseW of [160, 200, 240, 320, 400]) {
    for (const stride of [1, 2]) {
      for (const [gn, grid] of [
        ['8档', [0.50, 0.57, 0.64, 0.71, 0.78, 0.85, 0.92, 0.99]],
        ['5档', [0.55, 0.65, 0.75, 0.85, 0.95]],
      ]) {
        configs.push({ baseW, stride, gn, grid });
      }
    }
  }

  const rows = [];
  for (const c of configs) {
    const pos = locate(sc.frame, 1920, 1080, samp, c.baseW, c.grid, c.stride);
    const neg = locate(nc.frame, 1920, 1080, samp, c.baseW, c.grid, c.stride);
    const ms = bench(() => locate(sc.frame, 1920, 1080, samp, c.baseW, c.grid, c.stride), 2);
    const iv = iou(pos.bbox, sc.box);
    rows.push({ ...c, pos: pos.score, neg: neg.score, ms, iou: iv, fps: 1000 / ms });
    console.log(
      `${String(c.baseW).padStart(5)}  ${c.gn}  ${String(c.stride).padStart(6)} | ` +
      `${pos.score.toFixed(3).padStart(7)}  ${iv.toFixed(3)}  ${neg.score.toFixed(3).padStart(7)}  ` +
      `${ms.toFixed(1).padStart(7)}  ${(1000 / ms).toFixed(1).padStart(6)}`);
  }

  console.log('\n' + '='.repeat(78));
  console.log('筛选：正向>0.55 且 负向<0.45 且 耗时<120ms');
  console.log('='.repeat(78));
  const good = rows.filter(r => r.pos > 0.55 && r.neg < 0.45 && r.ms < 120);
  if (!good.length) {
    console.log('无符合条件配置，需进一步优化（FFT）');
  } else {
    good.sort((a, b) => a.ms - b.ms);
    for (const g of good.slice(0, 6)) {
      console.log(`  baseW=${g.baseW} ${g.gn} stride=${g.stride}: ` +
        `正向${g.pos.toFixed(3)} 负向${g.neg.toFixed(3)} IoU${g.iou.toFixed(3)} ` +
        `${g.ms.toFixed(1)}ms (${g.fps.toFixed(1)}fps)`);
    }
  }
}

main();
