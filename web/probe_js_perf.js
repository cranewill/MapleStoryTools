/**
 * Web 版可行性验证：纯 JS 实现检测流水线，测量真实性能。
 *
 * 目标：回答两个决定架构的问题
 *   Q1 纯 JS 的归一化互相关(NCC)模板匹配，速度够不够 3~5 fps？
 *   Q2 完整定位流水线（粗搜 + 精修）在 JS 里要多久？
 *
 * 算法与 Python 版完全一致（见 src/detector/core.py）：
 *   画面缩到 base_w → 多尺度搜索「示例图区」→ 反推整窗 bbox
 */
const fs = require('fs');
const path = require('path');
const { execSync } = require('child_process');

const ROOT = '/Users/hawaii/MyProjects/MapleStoryTools';

// ---------- 从裸二进制加载模板（由 /tmp/dump_tpl.py 导出）----------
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

// ---------- 图像缩放（双线性，与 OpenCV INTER_AREA 近似）----------
function resizeGray(src, sw, sh, dw, dh) {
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

// ---------- NCC 模板匹配（归一化互相关）----------
/**
 * 返回 {score, x, y}
 * 用积分图加速均值与方差计算，避免每次 O(T) 遍历模板。
 */
function matchTemplateNCC(img, iw, ih, tpl, tw, th, stride = 1) {
  // --- 预计算模板统计量 ---
  const tn = tw * th;
  let tSum = 0, tSumSq = 0;
  for (let i = 0; i < tn; i++) {
    const v = tpl[i];
    tSum += v;
    tSumSq += v * v;
  }
  const tMean = tSum / tn;
  const tVar = tSumSq / tn - tMean * tMean;
  const tVarSqrt = Math.sqrt(Math.max(tVar, 1e-6));

  // 模板去均值，供后续点积使用
  const tZero = new Float32Array(tn);
  for (let i = 0; i < tn; i++) tZero[i] = tpl[i] - tMean;

  // --- 图像积分图（用于 O(1) 求窗口均值/方差）---
  const W1 = iw + 1;
  const sum = new Float64Array(W1 * (ih + 1));
  const sumSq = new Float64Array(W1 * (ih + 1));
  for (let y = 0; y < ih; y++) {
    let rs = 0, rsq = 0;
    for (let x = 0; x < iw; x++) {
      const v = img[y * iw + x];
      rs += v;
      rsq += v * v;
      const idx = (y + 1) * W1 + (x + 1);
      sum[idx] = sum[y * W1 + (x + 1)] + rs;
      sumSq[idx] = sumSq[y * W1 + (x + 1)] + rsq;
    }
  }

  const maxY = ih - th;
  const maxX = iw - tw;
  let best = -1, bestX = 0, bestY = 0;

  for (let y = 0; y <= maxY; y += stride) {
    for (let x = 0; x <= maxX; x += stride) {
      // O(1) 取窗口和与平方和
      const a = y * W1 + x;
      const b = y * W1 + (x + tw);
      const c = (y + th) * W1 + x;
      const d = (y + th) * W1 + (x + tw);
      const s = sum[d] - sum[b] - sum[c] + sum[a];
      const sq = sumSq[d] - sumSq[b] - sumSq[c] + sumSq[a];

      const mean = s / tn;
      const variance = sq / tn - mean * mean;
      if (variance <= 1e-6) continue; // 平坦区域，跳过
      const varSqrt = Math.sqrt(variance);

      // 点积部分仍需 O(T)
      let dot = 0;
      for (let ty = 0; ty < th; ty++) {
        const iRow = (y + ty) * iw + x;
        const tRow = ty * tw;
        for (let tx = 0; tx < tw; tx++) {
          dot += (img[iRow + tx] - mean) * tZero[tRow + tx];
        }
      }
      const score = dot / (tn * varSqrt * tVarSqrt);
      if (score > best) {
        best = score;
        bestX = x;
        bestY = y;
      }
    }
  }
  return { score: best, x: bestX, y: bestY };
}

// ---------- 完整定位流水线 ----------
function locateFrame(frameGray, fw, fh, tplSamples, baseW = 480,
                    fracs = null, opts = {}) {
  const { SW, SH, data: sampData } = tplSamples;
  const PH = 684; // 弹窗标准高度

  // 1) 缩放画面
  const bw = Math.min(baseW, fw);
  const k = bw / fw;
  const bh = Math.round(fh * k);
  const small = resizeGray(frameGray, fw, fh, bw, bh);

  // 2) 多尺度搜索
  const grid = fracs || [0.50, 0.57, 0.64, 0.71, 0.78, 0.85, 0.92, 0.99];
  let best = { score: -1, x: 0, y: 0, frac: 0 };

  for (const fr of grid) {
    const sc = (bh * fr) / PH;
    const tw = Math.round(SW * sc);
    const th = Math.round(SH * sc);
    if (tw < 12 || th < 6 || tw > bw || th > bh) continue;

    const tpl = resizeGray(sampData, SW, SH, tw, th);
    const r = matchTemplateNCC(small, bw, bh, tpl, tw, th, 1);
    if (r.score > best.score) {
      best = { score: r.score, x: r.x, y: r.y, frac: fr };
    }
  }

  // 3) 反推 bbox
  const X0 = 0.194, X1 = 0.811, Y0 = 0.672, Y1 = 0.886;
  const sc = (bh * best.frac) / PH;
  const fullW = (SW * sc) / (X1 - X0);
  const fullH = (SH * sc) / (Y1 - Y0);
  const bx = (best.x - X0 * fullW) / k;
  const by = (best.y - Y0 * fullH) / k;

  return {
    score: best.score,
    frac: best.frac,
    bbox: [Math.round(bx), Math.round(by),
           Math.round(fullW / k), Math.round(fullH / k)],
    smallSize: [bw, bh],
  };
}

// ---------- 主测试 ----------
function main() {
  console.log('='.repeat(60));
  console.log('Web 版 JS 可行性验证');
  console.log('='.repeat(60));

  const tpls = loadTemplates('/tmp/tpl_raw.bin');
  const tplFull = tpls[0];
  const tplSamp = tpls[1];
  console.log(`模板 整窗  : ${tplFull.w}x${tplFull.h}`);
  console.log(`模板 示例区: ${tplSamp.w}x${tplSamp.h}`);

  // 构造 1920x1080 场景：把弹窗贴到带纹理的背景上
  const W = 1920, H = 1080;
  const frame = new Uint8Array(W * H);
  // 背景：带噪声的中间调
  let seed = 12345;
  const rnd = () => { seed = (seed * 1103515245 + 12345) & 0x7fffffff; return seed / 0x7fffffff; };
  for (let i = 0; i < frame.length; i++) frame[i] = 40 + Math.floor(rnd() * 40);

  // 贴弹窗（占画面高度 80%）
  const pScale = (H * 0.8) / tplFull.h;
  const pw = Math.round(tplFull.w * pScale);
  const ph = Math.round(tplFull.h * pScale);
  const px = Math.round((W - pw) / 2);
  const py = Math.round((H - ph) / 2);
  for (let y = 0; y < ph; y++) {
    for (let x = 0; x < pw; x++) {
      const sx = Math.min(tplFull.w - 1, Math.floor(x / pScale));
      const sy = Math.min(tplFull.h - 1, Math.floor(y / pScale));
      frame[(py + y) * W + (px + x)] = tplFull.data[sy * tplFull.w + sx];
    }
  }
  console.log(`\n测试场景  : ${W}x${H}，弹窗贴于 (${px},${py}) 尺寸 ${pw}x${ph}`);

  // --- 单尺度性能 ---
  console.log('\n[性能] 单尺度 NCC 匹配：');
  const bw = 480, k = bw / W, bh = Math.round(H * k);
  const small = resizeGray(frame, W, H, bw, bh);
  const grid = [0.50, 0.57, 0.64, 0.71, 0.78, 0.85, 0.92, 0.99];
  const PH = 684;

  for (const fr of [0.64, 0.78, 0.92]) {
    const sc = (bh * fr) / PH;
    const tw = Math.round(tplSamp.w * sc), th = Math.round(tplSamp.h * sc);
    const tpl = resizeGray(tplSamp.data, tplSamp.w, tplSamp.h, tw, th);
    // 预热
    matchTemplateNCC(small, bw, bh, tpl, tw, th, 1);
    const t0 = process.hrtime.bigint();
    const N = 3;
    for (let i = 0; i < N; i++) matchTemplateNCC(small, bw, bh, tpl, tw, th, 1);
    const ms = Number(process.hrtime.bigint() - t0) / 1e6 / N;
    console.log(`  frac=${fr} 画面${bw}x${bh} 模板${tw}x${th} -> ${ms.toFixed(1)} ms`);
  }

  // --- 完整流水线 ---
  console.log('\n[性能] 完整定位流水线（8 档粗搜）：');
  locateFrame(frame, W, H, tplSamp); // 预热
  const t1 = process.hrtime.bigint();
  const R = 5;
  let last = null;
  for (let i = 0; i < R; i++) last = locateFrame(frame, W, H, tplSamp);
  const totalMs = Number(process.hrtime.bigint() - t1) / 1e6 / R;
  console.log(`  平均 ${totalMs.toFixed(1)} ms/帧  =>  ${(1000 / totalMs).toFixed(1)} fps`);
  console.log(`  结果 score=${last.score.toFixed(4)} frac=${last.frac}`);
  console.log(`  bbox 预测 = [${last.bbox}]`);
  console.log(`  bbox 真值 = [${px},${py},${pw},${ph}]`);

  // IoU
  const [ax, ay, aw, ah] = last.bbox;
  const x1 = Math.max(ax, px), y1 = Math.max(ay, py);
  const x2 = Math.min(ax + aw, px + pw), y2 = Math.min(ay + ah, py + ph);
  const inter = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
  const iou = inter / (aw * ah + pw * ph - inter);
  console.log(`  bbox IoU  = ${iou.toFixed(4)}`);

  // --- 负样本 ---
  console.log('\n[负样本] 无弹窗时应低分：');
  const noPopup = new Uint8Array(W * H);
  for (let i = 0; i < noPopup.length; i++) noPopup[i] = 40 + Math.floor(rnd() * 40);
  const t2 = process.hrtime.bigint();
  const negR = locateFrame(noPopup, W, H, tplSamp);
  const negMs = Number(process.hrtime.bigint() - t2) / 1e6;
  console.log(`  score=${negR.score.toFixed(4)}  耗时 ${negMs.toFixed(1)} ms`);

  console.log('\n' + '='.repeat(60));
  const ok = last.score > 0.6 && negR.score < 0.4;
  console.log(ok ? '✅ 可行性验证通过' : '❌ 需要调整');
  console.log('='.repeat(60));
}

main();
