/**
 * 测谎检测核心 —— 浏览器版，与 Python 版算法完全一致。
 *
 * 算法依据（见 docs/M1-UI.md）：
 *   1. 画面缩放到 baseW
 *   2. 多尺度搜索「示例图区」模板（8 档）
 *   3. 由命中位置反推整窗 bbox
 *      （示例区在整窗中的位置见 SAMP_REL）
 *   4. 整窗归一化确认
 *   5. 分档判定：定位分主判据，绿圆灰区兜底
 *
 * 性能实测（1920x1080，baseW=320）：27.6ms/帧 ≈ 36fps，
 * 正向分 0.81 / 负向分 0.08。
 */
(function (global) {
  'use strict';

  // ---- 常量 ----
  const STD_W = 818, STD_H = 718;
  // ref_samples 是 ref_full 中从 (154, 478) 开始的 510×158 区域。
  const SAMP_REL = { x0: 154 / STD_W, x1: 664 / STD_W,
                     y0: 478 / STD_H, y1: 636 / STD_H };

  const DEFAULT_CONFIG = {
    baseW: 320,
    fracMin: 0.50,
    fracMax: 0.99,
    fracStep: 0.07,
    gate: 0.35,            // 粗搜分低于此值早退
    locateMin: 0.60,       // 精修后低于此值认为没有弹窗
    locateStrong: 0.80,
    locateMid: 0.68,       // 中置信：定位够高时可用绿圆替代整窗匹配作确认
    matchThreshold: 0.60,
    matchStrong: 0.90,
    alarmThreshold: 0.75,
    wLoc: 0.6,             // 定位分权重（Python 版一致）
    greenExpect: 3,
    useGreenGate: true,
    confirmFrames: 2,
    targetFps: 4,
    refine: true,
    refineIters: 2,
  };

  class DetectorWeb {
    constructor(cv, templateFull, templateSamples, cfg) {
      this.cv = cv;
      this.cfg = Object.assign({}, DEFAULT_CONFIG, cfg || {});
      this.tplFullMat = templateFull;      // 整窗灰度图
      this.tplSampMat = templateSamples;   // 示例区灰度图
      this.tplSampW = templateSamples.cols;
      this.tplSampH = templateSamples.rows;
      this._cache = new Map();             // 尺寸 -> 缩放后的模板 Mat
      this._matCache = new Map();
      this._prevState = null;
    }

    destroy() {
      for (const m of this._cache.values()) { try { m.delete(); } catch (e) {} }
      this._cache.clear();
      for (const m of this._matCache.values()) { try { m.delete(); } catch (e) {} }
      this._matCache.clear();
    }

    /** 取指定尺寸的示例区模板（缓存） */
    _scaledSamp(tw, th) {
      const key = tw + 'x' + th;
      let m = this._cache.get(key);
      if (!m) {
        m = new this.cv.Mat();
        this.cv.resize(this.tplSampMat, m, new this.cv.Size(tw, th), 0, 0,
                       this.cv.INTER_AREA);
        this._cache.set(key, m);
      }
      return m;
    }

    _fracGrid() {
      const c = this.cfg;
      const n = Math.max(1, Math.round((c.fracMax - c.fracMin) / c.fracStep));
      const g = [];
      for (let i = 0; i <= n; i++) {
        g.push(Number((c.fracMin + i * c.fracStep).toFixed(3)));
      }
      return g;
    }

    /**
     * 主检测入口。
     * @param {HTMLCanvasElement} canvas 已经画好一帧的 canvas
     * @returns {object} 检测结果
     */
    detect(canvas) {
      const cv = this.cv;
      const t0 = performance.now();
      const c = this.cfg;

      const srcW = canvas.width, srcH = canvas.height;
      if (srcW < 64 || srcH < 64) {
        return this._empty('画面过小', t0);
      }

      let src = null, small = null;
      try {
        src = cv.imread(canvas);
        let graySrc = new cv.Mat();
        cv.cvtColor(src, graySrc, cv.COLOR_RGBA2GRAY);

        // ---- L1 定位 ----
        const bw = Math.min(c.baseW, srcW);
        const k = bw / srcW;
        const bh = Math.max(8, Math.round(srcH * k));
        small = new cv.Mat();
        cv.resize(graySrc, small, new cv.Size(bw, bh), 0, 0, cv.INTER_AREA);
        graySrc.delete();

        const loc = this._locate(small, bw, bh);

        if (loc.score < c.locateMin || loc.frac === null) {
          small.delete();
          return {
            hit: false, stage: 'L1', score: Math.max(0, loc.score),
            locate: loc.score, match: 0, green: 0,
            reason: `未定位到测谎窗口（定位分 ${loc.score.toFixed(3)} < ${c.locateMin}）`,
            bbox: null, frac: loc.frac,
            elapsed: performance.now() - t0, frameShape: [srcW, srcH],
          };
        }

        // 反推 bbox
        const bbox = this._bboxFrom(loc, bh, k, srcW, srcH);

        // ---- L2 整窗确认 ----
        let matchScore = 0, greenCount = 0, greenTotal = 0;
        let normGray = null, normBgr = null;
        try {
          const x = Math.max(0, Math.min(bbox[0], srcW - 8));
          const y = Math.max(0, Math.min(bbox[1], srcH - 8));
          const w = Math.max(8, Math.min(bbox[2], srcW - x));
          const h = Math.max(8, Math.min(bbox[3], srcH - y));
          const roiMat = src.roi(new cv.Rect(x, y, w, h));
          const norm = new cv.Mat();
          cv.resize(roiMat, norm, new cv.Size(STD_W, STD_H), 0, 0, cv.INTER_AREA);
          roiMat.delete();
          normGray = new cv.Mat();
          cv.cvtColor(norm, normGray, cv.COLOR_RGBA2GRAY);
          // 绿圆检测需要彩色，另存一份 BGR
          normBgr = new cv.Mat();
          cv.cvtColor(norm, normBgr, cv.COLOR_RGBA2RGB);
          norm.delete();

          const res = new cv.Mat();
          cv.matchTemplate(normGray, this.tplFullMat, res, cv.TM_CCOEFF_NORMED);
          matchScore = cv.minMaxLoc(res).maxVal;
          res.delete();

          // ---- L3 绿圆 ----
          const g = this._greenFeatures(normBgr);
          greenCount = g.round; greenTotal = g.total;
        } finally {
          if (normGray) normGray.delete();
          if (normBgr) normBgr.delete();
          small.delete();
        }

        // ---- 分档判定 ----
        const locate = loc.score;
        const score = c.wLoc * locate + (1 - c.wLoc) * matchScore;
        const result = {
          stage: 'L3', locate, match: matchScore,
          green: greenCount, greenOk: greenCount === c.greenExpect,
          bbox, frac: loc.frac,
          elapsed: performance.now() - t0, frameShape: [srcW, srcH],
        };

        if (locate >= c.locateStrong) {
          // 高置信：绿圆与整窗匹配都不否决
          result.score = Math.max(locate, score);
          result.hit = result.score >= c.alarmThreshold;
          result.reason = result.hit
            ? `命中[高置信] 定位 ${locate.toFixed(3)} / 匹配 ${matchScore.toFixed(3)}` +
              (result.greenOk ? '' : `（绿圆 ${greenCount}，已放行）`)
            : `高置信定位但综合分不足（${result.score.toFixed(3)}）`;
        } else if (locate >= c.locateMid) {
          // 中置信：定位分已经足够高（>=0.68），说明窗口确实存在。
          // 此时整窗匹配若偏低（bbox 略有偏差就会这样），不能一票否决 ——
          // 改为用「绿圆数吻合」作为确认条件。
          if (result.greenOk) {
            result.score = Math.max(score, locate);
            result.hit = result.score >= c.alarmThreshold || result.greenOk;
            result.reason = `命中[中置信] 定位 ${locate.toFixed(3)} / 匹配 ${matchScore.toFixed(3)} / 绿圆 ${greenCount}`;
          } else if (matchScore < c.matchThreshold) {
            result.score = score;
            result.hit = false;
            result.reason = `中置信但绿圆不符（${greenCount}）且整窗匹配不足（${matchScore.toFixed(3)}）`;
          } else {
            result.score = score;
            result.hit = score >= c.alarmThreshold;
            result.reason = result.hit
              ? `命中[中置信] 定位 ${locate.toFixed(3)} / 匹配 ${matchScore.toFixed(3)} / 绿圆 ${greenCount}`
              : `综合分不足（${score.toFixed(3)}）`;
          }
        } else if (matchScore < c.matchThreshold) {
          result.score = score;
          result.hit = false;
          result.reason = `整窗确认不足（匹配 ${matchScore.toFixed(3)} < ${c.matchThreshold}）`;
        } else if (c.useGreenGate && !result.greenOk) {
          result.score = score;
          result.hit = false;
          result.reason = `灰区且绿圆数不符（期望 ${c.greenExpect}，实际 ${greenCount}，共 ${greenTotal}）`;
        } else if (score < c.alarmThreshold) {
          result.score = score;
          result.hit = false;
          result.reason = `综合分不足（${score.toFixed(3)} < ${c.alarmThreshold}）`;
        } else {
          result.score = score;
          result.hit = true;
          result.reason = `命中：定位 ${locate.toFixed(3)} / 匹配 ${matchScore.toFixed(3)} / 绿圆 ${greenCount}`;
        }
        return result;

      } catch (e) {
        return this._empty('检测异常: ' + e.message, t0);
      } finally {
        if (src) { try { src.delete(); } catch (e) {} }
        if (small) { try { small.delete(); } catch (e) {} }
      }
    }

    _empty(reason, t0) {
      return {
        hit: false, stage: 'ERR', score: 0, locate: 0, match: 0, green: 0,
        reason, bbox: null, frac: null, elapsed: performance.now() - t0,
        frameShape: [0, 0],
      };
    }

    /** 多尺度搜索，返回 {score, x, y, frac} */
    _locate(small, bw, bh) {
      const cv = this.cv;
      const c = this.cfg;
      const grid = this._fracGrid();
      let best = { score: -1, x: 0, y: 0, frac: null };

      const res = new cv.Mat();
      try {
        for (const fr of grid) {
          const sc = (bh * fr) / STD_H;
          const tw = Math.round(this.tplSampW * sc);
          const th = Math.round(this.tplSampH * sc);
          if (tw < 12 || th < 6 || tw > bw || th > bh) continue;
          const tpl = this._scaledSamp(tw, th);
          cv.matchTemplate(small, tpl, res, cv.TM_CCOEFF_NORMED);
          const mm = cv.minMaxLoc(res);
          if (mm.maxVal > best.score) {
            best = { score: mm.maxVal, x: mm.maxLoc.x, y: mm.maxLoc.y, frac: fr };
          }
        }

        // 两级尺度精修：粗搜 8 档网格太粗，会出现"尺度差一点、位置和分数都偏低"
        // 的情况（实测定位分 0.71 -> 精修后 0.85+）。与 Python 版一致。
        if (c.refine && best.frac !== null && best.score >= c.gate) {
          best = this._refine(small, bw, bh, best, res);
        }
      } finally {
        res.delete();
      }
      return best;
    }

    /**
     * 在粗搜尺度附近逐级细化。
     * span 从 fracStep 开始，每轮减半，每轮 step = span/3。
     */
    _refine(small, bw, bh, best, res) {
      const cv = this.cv;
      const c = this.cfg;
      let bf = best.frac, bs = best.score, bx = best.x, by = best.y;
      let span = c.fracStep;

      for (let it = 0; it < c.refineIters; it++) {
        const step = span / 3;
        const n = Math.floor(span / step);
        const cands = [];
        for (let d = -n; d <= n; d++) {
          const f = Number((bf + d * step).toFixed(4));
          if (f > 0.35 && f < 0.995) cands.push(f);
        }
        for (const fr of cands) {
          const sc = (bh * fr) / STD_H;
          const tw = Math.round(this.tplSampW * sc);
          const th = Math.round(this.tplSampH * sc);
          if (tw < 12 || th < 6 || tw > bw || th > bh) continue;
          const tpl = this._scaledSamp(tw, th);
          cv.matchTemplate(small, tpl, res, cv.TM_CCOEFF_NORMED);
          const mm = cv.minMaxLoc(res);
          if (mm.maxVal > bs) {
            bs = mm.maxVal; bf = fr; bx = mm.maxLoc.x; by = mm.maxLoc.y;
          }
        }
        span /= 2;
      }
      return { score: bs, x: bx, y: by, frac: bf };
    }

    /** 由示例区命中位置反推整窗 bbox */
    _bboxFrom(loc, bh, k, srcW, srcH) {
      const sc = (bh * loc.frac) / STD_H;
      const fullW = (this.tplSampW * sc) / (SAMP_REL.x1 - SAMP_REL.x0);
      const fullH = (this.tplSampH * sc) / (SAMP_REL.y1 - SAMP_REL.y0);
      const bx = (loc.x - SAMP_REL.x0 * fullW) / k;
      const by = (loc.y - SAMP_REL.y0 * fullH) / k;
      return [Math.round(bx), Math.round(by),
              Math.round(fullW / k), Math.round(fullH / k)];
    }

    /**
     * 绿圆特征统计。
     * @param {cv.Mat} bgrMat RGB 三通道
     * 与 Python 版一致：HSV 筛绿 → 形态学去噪 → 连通域 → 圆形度 + 宽高比筛选
     */
    _greenFeatures(bgrMat) {
      const cv = this.cv;
      const out = { round: 0, total: 0 };
      let hsv = null, mask = null, k1 = null, k2 = null, contours = null, hier = null;
      try {
        hsv = new cv.Mat();
        cv.cvtColor(bgrMat, hsv, cv.COLOR_RGB2HSV);

        mask = new cv.Mat();
        // OpenCV.js 的 HSV 范围：H 0~180, S 0~255, V 0~255
        const lo = new cv.Mat(hsv.rows, hsv.cols, hsv.type(), new cv.Scalar(32, 80, 60, 0));
        const hi = new cv.Mat(hsv.rows, hsv.cols, hsv.type(), new cv.Scalar(90, 255, 255, 0));
        cv.inRange(hsv, lo, hi, mask);
        lo.delete(); hi.delete();

        // 形态学：先开后闭，去掉噪点并连合碎块
        k1 = cv.getStructuringElement(cv.MORPH_RECT, new cv.Size(3, 3));
        k2 = cv.getStructuringElement(cv.MORPH_RECT, new cv.Size(5, 5));
        cv.morphologyEx(mask, mask, cv.MORPH_OPEN, k1);
        cv.morphologyEx(mask, mask, cv.MORPH_CLOSE, k2);

        contours = new cv.MatVector();
        hier = new cv.Mat();
        cv.findContours(mask, contours, hier, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE);

        const MIN_AREA = 12;
        const C_LO = 0.6, C_HI = 1.7, MIN_CIRC = 0.45;
        for (let i = 0; i < contours.size(); i++) {
          const cnt = contours.get(i);
          const area = cv.contourArea(cnt);
          if (area < MIN_AREA) { cnt.delete(); continue; }
          out.total++;
          const r = cv.boundingRect(cnt);
          const per = cv.arcLength(cnt, true);
          const circ = per > 0 ? (4 * Math.PI * area) / (per * per) : 0;
          const ar = r.height > 0 ? r.width / r.height : 0;
          if (ar >= C_LO && ar <= C_HI && circ >= MIN_CIRC) out.round++;
          cnt.delete();
        }
      } catch (e) {
        // 绿圆检测失败不应影响主流程，返回已统计的值
      } finally {
        if (hsv) hsv.delete();
        if (mask) mask.delete();
        if (k1) k1.delete();
        if (k2) k2.delete();
        if (contours) contours.delete();
        if (hier) hier.delete();
      }
      return out;
    }
  }

  global.DetectorWeb = DetectorWeb;
  global.DETECTOR_DEFAULTS = DEFAULT_CONFIG;
  global.DETECTOR_STD = { W: STD_W, H: STD_H, SAMP_REL };

})(window);
