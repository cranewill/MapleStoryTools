const fs = require('fs');
const cvmod = require('/tmp/test_cv.js');

function onReady(cb){
  if (global.cv && global.cv.Mat) return cb(global.cv);
  if (cvmod && cvmod.Mat) { global.cv = cvmod; return cb(global.cv); }
  if (cvmod && typeof cvmod.then === 'function') { cvmod.then(m=>{global.cv=m; cb(m);}); return; }
  let n=0;
  const t=setInterval(()=>{ n++;
    if (global.cv && global.cv.Mat){ clearInterval(t); cb(global.cv); }
    else if (n>1200){ clearInterval(t); console.log('timeout'); process.exit(1);} },50);
}

function loadTemplates(p){
  const buf=fs.readFileSync(p); const n=buf.readUInt32LE(0); const out=[];
  for(let i=0;i<n;i++){ const b=4+i*12;
    out.push({w:buf.readUInt32LE(b),h:buf.readUInt32LE(b+4),
              data:new Uint8Array(buf.buffer,buf.byteOffset+buf.readUInt32LE(b+8),
                                  buf.readUInt32LE(b)*buf.readUInt32LE(b+4))}); }
  return out;
}

onReady((cv)=>{
  const tpls = loadTemplates('/tmp/tpl_raw.bin');
  const full = tpls[0], samp = tpls[1];
  console.log(`模板: 整窗 ${full.w}x${full.h}, 示例区 ${samp.w}x${samp.h}`);

  const PH=684, X0=0.194,X1=0.811,Y0=0.672,Y1=0.886;
  const G8=[0.50,0.57,0.64,0.71,0.78,0.85,0.92,0.99];

  // 造场景 1920x1080
  const W=1920,H=1080;
  const scene=new Uint8Array(W*H);
  let seed=12345; const rnd=()=>{seed=(seed*1103515245+12345)&0x7fffffff;return seed/0x7fffffff;};
  for(let i=0;i<scene.length;i++) scene[i]=180+Math.floor(rnd()*40);
  const s=0.8, pScale=(H*s)/PH;
  const pw=Math.round(full.w*pScale), ph=Math.round(full.h*pScale);
  const px=Math.round((W-pw)/2), py=Math.round((H-ph)/2);
  for(let y=0;y<ph;y++)for(let x=0;x<pw;x++){
    const sx=Math.min(full.w-1,Math.floor(x/pScale)), sy=Math.min(full.h-1,Math.floor(y/pScale));
    scene[(py+y)*W+(px+x)]=full.data[sy*full.w+sx];
  }
  console.log(`场景 ${W}x${H}, 弹窗贴于 (${px},${py}) 尺寸 ${pw}x${ph}`);

  function locate(sceneArr, W, H, baseW){
    const bw=Math.min(baseW,W), k=bw/W, bh=Math.round(H*k);
    // 缩放画面
    let src = cv.matFromArray(H, W, cv.CV_8UC1, sceneArr);
    let small = new cv.Mat();
    cv.resize(src, small, new cv.Size(bw,bh), 0,0, cv.INTER_AREA);
    src.delete();

    let best={score:-1,x:0,y:0,frac:0};
    for(const fr of G8){
      const sc=(bh*fr)/PH;
      const tw=Math.round(samp.w*sc), th=Math.round(samp.h*sc);
      if(tw<8||th<4||tw>bw||th>bh) continue;
      let t=new cv.Mat();
      let tsrc=cv.matFromArray(samp.h,samp.w,cv.CV_8UC1,samp.data);
      cv.resize(tsrc,t,new cv.Size(tw,th),0,0,cv.INTER_AREA);
      tsrc.delete();
      let res=new cv.Mat();
      cv.matchTemplate(small,t,res,cv.TM_CCOEFF_NORMED);
      const mm=cv.minMaxLoc(res);
      if(mm.maxVal>best.score) best={score:mm.maxVal,x:mm.maxLoc.x,y:mm.maxLoc.y,frac:fr};
      t.delete(); res.delete();
    }
    small.delete();
    const sc=(bh*best.frac)/PH;
    const fullW=(samp.w*sc)/(X1-X0), fullH=(samp.h*sc)/(Y1-Y0);
    return {score:best.score, frac:best.frac,
      bbox:[Math.round((best.x-X0*fullW)/k), Math.round((best.y-Y0*fullH)/k),
            Math.round(fullW/k), Math.round(fullH/k)]};
  }

  function iou(a,b){
    const x1=Math.max(a[0],b[0]),y1=Math.max(a[1],b[1]);
    const x2=Math.min(a[0]+a[2],b[0]+b[2]),y2=Math.min(a[1]+a[3],b[1]+b[3]);
    const i=Math.max(0,x2-x1)*Math.max(0,y2-y1);
    return i/(a[2]*a[3]+b[2]*b[3]-i);
  }

  console.log('\n=== baseW 权衡（OpenCV.js 版）===');
  console.log('baseW |  正向分   IoU     耗时ms    fps');
  for(const baseW of [240,320,400,480,640]){
    let r;
    const t0=Date.now(); const N=5;
    for(let i=0;i<N;i++) r=locate(scene,W,H,baseW);
    const ms=(Date.now()-t0)/N;
    console.log(`${String(baseW).padStart(5)} | ${r.score.toFixed(4)}  ${iou(r.bbox,[px,py,pw,ph]).toFixed(3)}  `+
      `${ms.toFixed(1).padStart(7)}  ${(1000/ms).toFixed(1)}`);
  }

  // 负样本
  console.log('\n=== 负样本 ===');
  const neg=new Uint8Array(W*H);
  for(let i=0;i<neg.length;i++) neg[i]=180+Math.floor(rnd()*40);
  for(const baseW of [320,480]){
    const r=locate(neg,W,H,baseW);
    console.log(`  baseW=${baseW}: 最高分 ${r.score.toFixed(4)}`);
  }
  process.exit(0);
});
