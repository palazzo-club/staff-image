/* Palazzo portrait alignment – drop-in replacement for the existing index.html.
   All portrait pixels are processed locally; only the model/runtime are downloaded. */
(() => {
  'use strict';
  const $ = id => document.getElementById(id);
  const c = $('c'), ctx = c.getContext('2d');
  const W = c.width, H = c.height;
  const ui = Object.fromEntries(['file','pick','auto','manual','zoom','angle','degrees','zero','guide','note','save'].map(id => [id,$(id)]));
  const target = { eyesX: .5, eyesY: .195, chinY: .355 };
  const cdn = 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.21';
  const modelURL = 'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task';
  const poseModelURL = 'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task';
  const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
  const rad = d => d * Math.PI / 180;
  const rotate = (p, a) => ({x: p.x * Math.cos(a) - p.y * Math.sin(a), y: p.x * Math.sin(a) + p.y * Math.cos(a)});
  const midpoint = (a,b) => ({x:(a.x+b.x)/2,y:(a.y+b.y)/2});
  const note = s => { ui.note.textContent = s; };
  const defaultNote = 'V6 · Standard edge-to-edge portrait alignment. Import a portrait to begin.';
  let image = null, filename = 'portrait', version = 0, operation = 0;
  let pose = { x:W/2, y:H/2, scale:1, angle:0 }, baseScale = 1;
  let mode = 'manual', busy = false, modelPromise = null, drag = null;
  let foundFace = null, foundBody = null, foundOutline = null, poseModelPromise = null;
  const controls = [ui.manual, ui.zoom, ui.angle, ui.zero, ui.save];
  function sync() {
    controls.forEach(el => { el.disabled = !image; });
    ui.auto.disabled = !image || busy;
    ui.auto.textContent = busy ? 'Aligning…' : 'Auto align';
    ui.auto.setAttribute('aria-pressed', String(mode === 'auto' && !busy));
    ui.manual.setAttribute('aria-pressed', String(mode === 'manual'));
    ui.degrees.textContent = pose.angle.toFixed(1) + '°';
    ui.angle.value = String(pose.angle);
    ui.zoom.value = String(clamp(Math.round(100 * Math.log2(pose.scale / baseScale)), -200, 300));
    c.style.cursor = image ? (drag ? 'grabbing' : 'grab') : 'default';
  }
  function drawTo(g, showGuide) {
    g.save();
    g.setTransform(1,0,0,1,0,0);
    g.fillStyle = '#FFFFFF';
    g.fillRect(0,0,W,H);
    if (image) {
      g.save();
      g.translate(pose.x,pose.y);
      g.rotate(rad(pose.angle));
      g.scale(pose.scale,pose.scale);
      g.imageSmoothingEnabled = true;
      g.imageSmoothingQuality = 'high';
      g.drawImage(image,-image.naturalWidth/2,-image.naturalHeight/2);
      g.restore();
    }
    if (showGuide) {
      g.strokeStyle = '#d5aa39';
      g.lineWidth = 5;
      for (const [rx,ry] of [[.267,.167],[.230,.145]]) {
        g.beginPath();
        g.ellipse(W*.5,H*.167,W*rx,H*ry,0,0,Math.PI*2);
        g.stroke();
      }
      g.strokeStyle = 'rgba(182,82,59,.75)';
      g.lineWidth = 2.5;
      g.beginPath();
      g.moveTo(W/2,0);g.lineTo(W/2,H);
      g.moveTo(W*.233,H*.167);g.lineTo(W*.767,H*.167);
      g.stroke();
    }
    g.restore();
  }
  function render(){ drawTo(ctx,ui.guide.checked); sync(); }
  function manual() {
    if (busy) { ++operation; busy = false; }
    if (mode !== 'manual') note('Manual adjustment. Drag the portrait or use Zoom and Rotate. Auto align restores the standard framing.');
    mode = 'manual';
  }
  function resetFit() {
    baseScale = Math.max(W/image.naturalWidth,H/image.naturalHeight);
    pose = {x:W/2,y:H/2,scale:baseScale,angle:0};
    mode = 'manual';
  }
  async function loadModel() {
    if (!modelPromise) {
      modelPromise = (async () => {
        const {FaceLandmarker,FilesetResolver} = await import(cdn + '/vision_bundle.mjs');
        const fileset = await FilesetResolver.forVisionTasks(cdn + '/wasm');
        const options = {runningMode:'IMAGE',numFaces:2,minFaceDetectionConfidence:.5,minFacePresenceConfidence:.5};
        try {
          return await FaceLandmarker.createFromOptions(fileset,{...options,baseOptions:{modelAssetPath:modelURL,delegate:'CPU'}});
        } catch (err) {
          console.warn('CPU model initialization failed:',err);
          return await FaceLandmarker.createFromOptions(fileset,{...options,baseOptions:{modelAssetPath:modelURL,delegate:'GPU'}});
        }
      })().catch(err => {modelPromise = null; throw err;});
    }
    return modelPromise;
  }
  async function loadPoseModel() {
    if (!poseModelPromise) {
      poseModelPromise = (async () => {
        const {PoseLandmarker,FilesetResolver} = await import(cdn + '/vision_bundle.mjs');
        const fileset = await FilesetResolver.forVisionTasks(cdn + '/wasm');
        const options = {runningMode:'IMAGE',numPoses:1,minPoseDetectionConfidence:.5,minPosePresenceConfidence:.5,outputSegmentationMasks:false};
        try {
          return await PoseLandmarker.createFromOptions(fileset,{...options,baseOptions:{modelAssetPath:poseModelURL,delegate:'CPU'}});
        } catch (err) {
          return await PoseLandmarker.createFromOptions(fileset,{...options,baseOptions:{modelAssetPath:poseModelURL,delegate:'GPU'}});
        }
      })().catch(err=>{poseModelPromise=null;throw err;});
    }
    return poseModelPromise;
  }

  // Analyse the original RGBA pixels, before the white export background.
  // Transparent studio cutouts have an exact silhouette independent of AI Pose.
  // For opaque light studio portraits, estimate the smooth backdrop per row.
  function outlineFromRGBA(rgba,sw,sh,maskData=null,mw=0,mh=0) {
    let transparent=0,corners=0,lightCorners=0;
    for(let y=0;y<Math.max(1,Math.round(sh*.12));y+=2)for(let x=0;x<sw;x+=2){
      if(x>sw*.13&&x<sw*.87)continue;
      const k=(y*sw+x)*4,r=rgba[k],g=rgba[k+1],b=rgba[k+2],a=rgba[k+3];
      corners++;if(a<64)transparent++;if(Math.min(r,g,b)>145&&Math.max(r,g,b)-Math.min(r,g,b)<45)lightCorners++;
    }
    const alphaMode=transparent/Math.max(1,corners)>.45;
    const studioMode=!alphaMode&&lightCorners/Math.max(1,corners)>.85;
    if(!alphaMode&&!studioMode&&!maskData)return null;
    const bg=[];
    if(studioMode){
      for(let y=0;y<sh;y++){
        let candidates=[];
        for(let x=0;x<sw;x+=2){
          if(x>sw*.045&&x<sw*.955)continue;
          const k=(y*sw+x)*4,r=rgba[k],g=rgba[k+1],b=rgba[k+2];
          if(Math.min(r,g,b)>125&&Math.max(r,g,b)-Math.min(r,g,b)<40)candidates.push([r,g,b,(r+g+b)/3]);
        }
        candidates.sort((a,b)=>b[3]-a[3]);
        if(candidates.length){const n=Math.max(1,Math.floor(candidates.length*.5)),top=candidates.slice(0,n);
          bg[y]=[0,1,2].map(i=>top.reduce((a,c)=>a+c[i],0)/n);}
      }
      let last=bg.find(Boolean)||[235,235,235];for(let y=0;y<sh;y++){if(bg[y])last=bg[y];else bg[y]=last;}
    }
    const active=new Uint8Array(sw*sh);
    for(let y=0;y<sh;y++)for(let x=0;x<sw;x++){
      const i=y*sw+x,k=i*4,r=rgba[k],g=rgba[k+1],b=rgba[k+2],a=rgba[k+3];
      const mp=maskData?maskData[Math.min(mh-1,Math.floor((y+.5)*mh/sh))*mw+Math.min(mw-1,Math.floor((x+.5)*mw/sw))]:0;
      let fg=false;
      if(alphaMode)fg=a>=64;
      else if(studioMode){const q=bg[y];fg=Math.hypot(r-q[0],g-q[1],b-q[2])>42;}
      active[i]=(fg||mp>=.22)?1:0;
    }
    // The largest connected component suppresses isolated artifacts.
    const q=new Int32Array(active.length), seen=new Uint8Array(active.length);
    let best=null,bestSize=0;
    for(let i=0;i<active.length;i++){
      if(!active[i]||seen[i])continue;
      let head=0,tail=1;q[0]=i;seen[i]=1;
      while(head<tail){
        const p=q[head++],x=p%sw;
        for(const n of [x>0?p-1:-1,x<sw-1?p+1:-1,p>=sw?p-sw:-1,p<active.length-sw?p+sw:-1]){
          if(n>=0&&active[n]&&!seen[n]){seen[n]=1;q[tail++]=n;}
        }
      }
      if(tail>bestSize){bestSize=tail;best=q.slice(0,tail);}
    }
    if(!best||bestSize<sw*sh*.015)return null;
    const lo=new Int32Array(sh).fill(sw),hi=new Int32Array(sh).fill(-1);
    const skinLo=new Int32Array(sh).fill(sw),skinHi=new Int32Array(sh).fill(-1),skinCount=new Int32Array(sh);
    for(const p of best){
      const y=Math.floor(p/sw),x=p%sw,k=p*4,r=rgba[k],g=rgba[k+1],b=rgba[k+2];
      lo[y]=Math.min(lo[y],x);hi[y]=Math.max(hi[y],x);
      // Warm-colored pixels below the face estimate visible bare hands.
      // This does not recolor the photo or infer a person's identity/skin tone.
      if(r>65&&g>30&&r-g>=6&&r-b>=12&&g>=b-8&&r-b>=r*.065){
        skinLo[y]=Math.min(skinLo[y],x);skinHi[y]=Math.max(skinHi[y],x);skinCount[y]++;
      }
    }
    const rows=Array.from({length:sh},(_,y)=>hi[y]>=lo[y]+1?{y:(y+.5)/sh,left:lo[y]/sw,right:(hi[y]+1)/sw}:null).filter(Boolean);
    const skin=Array.from({length:sh},(_,y)=>skinCount[y]>=Math.max(3,sw*.012)?{y:(y+.5)/sh,left:skinLo[y]/sw,right:(skinHi[y]+1)/sw,count:skinCount[y]}:null).filter(Boolean);
    return rows.length?{rows,skin,alphaMode,studioMode,sw,sh}:null;
  }
  function readOutline(mask, sample) {
    const factor=Math.min(1,720/Math.max(sample.width,sample.height));
    const sw=Math.max(1,Math.round(sample.width*factor)),sh=Math.max(1,Math.round(sample.height*factor));
    const small=document.createElement('canvas');small.width=sw;small.height=sh;
    const g=small.getContext('2d',{willReadFrequently:true});g.drawImage(sample,0,0,sw,sh);
    const rgba=g.getImageData(0,0,sw,sh).data;
    let data=null,mw=0,mh=0;
    if(mask){try{data=mask.getAsFloat32Array();mw=mask.width;mh=mask.height;}catch(e){console.warn('Mask read unavailable:',e);}}
    return outlineFromRGBA(rgba,sw,sh,data,mw,mh);
  }
  // Pixel-based fallback independent of Pose Landmarker. For transparent cutouts
  // elbow boundaries use the alpha channel, and hand bounds use lower body pixels.
  function pixelBodyBounds(outline,iw,ih,eyes,f) {
    if(!outline?.rows?.length)return null;
    const lowY=eyes.y+f*1.85;
    const groups=[];
    for(const row of outline.skin??[]){
      if(row.y*ih<lowY)continue;
      const group=groups.at(-1);
      if(!group||row.y-group.at(-1).y>4/outline.sh)groups.push([row]);
      else group.push(row);
    }
    const valid=groups.map(rows=>({rows,area:rows.reduce((a,r)=>a+r.count,0)}))
      .filter(g=>g.rows.length>=4&&g.area>outline.sw*outline.sh*.001);
    if(!valid.length)return null;
    const maxArea=Math.max(...valid.map(g=>g.area));
    const group=valid.filter(g=>g.area>=maxArea*.17).at(-1).rows;
    const handTop=group[0].y*ih,handBottom=group.at(-1).y*ih;
    const handLeft=Math.min(...group.map(r=>r.left*iw)),handRight=Math.max(...group.map(r=>r.right*iw));
    const projectedBottom=H*target.eyesY+(handBottom-eyes.y)*(target.chinY-target.eyesY)*H/f;
    const straight=projectedBottom>H*.75;
    const band=outline.rows.filter(r=>r.y*ih>=handTop-f*.90&&r.y*ih<=handBottom+f*.04);
    if(!band.length)return null;
    const el=Math.min(...band.map(r=>r.left*iw)),er=Math.max(...band.map(r=>r.right*iw));
    if(er-el<f*.75)return null;
    const center=(el+er)/2;
    const top=Math.max(0,outline.rows[0].y*ih-f*.025);
    const bottom=Math.min(ih,handBottom+f*.055);
    const upper=outline.rows.filter(r=>r.y*ih>=top&&r.y*ih<=bottom);
    const left=Math.min(el,handLeft,...upper.map(r=>r.left*iw)),right=Math.max(er,handRight,...upper.map(r=>r.right*iw));
    return {center,el,er,left,right,top,bottom,straight,incomplete:false,
      pixel:true,alphaMode:outline.alphaMode,handBottom,sourceClipped:left<=iw*.003||right>=iw*.997||handBottom>=ih*.997};
  }
  // Fill the canvas with original source pixels at every auto-alignment.
  // Clamp translation so a light/grey studio backdrop never gains a white frame.
  function axisOffset(dim,source,scale,preferred,min=null,max=null,before=0,after=0) {
    const coverLow=Math.min(0,dim-source*scale), coverHigh=0;
    if(min===null||max===null)return {offset:clamp(preferred,coverLow,coverHigh),limited:false};
    const safeLow=before-min*scale, safeHigh=dim-after-max*scale;
    const low=Math.max(coverLow,safeLow),high=Math.min(coverHigh,safeHigh);
    if(low<=high)return {offset:clamp(preferred,low,high),limited:false};
    return {offset:clamp(clamp(preferred,Math.min(safeLow,safeHigh),Math.max(safeLow,safeHigh)),coverLow,coverHigh),limited:true};
  }
  function coverPose(iw,ih,center=iw/2,eyesY=null,desiredScale=0,b=null) {
    const cover=Math.max(W/iw,H/ih);
    const scale=Math.max(cover,desiredScale);
    const px=W/2-center*scale,py=eyesY===null?(H-ih*scale)/2:H*target.eyesY-eyesY*scale;
    const x=axisOffset(W,iw,scale,px,b?.left??null,b?.right??null,W*.005,W*.005);
    const y=axisOffset(H,ih,scale,py,b?.top??null,b?.bottom??null,H*.008,H*.012);
    return {pose:{scale,angle:0,x:x.offset+iw*scale/2,y:y.offset+ih*scale/2},
      limited:x.limited||y.limited};
  }
  function bodyBounds(points, outline, iw,ih, eyes, f) {
    if(!points||points.length<23)return null;
    const ok=(i,min=.28)=>{
      const p=points[i];
      return p&&Number.isFinite(p.x)&&Number.isFinite(p.y)&&(p.visibility??1)>=min&&(p.presence??1)>=min&&p.x>=-.04&&p.x<=1.04&&p.y>=-.04&&p.y<=1.04;
    };
    const at=i=>({x:points[i].x*iw,y:points[i].y*ih});
    if(!ok(13)||!ok(14)||!ok(11)||!ok(12))return null;
    const elbows=[at(13),at(14)], shoulderY=(at(11).y+at(12).y)/2;
    const elbowY=(elbows[0].y+elbows[1].y)/2;
    const elbowRows=(outline?.rows??[]).filter(r=>elbows.some(e=>Math.abs(r.y*ih-e.y)<=f*.35));
    const el=elbowRows.length?Math.min(...elbowRows.map(r=>r.left*iw)):Math.min(...elbows.map(p=>p.x))-f*.25;
    const er=elbowRows.length?Math.max(...elbowRows.map(r=>r.right*iw)):Math.max(...elbows.map(p=>p.x))+f*.25;
    const center=(el+er)/2;
    if(!Number.isFinite(center)||er-el<f*.65)return null;
    const wrists=[15,16].filter(i=>ok(i)).map(at);
    const wristY=wrists.length?wrists.reduce((a,p)=>a+p.y,0)/wrists.length:0;
    // Crossed arms have wrists higher than the elbow line. For a front/relaxed
    // pose with hands at the waist or below, only then enable the safety zoom.
    const straight=wrists.length>0&&wristY>shoulderY+f*.55&&
      (wrists.length===2?wristY>elbowY-f*.03:wristY>elbowY+f*.15);
    const info={center,el,er,straight,incomplete:wrists.length<2,
      sourceClipped:el<=iw*.004||er>=iw*.996};
    if(!straight)return info;
    const handPoints=[], arms=[11,12,13,14,15,16,17,18,19,20,21,22].filter(i=>ok(i,.22)).map(at);
    for(const [w,ids] of [[15,[17,19,21]],[16,[18,20,22]]]){
      if(!ok(w)){continue;}
      const wrist=at(w), fingers=ids.filter(i=>ok(i,.22)).map(at)
        .filter(p=>Math.hypot(p.x-wrist.x,p.y-wrist.y)<f*1.65);
      handPoints.push(wrist,...fingers);
      if(fingers.length<2){
        info.incomplete=true;
        // Small clearance, not an estimated full-length limb.
        if(!fingers.length)handPoints.push({x:wrist.x,y:wrist.y+f*.42});
      }
    }
    const headTop=outline?.rows?.[0]?.y*ih;
    const crown=Number.isFinite(headTop)?headTop:eyes.y-f*.99;
    const top=Math.max(0,Math.min(crown,...arms.map(p=>p.y-f*.10)));
    const rawBottom=Math.max(...handPoints.map(p=>p.y+f*.10),...elbows.map(p=>p.y+f*.25));
    const bottom=Math.min(ih,rawBottom);
    const upper=(outline?.rows??[]).filter(r=>r.y*ih>=top&&r.y*ih<=bottom);
    const left=Math.max(0,Math.min(el,...upper.map(r=>r.left*iw),...arms.map(p=>p.x-f*.04)));
    const right=Math.min(iw,Math.max(er,...upper.map(r=>r.right*iw),...arms.map(p=>p.x+f*.04)));
    return {...info,left,right,top,bottom,
      sourceClipped:info.sourceClipped||left<=iw*.003||right>=iw*.997||rawBottom>ih||crown<0};
  }
  function alignment(points, iw, ih, bodyPoints, outline) {
    const at=i=>({x:points[i].x*iw,y:points[i].y*ih});
    const eyes=midpoint(points[468]?at(468):midpoint(at(33),at(133)),points[473]?at(473):midpoint(at(362),at(263)));
    const chin=at(152), f=chin.y-eyes.y;
    if(!Number.isFinite(f)||f<Math.max(5,ih*.008))return {...coverPose(iw,ih),fallback:true};
    const standard=(target.chinY-target.eyesY)*H/f;
    const cover=Math.max(W/iw,H/ih);
    const base=Math.max(cover,standard);
    const poseBounds=bodyBounds(bodyPoints,outline,iw,ih,eyes,f);
    const pixelBounds=pixelBodyBounds(outline,iw,ih,eyes,f);
    const b=pixelBounds?.alphaMode?pixelBounds:pixelBounds?.straight?pixelBounds:poseBounds??pixelBounds;
    // Keep the standard face/portrait scale for crossed arms. Body center may
    // still replace face center when both elbow contours are reliably detected.
    const center=b?.center??eyes.x;
    if(!b?.straight)return {...coverPose(iw,ih,center,eyes.y,base),bounds:b,fallback:!b,standard:true};
    // Only straight/low-hands poses get a minimal zoom-out. The image itself
    // must keep covering every canvas edge, even if the source is too tight.
    const widthLimit=W*.99/(2*Math.max(center-b.left,b.right-center));
    const heightLimit=H*.98/Math.max(1,b.bottom-b.top);
    const desired=Math.min(base,widthLimit,heightLimit);
    const scale=Math.max(cover,desired);
    const result=coverPose(iw,ih,center,eyes.y,scale,b);
    return {...result,bounds:b,fallback:false,standard:false,
      zoomedOut:scale<base*.999, limited:result.limited||desired<cover-1e-6};
  }
  function outsideSource(x,y) {
    const p = rotate({x:(x-pose.x)/pose.scale,y:(y-pose.y)/pose.scale},-rad(pose.angle));
    return Math.abs(p.x)>image.naturalWidth/2+1 || Math.abs(p.y)>image.naturalHeight/2+1;
  }
  async function autoAlign() {
    if (!image) return;
    const v = version, op=++operation, subject=image;
    busy=true;mode='auto';sync();
    note('V6 · Loading standard crop and pose detection… First use may take a moment.');
    try {
      let result=foundFace;
      // Downscale analysis only. The exported image still uses original pixels.
      let sample,raw;
      function rawAnalysisImage(){
        if(raw)return raw;
        raw=document.createElement('canvas');
        const factor=Math.min(1,1600/Math.max(subject.naturalWidth,subject.naturalHeight));
        raw.width=Math.max(1,Math.round(subject.naturalWidth*factor));
        raw.height=Math.max(1,Math.round(subject.naturalHeight*factor));
        raw.getContext('2d').drawImage(subject,0,0,raw.width,raw.height);
        return raw;
      }
      function analysisImage(){
        if(sample)return sample;
        const source=rawAnalysisImage();sample=document.createElement('canvas');
        sample.width=source.width;sample.height=source.height;
        const g=sample.getContext('2d');g.fillStyle='#fff';g.fillRect(0,0,sample.width,sample.height);g.drawImage(source,0,0);
        return sample;
      }
      if (!result) {
        const detector = await loadModel();
        if (v!==version || op!==operation) return;
        result=detector.detect(analysisImage()).faceLandmarks;
        foundFace=result;
      }
      if(v!==version||op!==operation)return;
      if(!result.length) throw new Error('No face detected. Please use a clear portrait or adjust manually.');
      if(result.length!==1) throw new Error('More than one face detected. Please import a portrait of one person.');
      let body=foundBody, outline=foundOutline, bodyError=false;
      if(!outline){
        try{outline=readOutline(null,rawAnalysisImage());foundOutline=outline;}
        catch(err){console.warn('Pixel analysis unavailable:',err);}
      }
      // If pixels have already identified the hand group, do not depend on
      // loading a second model. This is particularly reliable for RGBA cutouts.
      const pixelAligned=alignment(result[0],subject.naturalWidth,subject.naturalHeight,null,outline);
      if(!body&&!pixelAligned.bounds?.pixel){
        note('V6 · Checking hands and elbows…');
        try {
          const detector=await loadPoseModel();
          if(v!==version||op!==operation)return;
          const sample=analysisImage();
          const detection=detector.detect(sample);
          try{
            body=detection.landmarks;
            if(!outline)outline=readOutline(detection.segmentationMasks?.[0],rawAnalysisImage());
            foundBody=body;foundOutline=outline;
          }finally{if(typeof detection.close==='function')detection.close();
            else detection.segmentationMasks?.forEach(m=>m.close?.());}
        } catch(err){
          if(v!==version||op!==operation)return;
          bodyError=true;
          console.warn('Pose detection unavailable:',err);
        }
      }
      if(v!==version||op!==operation)return;
      const aligned=alignment(result[0],subject.naturalWidth,subject.naturalHeight,body?.[0],outline);
      pose=aligned.pose;baseScale=pose.scale;
      note((aligned.fallback?'V6 · Standard edge-to-edge crop. Review hand placement.':
        aligned.zoomedOut?'V6 · Standard crop, adjusted only enough for hands and elbows.':
        'V6 · Standard edge-to-edge crop. Original angle 0°.')+
        (aligned.limited?' Tight source: full hand/elbow clearance and edge-to-edge crop may conflict. Review manually.':'')+
        (aligned.bounds?.straight&&aligned.bounds?.incomplete?' Some fingers are uncertain; check hand visibility.':'')+
        (aligned.bounds?.sourceClipped?' The original may already crop an arm or hand.':'')+
        (aligned.bounds?.pixel?(aligned.bounds.alphaMode?' Alpha-contour analysis active.':' Studio-outline analysis active.'):'')+
        (bodyError&&!aligned.bounds?.pixel?' Pose detection unavailable. Review manually.':''));
    }catch(err){
      if(v!==version||op!==operation)return;
      mode='manual';
      if(image){resetFit();}
      console.warn('Automatic alignment:',err);
      note(/face detected|portrait of one|orientation/i.test(err.message||'')?err.message:'Auto alignment is unavailable. Check your internet connection and try again, or use manual crop.');
    }finally{if(v===version&&op===operation){busy=false;render();}}
  }
  async function accept(file) {
    if(!file)return;
    if(!/^(image\/(jpeg|png|webp))$/i.test(file.type) && !/\.(jpe?g|png|webp)$/i.test(file.name)){note('Please select a JPG, PNG or WebP image.');return;}
    const v=++version;++operation;busy=false;foundFace=null;foundBody=null;foundOutline=null;
    const url=URL.createObjectURL(file), img=new Image();
    try{
      img.src=url;await img.decode();
      if(v!==version)return;
      if(!img.naturalWidth||!img.naturalHeight)throw Error('Invalid image');
      image=img;filename=(file.name||'portrait').replace(/\.[^.]+$/,'');
      resetFit();render();void autoAlign();
    }catch(err){if(v===version){note('Could not open this image. Try another JPG, PNG or WebP.');render();}}
    finally{URL.revokeObjectURL(url);}
  }
  function anchorTransform(nextScale,nextAngle) {
    const anchor={x:W*.5,y:H*target.eyesY};
    const delta=rad(nextAngle-pose.angle), ratio=nextScale/pose.scale;
    const offset=rotate({x:(pose.x-anchor.x)*ratio,y:(pose.y-anchor.y)*ratio},delta);
    pose={x:anchor.x+offset.x,y:anchor.y+offset.y,scale:nextScale,angle:nextAngle};
  }
  ui.pick.addEventListener('click',()=>ui.file.click());
  ui.file.addEventListener('change',()=>{void accept(ui.file.files[0]);ui.file.value='';});
  ['dragover','drop'].forEach(type=>document.addEventListener(type,e=>{
    if(e.dataTransfer?.types?.includes('Files') || type==='drop')e.preventDefault();
    if(type==='drop')void accept(e.dataTransfer?.files?.[0]);
  }));
  ui.auto.addEventListener('click',()=>void autoAlign());
  ui.manual.addEventListener('click',()=>{manual();note('Manual crop enabled. Drag the portrait and adjust Zoom or Rotate.');render();});
  ui.zoom.addEventListener('input',()=>{if(!image)return;manual();anchorTransform(baseScale*2**(Number(ui.zoom.value)/100),pose.angle);render();});
  ui.angle.addEventListener('input',()=>{if(!image)return;manual();anchorTransform(pose.scale,Number(ui.angle.value));render();});
  ui.zero.addEventListener('click',()=>{if(!image)return;manual();anchorTransform(pose.scale,0);render();});
  ui.guide.addEventListener('change',render);
  c.addEventListener('pointerdown',e=>{
    if(!image||drag||e.button>0)return;
    manual();const r=c.getBoundingClientRect();
    drag={id:e.pointerId,x:e.clientX,y:e.clientY,sx:W/r.width,sy:H/r.height};
    c.setPointerCapture(e.pointerId);render();
  });
  c.addEventListener('pointermove',e=>{
    if(!drag||e.pointerId!==drag.id)return;
    pose.x+=(e.clientX-drag.x)*drag.sx;pose.y+=(e.clientY-drag.y)*drag.sy;
    drag.x=e.clientX;drag.y=e.clientY;render();
  });
  function stop(e){if(drag&&e.pointerId===drag.id){drag=null;render();}}
  c.addEventListener('pointerup',stop);c.addEventListener('pointercancel',stop);c.addEventListener('lostpointercapture',stop);
  c.addEventListener('wheel',e=>{if(!image)return;e.preventDefault();manual();
    anchorTransform(clamp(pose.scale*Math.exp(-e.deltaY*.0015),baseScale/4,baseScale*8),pose.angle);render();
  },{passive:false});
  // Canvas encoders may default to 96 DPI. Set JPEG JFIF density to 72 PPI.
  async function with72ppi(blob){
    const bytes=new Uint8Array(await blob.arrayBuffer());
    if(bytes[0]===255&&bytes[1]===216){
      for(let i=2;i+16<bytes.length;){
        if(bytes[i]!==255)break;
        const marker=bytes[i+1];if(marker===218||marker===217)break;
        const length=(bytes[i+2]<<8)|bytes[i+3];if(length<2)break;
        if(marker===224&&length>=16&&String.fromCharCode(...bytes.slice(i+4,i+9))==='JFIF\0'){
          bytes[i+11]=1;bytes[i+12]=0;bytes[i+13]=72;bytes[i+14]=0;bytes[i+15]=72;
          return new Blob([bytes],{type:'image/jpeg'});
        }
        i+=2+length;
      }
      const jfif=new Uint8Array([255,224,0,16,74,70,73,70,0,1,1,1,0,72,0,72,0,0]);
      return new Blob([bytes.slice(0,2),jfif,bytes.slice(2)],{type:'image/jpeg'});
    }return blob;
  }
  ui.save.addEventListener('click',()=>{
    if(!image)return;
    const output=document.createElement('canvas');output.width=W;output.height=H;
    drawTo(output.getContext('2d'),false);
    const name=filename+'_palazzo_id.jpg';
    output.toBlob(async blob=>{
      if(!blob){note('Could not export image. Please try again.');return;}
      try{
        const url=URL.createObjectURL(await with72ppi(blob));const a=document.createElement('a');
        a.href=url;a.download=name;document.body.append(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(url),30000);
      }catch(err){note('Could not save JPG. Please try again.');}
    },'image/jpeg',.96);
  });
  note(defaultNote);render();
})();
