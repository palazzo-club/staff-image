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
  const defaultNote = 'V4 · Body-centered alignment. Import a portrait to begin.';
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
    baseScale = Math.min(W/image.naturalWidth,H/image.naturalHeight);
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
        const options = {runningMode:'IMAGE',numPoses:1,minPoseDetectionConfidence:.5,minPosePresenceConfidence:.5,outputSegmentationMasks:true};
        try {
          return await PoseLandmarker.createFromOptions(fileset,{...options,baseOptions:{modelAssetPath:poseModelURL,delegate:'CPU'}});
        } catch (err) {
          return await PoseLandmarker.createFromOptions(fileset,{...options,baseOptions:{modelAssetPath:poseModelURL,delegate:'GPU'}});
        }
      })().catch(err=>{poseModelPromise=null;throw err;});
    }
    return poseModelPromise;
  }

  // Extract a silhouette for geometry ONLY; never apply the mask to the image.
  // Union the person mask with non-white pixels on clean studio backgrounds
  // and retain the largest connected component to ignore isolated specks.
  function readOutline(mask, sample) {
    const factor=Math.min(1,640/Math.max(sample.width,sample.height));
    const sw=Math.max(1,Math.round(sample.width*factor)), sh=Math.max(1,Math.round(sample.height*factor));
    const small=document.createElement('canvas');small.width=sw;small.height=sh;
    const g=small.getContext('2d',{willReadFrequently:true});g.drawImage(sample,0,0,sw,sh);
    const rgba=g.getImageData(0,0,sw,sh).data;
    const isWhite=(i)=>Math.min(rgba[i],rgba[i+1],rgba[i+2])>=235;
    // Verify white backdrop using the upper corner zones, not the entire border.
    let count=0,white=0;
    for(let y=0;y<Math.max(1,Math.round(sh*.13));y+=3){
      for(let x=0;x<sw;x+=3){
        if(x>sw*.13&&x<sw*.87)continue;
        count++;if(isWhite(4*(y*sw+x)))white++;
      }
    }
    const studioWhite=white/Math.max(1,count)>.94;
    let data=null,mw=0,mh=0;
    if(mask){try{data=mask.getAsFloat32Array();mw=mask.width;mh=mask.height;}catch(e){console.warn('Mask read unavailable:',e);}}
    if(!data&&!studioWhite)return null;
    const active=new Uint8Array(sw*sh);
    for(let y=0;y<sh;y++)for(let x=0;x<sw;x++){
      const i=y*sw+x, k=i*4;
      const mp=data?data[Math.min(mh-1,Math.floor((y+.5)*mh/sh))*mw+Math.min(mw-1,Math.floor((x+.5)*mw/sw))]:0;
      const dark=Math.min(rgba[k],rgba[k+1],rgba[k+2])<225;
      const colored=Math.max(rgba[k],rgba[k+1],rgba[k+2])-Math.min(rgba[k],rgba[k+1],rgba[k+2])>20;
      active[i]=mp>=.22||(studioWhite&&(dark||colored))?1:0;
    }
    const q=new Int32Array(active.length),seen=new Uint8Array(active.length);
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
    for(const p of best){const y=Math.floor(p/sw),x=p%sw;lo[y]=Math.min(lo[y],x);hi[y]=Math.max(hi[y],x);}
    const rows=Array.from({length:sh},(_,y)=>hi[y]>=lo[y]+1?{y:(y+.5)/sh,left:lo[y]/sw,right:(hi[y]+1)/sw}:null).filter(Boolean);
    if(!rows.length)return null;
    return {rows,masked:!!data};
  }
  function containPose(iw,ih,center=iw/2,eyesY=null) {
    const scale=Math.min(W*.96/(2*Math.max(center,iw-center)),H*.96/ih);
    const low=H*.02,high=H*.98-ih*scale;
    const oy=eyesY===null?(H-ih*scale)/2:clamp(H*target.eyesY-eyesY*scale,low,high);
    return {pose:{scale,angle:0,x:W/2+(iw/2-center)*scale,y:oy+ih*scale/2},fallback:true};
  }
  function bodyBounds(points, outline, iw, ih, eyes, f) {
    if(!points||points.length<23||!outline?.rows?.length)return null;
    const ok=(i,min=.30)=>{
      const p=points[i];
      return p&&Number.isFinite(p.x)&&Number.isFinite(p.y)&&(p.visibility??1)>=min&&(p.presence??1)>=min&&p.x>=-.04&&p.x<=1.04&&p.y>=-.04&&p.y<=1.04;
    };
    const at=i=>({x:points[i].x*iw,y:points[i].y*ih});
    if(!ok(13)||!ok(14))return null;
    const elbows=[at(13),at(14)];
    const elbowRows=outline.rows.filter(r=>elbows.some(e=>Math.abs(r.y*ih-e.y)<=f*.42));
    if(!elbowRows.length)return null;
    // Center between actual exterior sleeve contours in the elbow bands,
    // not the facial center and not the skeletal elbow-center landmarks.
    const el=Math.min(...elbowRows.map(r=>r.left*iw)), er=Math.max(...elbowRows.map(r=>r.right*iw));
    if(er-el<f*.65)return null;
    const center=(el+er)/2;
    const arms=[11,12,13,14,15,16,17,18,19,20,21,22].filter(i=>ok(i,.25)).map(at);
    const handPoints=[];
    let incomplete=false,inferredHands=false;
    for(const [w,ids] of [[15,[17,19,21]],[16,[18,20,22]]]){
      if(!ok(w,.28)){incomplete=true;continue;}
      const wrist=at(w);handPoints.push(wrist);
      const fingers=ids.filter(i=>ok(i,.25)).map(at).filter(p=>Math.hypot(p.x-wrist.x,p.y-wrist.y)<f*1.8);
      handPoints.push(...fingers);
      if(fingers.length<2){
        inferredHands=true;
        // Conservative estimate when wrists are visible but fingers overlap.
        // Protect a larger vertical band instead of shrinking the hand itself.
        const low=Math.max(wrist.y+(fingers.length?f*.60:f*1.25),...fingers.map(p=>p.y));
        handPoints.push({x:wrist.x,y:low});
      }
    }
    if(incomplete) return {center,incomplete:true,sourceClipped:el<=iw*.005||er>=iw*.995};
    const all=[...arms,...handPoints];
    const top=Math.min(outline.rows[0].y*ih-f*.06,...all.map(p=>p.y-f*.22));
    const maxHand=Math.max(...handPoints.map(p=>p.y));
    const bottom=Math.max(maxHand+f*.20,...elbows.map(p=>p.y+f*.32));
    const upper=outline.rows.filter(r=>r.y*ih<=bottom+f*.05);
    // Outline width protects shoulders, forearms and sleeves as well as elbows.
    const left=Math.min(el,...upper.map(r=>r.left*iw),...all.map(p=>p.x-f*.12));
    const right=Math.max(er,...upper.map(r=>r.right*iw),...all.map(p=>p.x+f*.12));
    // If an arm contour touches the original raster edge, cropping cannot restore it.
    const sourceClipped=left<=iw*.005||right>=iw*.995||top<0||bottom>ih;
    return {center,left,right,top,bottom,sourceClipped,incomplete:false,inferredHands,el,er};
  }
  function alignment(points, iw, ih, bodyPoints, outline) {
    const at=i=>({x:points[i].x*iw,y:points[i].y*ih});
    const eyes=midpoint(points[468]?at(468):midpoint(at(33),at(133)),points[473]?at(473):midpoint(at(362),at(263)));
    const chin=at(152), f=chin.y-eyes.y;
    if(!Number.isFinite(f)||f<Math.max(5,ih*.008))return containPose(iw,ih);
    const b=bodyBounds(bodyPoints,outline,iw,ih,eyes,f);
    if(!b||b.incomplete){
      // Uncertain joints: safe fallback preserves the complete original raster.
      return {...containPose(iw,ih,b?.center??iw/2,eyes.y),bounds:b};
    }
    const center=b.center;
    if(b.inferredHands&&b.bottom>ih)return {...containPose(iw,ih,center,eyes.y),bounds:b};
    const standardScale=(target.chinY-target.eyesY)*H/f;
    const scale=Math.min(standardScale,
      W*.95/(2*Math.max(center-b.left,b.right-center)),
      H*.95/(b.bottom-b.top));
    if(!Number.isFinite(scale)||scale<=0)return containPose(iw,ih,center,eyes.y);
    // Honor the original eye-height reference only when the protected bounds fit.
    const minY=H*.025-b.top*scale, maxY=H*.975-b.bottom*scale;
    const oy=clamp(H*target.eyesY-eyes.y*scale,minY,Math.max(minY,maxY));
    return {pose:{scale,angle:0,x:W/2+(iw/2-center)*scale,y:oy+ih*scale/2},
      bounds:b,fallback:false,zoomedOut:scale<standardScale*.999};
  }
  function outsideSource(x,y) {
    const p = rotate({x:(x-pose.x)/pose.scale,y:(y-pose.y)/pose.scale},-rad(pose.angle));
    return Math.abs(p.x)>image.naturalWidth/2+1 || Math.abs(p.y)>image.naturalHeight/2+1;
  }
  async function autoAlign() {
    if (!image) return;
    const v = version, op=++operation, subject=image;
    busy=true;mode='auto';sync();
    note('V4 · Loading face and body alignment… First use may take a moment.');
    try {
      let result=foundFace;
      // Downscale analysis only. The exported image still uses original pixels.
      let sample;
      function analysisImage(){
        if(sample)return sample;
        sample=document.createElement('canvas');
        const factor=Math.min(1,1600/Math.max(subject.naturalWidth,subject.naturalHeight));
        sample.width=Math.max(1,Math.round(subject.naturalWidth*factor));
        sample.height=Math.max(1,Math.round(subject.naturalHeight*factor));
        const g=sample.getContext('2d');g.fillStyle='#fff';g.fillRect(0,0,sample.width,sample.height);g.drawImage(subject,0,0,sample.width,sample.height);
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
      if(!body){
        note('V4 · Checking body outline, elbows and hands…');
        try {
          const detector=await loadPoseModel();
          if(v!==version||op!==operation)return;
          const sample=analysisImage();
          const detection=detector.detect(sample);
          try{
            body=detection.landmarks;
            outline=readOutline(detection.segmentationMasks?.[0],sample);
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
      note((aligned.fallback?'V4 · Safe fit: full original retained because elbows or hands could not be verified. Review the framing manually.':'V4 · Body centered between outer elbow edges. Hands, elbows and head protected; original angle 0°.')+
        (aligned.bounds?.inferredHands?' Some fingertips overlap; review the extra hand clearance.':'')+
        (aligned.bounds?.sourceClipped?' The original may already cut off an arm, hand or hair. Please check the source photo.':'')+
        (bodyError?' Pose detection unavailable. Check internet connection and retry.':''));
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
