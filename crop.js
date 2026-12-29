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
  const defaultNote = 'Import a portrait for automatic alignment. The guide is not included in the exported JPG.';
  let image = null, filename = 'portrait', version = 0, operation = 0;
  let pose = { x:W/2, y:H/2, scale:1, angle:0 }, baseScale = 1;
  let mode = 'manual', busy = false, modelPromise = null, drag = null;
  let foundFace = null, foundBody = null, poseModelPromise = null;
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

  // Pose keypoints: wrists 15/16, pinkies 17/18, indices 19/20, thumbs 21/22.
  // Only protect hands held in front of the torso. Do not zoom out to fit legs,
  // hands hanging outside the waist, or elbows (which may crop in the reference).
  function frontHandBounds(points, iw, ih, eyes, eyeToChin) {
    if(!points || points.length<23) return null;
    const usable=(i,min=.35)=>{
      const p=points[i];
      return p && Number.isFinite(p.x) && Number.isFinite(p.y) &&
        (p.visibility??1)>=min && (p.presence??1)>=min &&
        p.x>=-.03 && p.x<=1.03 && p.y>=-.03 && p.y<=1.03;
    };
    const at=i=>({x:points[i].x*iw,y:points[i].y*ih});
    if(!usable(11,.45)||!usable(12,.45)) return null;
    const shoulders=[at(11),at(12)];
    const left=Math.min(shoulders[0].x,shoulders[1].x);
    const right=Math.max(shoulders[0].x,shoulders[1].x);
    const shoulderWidth=right-left;
    const shoulderY=(shoulders[0].y+shoulders[1].y)/2;
    if(shoulderWidth<eyeToChin*.65) return null;
    const handPoints=[];
    let incomplete=false, frontCount=0;
    for(const [w, fingers] of [[15,[17,19,21]],[16,[18,20,22]]]){
      if(!usable(w,.35)) continue;
      const wrist=at(w);
      if(wrist.x<left+shoulderWidth*.12 || wrist.x>right-shoulderWidth*.12 ||
         wrist.y<shoulderY-eyeToChin*.22) continue;
      // Keep this action limited to hands below/chest-level and within the
      // shoulder span; a crossed-arm pose already fits if hands are visible.
      frontCount++;
      const candidates=fingers.filter(i=>usable(i,.25)).map(at)
        .filter(p=>Math.hypot(p.x-wrist.x,p.y-wrist.y)<eyeToChin*1.65);
      handPoints.push(wrist,...candidates);
      if(candidates.length===0) handPoints.push({x:wrist.x,y:wrist.y+eyeToChin*.38});
      if(candidates.length<2) incomplete=true;
    }
    if(!handPoints.length)return null;
    const pad=eyeToChin*.10;
    const bounds={left:Math.min(...handPoints.map(p=>p.x))-pad,
      right:Math.max(...handPoints.map(p=>p.x))+pad,
      bottom:Math.max(...handPoints.map(p=>p.y))+pad, frontCount,incomplete};
    bounds.sourceClipped=bounds.bottom>ih||bounds.left<0||bounds.right>iw;
    return bounds;
  }
  function alignment(points, iw, ih, bodyPoints) {
    const at = i => ({x:points[i].x*iw,y:points[i].y*ih});
    const left = points[468] ? at(468) : midpoint(at(33),at(133));
    const right = points[473] ? at(473) : midpoint(at(362),at(263));
    const eyes = midpoint(left,right);
    const chin = at(152);
    const forehead = at(10);
    // Auto alignment is translation + uniform zoom ONLY. Never deskew,
    // stretch, warp, regenerate, or change the original pose.
    const eyeToChin = chin.y-eyes.y;
    if (!Number.isFinite(eyeToChin) || eyeToChin < Math.max(5, ih*.008)) throw new Error('Face orientation is unsuitable for automatic framing.');
    const standardScale = (target.chinY-target.eyesY)*H/eyeToChin;
    let scale=standardScale;
    const bounds=frontHandBounds(bodyPoints,iw,ih,eyes,eyeToChin);
    if(bounds){
      // Preserve the original eye anchor. Reduce scale only as much as
      // necessary to fit hands, leaving a little space under the fingers.
      const deltaY=bounds.bottom-eyes.y;
      const deltaL=eyes.x-bounds.left, deltaR=bounds.right-eyes.x;
      if(deltaY>0)scale=Math.min(scale,(.975-target.eyesY)*H/deltaY);
      if(deltaL>0)scale=Math.min(scale,(target.eyesX-.035)*W/deltaL);
      if(deltaR>0)scale=Math.min(scale,(.965-target.eyesX)*W/deltaR);
    }
    const p = {scale,angle:0,
      x:W*target.eyesX-(eyes.x-iw/2)*scale,
      y:H*target.eyesY-(eyes.y-ih/2)*scale};
    const crownEstimate=H*target.eyesY + (forehead.y-eyes.y)*scale*1.7;
    return {pose:p,crownEstimate,protectedHands:!!bounds,zoomedOut:scale<standardScale*.999,bounds};
  }
  function outsideSource(x,y) {
    const p = rotate({x:(x-pose.x)/pose.scale,y:(y-pose.y)/pose.scale},-rad(pose.angle));
    return Math.abs(p.x)>image.naturalWidth/2+1 || Math.abs(p.y)>image.naturalHeight/2+1;
  }
  async function autoAlign() {
    if (!image) return;
    const v = version, op=++operation, subject=image;
    busy=true;mode='auto';sync();
    note('Loading face detection / aligning portrait… First use may take a moment.');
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
      let body=foundBody, bodyError=false;
      if(!body){
        note('Checking pose and hand position…');
        try {
          const detector=await loadPoseModel();
          if(v!==version||op!==operation)return;
          body=detector.detect(analysisImage()).landmarks;
          foundBody=body;
        } catch(err){
          if(v!==version||op!==operation)return;
          bodyError=true;
          console.warn('Pose detection unavailable:',err);
        }
      }
      if(v!==version||op!==operation)return;
      const aligned=alignment(result[0],subject.naturalWidth,subject.naturalHeight,body?.[0]);
      pose=aligned.pose;baseScale=pose.scale;
      const warning=outsideSource(W*.5,H*.97) || outsideSource(W*.5,H*.01);
      const crownWarning=aligned.crownEstimate < -H*.02;
      note((aligned.zoomedOut?'Auto aligned — zoom adjusted to keep the front hands in frame.':'Auto aligned — original proportions and angle preserved (0°).')+
        (bodyError||!body?.length?' Pose not detected; please check that both hands are visible.':!aligned.protectedHands?' Review hand visibility before downloading.':'')+
        (aligned.bounds?.incomplete?' Some fingers could not be detected; please review their position.':'')+
        (aligned.bounds?.sourceClipped?' The original may already cut off a hand; use a wider original photo.':'')+
        (warning?' The original image may not cover the full frame; expand it or adjust manually.':'')+
        (crownWarning?' Check that the top of the hair is not cropped.':''));
    }catch(err){
      if(v!==version||op!==operation)return;
      mode='manual';
      console.warn('Automatic alignment:',err);
      note(/face detected|portrait of one|orientation/i.test(err.message||'')?err.message:'Auto alignment is unavailable. Check your internet connection and try again, or use manual crop.');
    }finally{if(v===version&&op===operation){busy=false;render();}}
  }
  async function accept(file) {
    if(!file)return;
    if(!/^(image\/(jpeg|png|webp))$/i.test(file.type) && !/\.(jpe?g|png|webp)$/i.test(file.name)){note('Please select a JPG, PNG or WebP image.');return;}
    const v=++version;++operation;busy=false;foundFace=null;foundBody=null;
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
