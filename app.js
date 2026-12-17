import {loadGermanPhonemizer} from './phonemizer.js';

const $ = id => document.getElementById(id);
const state = {
  ready: false,
  loading: null,
  phonemizer: null,
  encoder: null,
  decoder: null,
  vocoder: null,
  meta: null,
  expansion: null,
  audioUrl: null,
  busy: false,
};

function setStatus(message, kind='info') {
  const el=$('status');
  el.textContent=message;
  el.dataset.kind=kind;
}
function setProgress(text) { $('progressText').textContent=text; }
function fmtBytes(n) {
  if (n>1024*1024) return `${(n/1024/1024).toFixed(1)} MB`;
  return `${Math.ceil(n/1024)} KB`;
}
function roundHalfEven(x) {
  const floor=Math.floor(x), diff=x-floor;
  if (diff<0.5) return floor;
  if (diff>0.5) return floor+1;
  return floor%2===0?floor:floor+1;
}
function mulberry32(seed) {
  let a=seed>>>0;
  return function() {
    a|=0; a=(a+0x6D2B79F5)|0;
    let t=Math.imul(a^(a>>>15),1|a);
    t=(t+Math.imul(t^(t>>>7),61|t))^t;
    return ((t^(t>>>14))>>>0)/4294967296;
  };
}
function normalNoise(size, seed) {
  const rand=mulberry32(seed);
  const out=new Float32Array(size);
  for (let i=0;i<size;i+=2) {
    let u=0,v=0;
    while (u===0) u=rand();
    v=rand();
    const r=Math.sqrt(-2*Math.log(u)), theta=2*Math.PI*v;
    out[i]=r*Math.cos(theta);
    if (i+1<size) out[i+1]=r*Math.sin(theta);
  }
  return out;
}
async function fetchArrayBuffer(url) {
  const res=await fetch(url);
  if (!res.ok) throw new Error(`${url}: HTTP ${res.status}`);
  return res.arrayBuffer();
}
async function fetchJson(url) {
  const res=await fetch(url);
  if (!res.ok) throw new Error(`${url}: HTTP ${res.status}`);
  return res.json();
}

async function initialize() {
  if (state.ready) return;
  if (state.loading) return state.loading;
  state.loading=(async()=>{
    try {
      setProgress('Lade Frontend-Daten …');
      if (!window.ort) throw new Error('ONNX Runtime Web konnte nicht geladen werden.');
      ort.env.wasm.numThreads=1;
      const [meta,expansionBuffer,phonemizer]=await Promise.all([
        fetchJson('./models/model_meta.json'),
        fetchArrayBuffer('./models/expansion.bin'),
        loadGermanPhonemizer('./data/'),
      ]);
      state.meta=meta;
      state.phonemizer=phonemizer;
      const floats=new Float32Array(expansionBuffer);
      const c=meta.channels, speakers=meta.speakers.length;
      const fpwLen=c*3, fpbLen=c;
      state.expansion={
        framePositionWeight:floats.slice(0,fpwLen),
        framePositionBias:floats.slice(fpwLen,fpwLen+fpbLen),
        frameVoices:floats.slice(fpwLen+fpbLen,fpwLen+fpbLen+speakers*c),
      };

      setProgress('Lade ONNX-Modelle …');
      const options={executionProviders:['wasm'],graphOptimizationLevel:'all'};
      const [encoder,decoder,vocoder]=await Promise.all([
        ort.InferenceSession.create('./models/acoustic_encoder.onnx',options),
        ort.InferenceSession.create('./models/acoustic_decoder.onnx',options),
        ort.InferenceSession.create('./models/vocoder.onnx',options),
      ]);
      state.encoder=encoder; state.decoder=decoder; state.vocoder=vocoder;
      state.ready=true;
      setProgress('Bereit. Modelle und Lexikon sind lokal im Browser geladen (rund 45 MB).');
      $('spinner').style.display='none';
      setStatus('Bereit. Die Verarbeitung findet vollständig in diesem Browser statt.','ok');
      $('generate').disabled=false;
    } catch (error) {
      console.error(error);
      setProgress('Fehler beim Laden.');
      $('spinner').style.display='none';
      setStatus(`Fehler beim Laden: ${error.message ?? error}`,'error');
      throw error;
    } finally {
      state.loading=null;
    }
  })();
  return state.loading;
}

function computeDurations(durationOut, tokenIds, phoneIds, speed) {
  const n=tokenIds.length;
  const durations=new Int32Array(n);
  const logMax=Math.log1p(400);
  for (let i=0;i<n;i++) {
    const raw=durationOut[i*2];
    const presence=durationOut[i*2+1];
    const frames=Math.max(1,roundHalfEven(Math.expm1(Math.min(logMax,Math.max(0,raw)))/speed));
    durations[i]=(phoneIds.has(tokenIds[i]) || presence>0) ? frames : 0;
  }
  return durations;
}
function expandFrames(hidden,durations,speakerIndex,meta,expansion) {
  const n=durations.length,c=meta.channels;
  const total=Array.from(durations).reduce((a,b)=>a+b,0);
  if (total<1) throw new Error('Der Text erzeugt keine hörbaren Frames.');
  if (total>meta.maxFrames) throw new Error(`Der Text ist zu lang (${total} Frames; Maximum ${meta.maxFrames}). Bitte kürzen oder aufteilen.`);
  const ends=new Int32Array(n);
  let acc=0;
  for (let i=0;i<n;i++) {acc+=durations[i];ends[i]=acc;}
  const expanded=new Float32Array(total*c);
  const fpw=expansion.framePositionWeight,fpb=expansion.framePositionBias,fv=expansion.frameVoices;
  let tokenIndex=0;
  for (let frame=0;frame<total;frame++) {
    while (tokenIndex<n-1 && ends[tokenIndex]<=frame) tokenIndex++;
    const owned=Math.max(1,durations[tokenIndex]);
    const offset=frame-(ends[tokenIndex]-durations[tokenIndex]);
    const relative=(offset+0.5)/owned;
    const inv=1-relative;
    const lengthFeature=Math.log1p(owned)/4;
    const hb=tokenIndex*c, eb=frame*c, vb=speakerIndex*c;
    for (let ch=0;ch<c;ch++) {
      const pos=fpw[ch*3]*relative+fpw[ch*3+1]*inv+fpw[ch*3+2]*lengthFeature+fpb[ch];
      expanded[eb+ch]=hidden[hb+ch]+pos+fv[vb+ch];
    }
  }
  return [expanded,total];
}
function encodeWavPcm16(samples,sampleRate) {
  const buffer=new ArrayBuffer(44+samples.length*2);
  const view=new DataView(buffer);
  const writeString=(off,s)=>{for(let i=0;i<s.length;i++)view.setUint8(off+i,s.charCodeAt(i));};
  writeString(0,'RIFF'); view.setUint32(4,36+samples.length*2,true); writeString(8,'WAVE');
  writeString(12,'fmt '); view.setUint32(16,16,true); view.setUint16(20,1,true); view.setUint16(22,1,true);
  view.setUint32(24,sampleRate,true); view.setUint32(28,sampleRate*2,true); view.setUint16(32,2,true); view.setUint16(34,16,true);
  writeString(36,'data'); view.setUint32(40,samples.length*2,true);
  for (let i=0;i<samples.length;i++) {
    const v=Math.max(-1,Math.min(1,samples[i]));
    view.setInt16(44+i*2,v<0?v*0x8000:v*0x7fff,true);
  }
  return new Blob([buffer],{type:'audio/wav'});
}
function normalizePeak(samples,target=0.92) {
  let peak=0;
  for (const x of samples) peak=Math.max(peak,Math.abs(x));
  if (peak<=1e-6) return samples;
  const scale=target/peak;
  const out=new Float32Array(samples.length);
  for (let i=0;i<samples.length;i++) out[i]=samples[i]*scale;
  return out;
}
function speakerLabel(id) {
  const group=id[0]==='f'?'weiblich':id[0]==='m'?'männlich':'Studio';
  return `${id} (${group})`;
}
function populateVoices() {
  const select=$('voice');
  select.innerHTML='';
  for (const id of state.meta?.speakers ?? []) {
    const opt=document.createElement('option');
    opt.value=id; opt.textContent=speakerLabel(id);
    if (id==='m10') opt.selected=true;
    select.appendChild(opt);
  }
}

async function synthesize() {
  if (state.busy) return;
  state.busy=true;
  $('generate').disabled=true;
  try {
    await initialize();
    const text=$('text').value.trim();
    if (!text) throw new Error('Bitte zuerst einen Text eingeben.');
    if (text.length>1500) throw new Error('Bitte höchstens 1500 Zeichen pro Lauf eingeben.');
    const voice=$('voice').value;
    const speed=parseFloat($('speed').value);
    const pitchShift=parseFloat($('pitch').value);
    const seed=parseInt($('seed').value||'1234',10);
    const meta=state.meta;
    const speakerIndex=meta.speakers.indexOf(voice);
    if (speakerIndex<0) throw new Error(`Unbekannte Stimme ${voice}`);

    const t0=performance.now();
    setStatus('Phonemisiere Text …');
    const ph=state.phonemizer.phonemize(text);
    const n=ph.ids.length;
    if (n>meta.maxTokens) throw new Error(`Der phonemisierte Text ist zu lang (${n} Tokens; Maximum ${meta.maxTokens}). Bitte in Sätze aufteilen.`);
    const tokens=BigInt64Array.from(ph.ids.map(BigInt));
    const stress=BigInt64Array.from(ph.stress.map(BigInt));
    const speaker=new BigInt64Array([BigInt(speakerIndex)]);

    setStatus('Erzeuge akustische Merkmale …');
    const encOut=await state.encoder.run({
      tokens:new ort.Tensor('int64',tokens,[n]),
      stress:new ort.Tensor('int64',stress,[n]),
      speaker:new ort.Tensor('int64',speaker,[1]),
    });
    const durations=computeDurations(encOut.duration_out.data,ph.ids,new Set(meta.phoneIds),speed);
    const [expanded,frames]=expandFrames(encOut.hidden.data,durations,speakerIndex,meta,state.expansion);
    const z=normalNoise(8*frames,seed);
    const decOut=await state.decoder.run({
      expanded:new ort.Tensor('float32',expanded,[frames,meta.channels]),
      z:new ort.Tensor('float32',z,[8,frames]),
    });

    setStatus('Rendere Audiosignal …');
    let f0=decOut.f0.data;
    if (pitchShift!==0) {
      f0=new Float32Array(f0);
      const factor=Math.pow(2,pitchShift/12);
      for (let i=0;i<f0.length;i++) f0[i]=Math.min(meta.f0Max,Math.max(meta.f0Min,f0[i]*factor));
    }
    const vocOut=await state.vocoder.run({
      mel:new ort.Tensor('float32',decOut.mel.data,[1,frames,80]),
      f0:new ort.Tensor('float32',f0,[1,frames]),
      uv:new ort.Tensor('float32',decOut.uv.data,[1,frames]),
    });
    const wav=normalizePeak(vocOut.wave.data);
    const blob=encodeWavPcm16(wav,meta.sampleRate);
    if (state.audioUrl) URL.revokeObjectURL(state.audioUrl);
    state.audioUrl=URL.createObjectURL(blob);
    const audio=$('audio');
    audio.src=state.audioUrl;
    audio.hidden=false;
    $('download').hidden=false;
    $('download').onclick=()=>{
      const a=document.createElement('a');
      a.href=state.audioUrl;
      a.download=`kartoffel-${voice}-${Date.now()}.wav`;
      a.click();
    };
    const elapsed=(performance.now()-t0)/1000;
    const duration=wav.length/meta.sampleRate;
    $('phonemes').textContent=ph.symbols.map((s,i)=>`${i?' ':''}${ph.stress[i]===1?'ˈ':ph.stress[i]===2?'ˌ':''}${s}`).join('');
    $('details').hidden=false;
    $('metrics').textContent=`${duration.toFixed(2)} s Audio in ${elapsed.toFixed(2)} s erzeugt (${(duration/Math.max(elapsed,0.001)).toFixed(1)}× Echtzeit), ${frames} Frames, ${n} Tokens.`;
    setStatus('Fertig.','ok');
    await audio.play().catch(()=>{});
  } catch (error) {
    console.error(error);
    setStatus(error.message ?? String(error),'error');
  } finally {
    state.busy=false;
    $('generate').disabled=!state.ready;
  }
}

function wireUi() {
  $('generate').addEventListener('click',synthesize);
  $('speed').addEventListener('input',()=>{$('speedValue').textContent=`${parseFloat($('speed').value).toFixed(2)}×`;});
  $('pitch').addEventListener('input',()=>{$('pitchValue').textContent=`${parseFloat($('pitch').value).toFixed(1)} Halbtöne`;});
  $('randomSeed').addEventListener('click',()=>{$('seed').value=String(Math.floor(Math.random()*1000000));});
  // Populate a small placeholder first, then replace it once metadata has loaded.
  const select=$('voice');
  select.innerHTML='<option value="m10">m10 (männlich)</option>';
}

wireUi();
setStatus('Modelle werden geladen …');
initialize().then(()=>populateVoices()).catch(()=>{});
