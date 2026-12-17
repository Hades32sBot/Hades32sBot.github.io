import {loadGermanPhonemizer, tokenizePieces} from './phonemizer.js';
import {loadEnglishAccentPhonemizer} from './denglish_phonemizer.js';
import {
  MAX_INPUT_BYTES,
  DEFAULT_CHUNK_TOKENS,
  buildSpeechChunks,
  estimateUnitsTokenCount,
  flattenPieces,
  utf8Bytes,
} from './segmentation.js';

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
  phoneIdSet: null,
  audioUrl: null,
  generating: false,
  activeRun: null,
  runCounter: 0,
};

function setStatus(message, kind='info') {
  const el=$('status');
  el.textContent=message;
  el.dataset.kind=kind;
}
function setProgress(text) { $('progressText').textContent=text; }
function yieldToBrowser() { return new Promise(resolve => setTimeout(resolve, 0)); }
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
      ort.env.wasm.proxy=true;
      const denglish=document.body.dataset.mode==='denglish';
      const phonemizerPromise=denglish
        ? loadEnglishAccentPhonemizer('./denglish_data/')
        : loadGermanPhonemizer('./data/');
      const [meta,expansionBuffer,phonemizer]=await Promise.all([
        fetchJson('./models/model_meta.json'),
        fetchArrayBuffer('./models/expansion.bin'),
        phonemizerPromise,
      ]);
      state.meta=meta;
      state.phonemizer=phonemizer;
      state.phoneIdSet=new Set(meta.phoneIds);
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
  if (total>meta.maxFrames) throw new Error(`Ein Abschnitt ist zu lang (${total} Frames; Maximum ${meta.maxFrames}). Bitte kürzer eingeben.`);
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
function limitPeak(samples,target=0.92) {
  // Do not boost quiet chunks independently: that would create loudness jumps at
  // sentence boundaries. Attenuate only when an individual waveform would clip.
  let peak=0;
  for (const x of samples) peak=Math.max(peak,Math.abs(x));
  const scale=peak>target?target/peak:1;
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
    if (id==='s07') opt.selected=true;
    select.appendChild(opt);
  }
}

async function synthesizePhonemes(ph, voice, speed, pitchShift, seed) {
  const meta=state.meta;
  const speakerIndex=meta.speakers.indexOf(voice);
  if (speakerIndex<0) throw new Error(`Unbekannte Stimme ${voice}`);
  const n=ph.ids.length;
  if (n>meta.maxTokens) throw new Error(`Ein Abschnitt hat ${n} Tokens; Maximum ${meta.maxTokens}.`);
  const tokens=BigInt64Array.from(ph.ids.map(BigInt));
  const stress=BigInt64Array.from(ph.stress.map(BigInt));
  const speaker=new BigInt64Array([BigInt(speakerIndex)]);
  const encOut=await state.encoder.run({
    tokens:new ort.Tensor('int64',tokens,[n]),
    stress:new ort.Tensor('int64',stress,[n]),
    speaker:new ort.Tensor('int64',speaker,[1]),
  });
  const durations=computeDurations(encOut.duration_out.data,ph.ids,state.phoneIdSet,speed);
  const [expanded,frames]=expandFrames(encOut.hidden.data,durations,speakerIndex,meta,state.expansion);
  const z=normalNoise(8*frames,seed);
  const decOut=await state.decoder.run({
    expanded:new ort.Tensor('float32',expanded,[frames,meta.channels]),
    z:new ort.Tensor('float32',z,[8,frames]),
  });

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
  return {
    samples:limitPeak(vocOut.wave.data),
    frames,
    tokens:n,
    phonemeText:ph.symbols.map((s,i)=>`${i?' ':''}${ph.stress[i]===1?'ˈ':ph.stress[i]===2?'ˌ':''}${s}`).join(''),
  };
}

function showStreamPanel(run) {
  $('streamPanel').hidden=false;
  $('stop').hidden=false;
  updateStreamStatus(run);
}
function currentPlaybackPosition(run) {
  if (!run.context) return {index:0, fraction:0, started:false};
  const now=run.context.currentTime;
  for (let i=0;i<run.scheduled.length;i++) {
    const seg=run.scheduled[i];
    if (now < seg.startAt) return {index:i, fraction:0, started:i===0?false:true};
    if (now < seg.endAt) return {index:i, fraction:(now-seg.startAt)/(seg.endAt-seg.startAt), started:true};
  }
  return {index:Math.max(0,run.scheduled.length-1), fraction:1, started:run.scheduled.length>0};
}
function updateStreamStatus(run) {
  if (run.cancelled) return;
  const pos=currentPlaybackPosition(run);
  const playing=run.ended>=run.total ? run.total : Math.min(run.total,pos.index+(pos.started?1:0));
  const playbackFraction=run.total ? Math.min(1,(pos.index+pos.fraction)/run.total) : 0;
  $('streamProgress').style.width=`${Math.round(playbackFraction*100)}%`;
  const generation=run.generated<run.total ? ` · erzeugt ${run.generated}/${run.total}` : '';
  const label=run.ended>=run.total ? 'Wiedergabe abgeschlossen' :
    pos.started ? `Abschnitt ${playing}/${run.total} läuft` : `Starte Abschnitt 1/${run.total}`;
  $('streamText').textContent=`${label}${generation}`;
}
function startProgressTimer(run) {
  if (run.progressTimer) clearInterval(run.progressTimer);
  run.progressTimer=setInterval(()=>{
    if (run.cancelled) {
      clearInterval(run.progressTimer);
      return;
    }
    updateStreamStatus(run);
  },200);
}
function scheduleSegment(run,result,index) {
  const ctx=run.context;
  const buffer=ctx.createBuffer(1,result.samples.length,state.meta.sampleRate);
  buffer.copyToChannel(result.samples,0);
  const source=ctx.createBufferSource();
  source.buffer=buffer;
  source.connect(ctx.destination);
  const startAt=Math.max(run.nextTime,ctx.currentTime+0.025);
  source.start(startAt);
  result.startAt=startAt;
  result.endAt=startAt+buffer.duration;
  run.nextTime=result.endAt;
  run.scheduled.push(result);
  run.sources.push(source);
  source.onended=()=>{
    if (run.cancelled) return;
    run.ended++;
    updateStreamStatus(run);
    if (run.ended>=run.total) finishPlayback(run);
  };
  updateStreamStatus(run);
}
function finishPlayback(run) {
  if (run.cancelled || run.completed) return;
  run.completed=true;
  if (run.progressTimer) clearInterval(run.progressTimer);
  $('streamProgress').style.width='100%';
  $('streamText').textContent=`Wiedergabe abgeschlossen · ${run.total} Abschnitt${run.total===1?'':'e'}`;
  $('stop').hidden=true;
  setStatus('Fertig. Alle Abschnitte wurden abgespielt.','ok');
  if (run.context && run.context.state!=='closed') run.context.close().catch(()=>{});
}
function cancelRun(run,message='Generierung und Wiedergabe gestoppt.') {
  if (!run || run.cancelled) return;
  run.cancelled=true;
  if (run.progressTimer) clearInterval(run.progressTimer);
  for (const source of run.sources) {
    try { source.stop(); } catch {}
  }
  if (run.context && run.context.state!=='closed') run.context.close().catch(()=>{});
  $('streamPanel').hidden=true;
  $('stop').hidden=true;
  setStatus(message,'info');
}
function concatenateSamples(results) {
  const total=results.reduce((sum,result)=>sum+result.samples.length,0);
  const out=new Float32Array(total);
  let offset=0;
  for (const result of results) {
    out.set(result.samples,offset);
    offset+=result.samples.length;
  }
  return out;
}
function finalizeGeneratedAudio(run,results) {
  const combined=concatenateSamples(results);
  const blob=encodeWavPcm16(combined,state.meta.sampleRate);
  if (state.audioUrl) URL.revokeObjectURL(state.audioUrl);
  state.audioUrl=URL.createObjectURL(blob);
  const audio=$('audio');
  audio.pause();
  audio.src=state.audioUrl;
  audio.hidden=false;
  $('download').hidden=false;
  $('download').onclick=()=>{
    const a=document.createElement('a');
    a.href=state.audioUrl;
    a.download=`kartoffel-${$('voice').value}-${Date.now()}.wav`;
    a.click();
  };
  const generationSeconds=(performance.now()-run.generationStart)/1000;
  const audioSeconds=combined.length/state.meta.sampleRate;
  $('metrics').textContent=`${audioSeconds.toFixed(2)} s Audio in ${generationSeconds.toFixed(2)} s erzeugt (${(audioSeconds/Math.max(generationSeconds,0.001)).toFixed(1)}× Echtzeit), ${run.total} Abschnitt${run.total===1?'':'e'}, ${run.totalFrames} Frames, ${run.totalTokens} Tokens.`;
  $('phonemes').textContent=results.map((result,index)=>`[${index+1}] ${result.phonemeText}`).join('\n');
  $('details').hidden=false;
}

async function synthesize() {
  if (state.generating) return;
  if (state.activeRun && !state.activeRun.completed) cancelRun(state.activeRun,'Vorherige Wiedergabe gestoppt.');
  state.generating=true;
  $('generate').disabled=true;
  const run={
    id:++state.runCounter,
    cancelled:false,
    completed:false,
    total:0,
    generated:0,
    ended:0,
    totalFrames:0,
    totalTokens:0,
    scheduled:[],
    sources:[],
    context:null,
    nextTime:0,
    progressTimer:null,
    generationStart:performance.now(),
  };
  state.activeRun=run;
  try {
    await initialize();
    if (run.cancelled) return;
    const text=$('text').value.trim();
    if (!text) throw new Error('Bitte zuerst einen Text eingeben.');
    const inputBytes=utf8Bytes(text);
    if (inputBytes>MAX_INPUT_BYTES) throw new Error(`Der Text ist mit ${inputBytes} Bytes zu lang. Bitte höchstens ${MAX_INPUT_BYTES} Bytes (4 KB) pro Lauf eingeben.`);

    setStatus('Phonemisiere und zerlege Text …');
    await yieldToBrowser();
    const pieces=state.phonemizer.pieces(text);
    const fullTokenEstimate=estimateUnitsTokenCount(flattenPieces(pieces));
    const chunkPieces=fullTokenEstimate<=DEFAULT_CHUNK_TOKENS
      ? [pieces]
      : buildSpeechChunks(pieces,DEFAULT_CHUNK_TOKENS);
    const jobs=chunkPieces.map(part=>tokenizePieces(part)).filter(ph=>ph.ids.length>2);
    if (!jobs.length) throw new Error('Der Text enthält nichts Aussprechbares.');
    for (const ph of jobs) {
      if (ph.ids.length>state.meta.maxTokens) throw new Error(`Ein automatisch erzeugter Abschnitt hat ${ph.ids.length} Tokens; Maximum ${state.meta.maxTokens}.`);
    }
    run.total=jobs.length;
    showStreamPanel(run);
    startProgressTimer(run);

    const AudioContextClass=window.AudioContext || window.webkitAudioContext;
    if (!AudioContextClass) throw new Error('Web Audio API ist in diesem Browser nicht verfügbar.');
    run.context=new AudioContextClass();
    await run.context.resume();
    run.nextTime=run.context.currentTime+0.04;

    const voice=$('voice').value;
    const speed=parseFloat($('speed').value);
    const pitchShift=parseFloat($('pitch').value);
    const seed=parseInt($('seed').value||'1234',10);
    const results=[];
    const prebuffer=[];
    let prebufferedSamples=0;
    const prebufferTarget=Math.round(state.meta.sampleRate*0.9);

    for (let i=0;i<jobs.length;i++) {
      if (run.cancelled) return;
      setStatus(jobs.length===1?'Erzeuge Audio …':`Erzeuge Abschnitt ${i+1}/${jobs.length} …`);
      // Vary the noise sequence per chunk while keeping the user-selected seed meaningful.
      const result=await synthesizePhonemes(jobs[i],voice,speed,pitchShift,(seed+i*7919)>>>0);
      if (run.cancelled) return;
      results.push(result);
      run.generated++;
      run.totalFrames+=result.frames;
      run.totalTokens+=result.tokens;

      if (run.scheduled.length===0) {
        prebuffer.push(result);
        prebufferedSamples+=result.samples.length;
        // Buffer about one second (or several very short sentences) before the first
        // start, then keep the producer running while playback catches up.
        if (prebufferedSamples>=prebufferTarget || i+1===jobs.length) {
          for (const pending of prebuffer.splice(0)) scheduleSegment(run,pending,i);
          prebufferedSamples=0;
        }
      } else {
        scheduleSegment(run,result,i);
      }
      updateStreamStatus(run);
    }

    if (run.cancelled) return;
    finalizeGeneratedAudio(run,results);
    setStatus(run.total===1?'Audio erzeugt. Wiedergabe läuft.':'Alle Abschnitte erzeugt. Wiedergabe läuft.','ok');
  } catch (error) {
    console.error(error);
    if (!run.cancelled) {
      cancelRun(run,'');
      setStatus(error.message ?? String(error),'error');
    }
  } finally {
    if (state.activeRun===run) {
      state.generating=false;
      $('generate').disabled=!state.ready;
    }
  }
}

function updateByteCount() {
  const count=utf8Bytes($('text').value);
  const el=$('byteCount');
  el.textContent=`${count} / ${MAX_INPUT_BYTES} Bytes`;
  el.dataset.kind=count>MAX_INPUT_BYTES?'error':'info';
}
function wireUi() {
  $('generate').addEventListener('click',synthesize);
  $('stop').addEventListener('click',()=>cancelRun(state.activeRun));
  $('text').addEventListener('input',updateByteCount);
  $('speed').addEventListener('input',()=>{$('speedValue').textContent=`${parseFloat($('speed').value).toFixed(2)}×`;});
  $('pitch').addEventListener('input',()=>{$('pitchValue').textContent=`${parseFloat($('pitch').value).toFixed(1)} Halbtöne`;});
  $('randomSeed').addEventListener('click',()=>{$('seed').value=String(Math.floor(Math.random()*1000000));});
  const select=$('voice');
  select.innerHTML='<option value="s07">s07 (Studio)</option>';
  updateByteCount();
}

wireUi();
setStatus('Modelle werden geladen …');
initialize().then(()=>populateVoices()).catch(()=>{});
