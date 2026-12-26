// One short sample stays in this worker and is discarded after synthesis.
let model,ready,fail;
const status=text=>self.postMessage({status:text});
const prefix='sherpa-onnx-wasm-main-tts';
const bytes=186119433,step=16777216;
async function boot(){
 const buf=new Uint8Array(bytes);let done=0,next=0;
 async function getParts(){
  while(next<Math.ceil(bytes/step)){
   const i=next++,p='part'+String(i).padStart(2,'0');
   for(let attempt=0;attempt<3;attempt++){
    try{
     const response=await fetch(p,{cache:attempt?'reload':'force-cache'});
     if(!response.ok)throw Error('download '+response.status);
     const chunk=new Uint8Array(await response.arrayBuffer());
     if(chunk.length!==Math.min(step,bytes-i*step))throw Error('incomplete');
     buf.set(chunk,i*step);done+=chunk.length;
     status('正在加载语音模型 '+Math.round(done/bytes*100)+'%');break
    }catch(e){if(attempt===2)throw e}
   }
  }
 }
 status('正在加载语音模型 0%');
 await Promise.all([getParts(),getParts(),getParts()]);
 status('正在准备音色，请保持页面打开');
 await new Promise((resolve,reject)=>{
  self.Module={getPreloadedPackage:()=>buf.buffer,print:()=>{},printErr:()=>{},
   onAbort:()=>reject(Error('memory')),onRuntimeInitialized(){
    try{
     delete self.Module.getPreloadedPackage;
     model=createOfflineTts(self.Module);
     if(!model)throw Error('init');
     resolve()
    }catch(e){reject(e)}
   }};
  importScripts('sherpa-onnx-tts.js',prefix+'.js')
 })
}
self.onmessage=async e=>{
 try{
  if(!model)await boot();
  const {pcm,rate,ref,words}=e.data;
  const clips=[];
  for(let i=0;i<words.length;i++){
   status('正在合成「'+['道歉','哄哄','抱抱'][i]+'」 · '+(i+1)+'/3');
   const result=model.generateWithConfig(words[i],{referenceAudio:pcm,referenceSampleRate:rate,referenceText:ref,numSteps:4,speed:1});
   if(result.sampleRate!==24000||!result.samples.length)throw Error('output');
   const a=new Float32Array(result.samples);
   let peak=0;
   for(let v of a)peak=Math.max(peak,Math.abs(v));
   if(!(peak>.001))throw Error('empty');
   const gain=Math.min(4,.92/peak);
   for(let j=0;j<a.length;j++)a[j]*=gain;
   clips.push(a)
  }
  self.postMessage({clips},clips.map(a=>a.buffer))
 }catch(e){self.postMessage({error:String(e).slice(0,120)})}
}
