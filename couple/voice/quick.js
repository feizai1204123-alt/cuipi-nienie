'use strict';
// On-device inference. Cache static model files only, never an utterance.
const modelBytes=186119433, partBytes=16777216, prefix='sherpa-onnx-wasm-main-tts';
let model,loading,busy=false;
const send=(status,progress=null)=>self.postMessage({status,progress});
async function boot(){
 let cache=null;
 try{cache=await self.caches.open('nienie-zipvoice-186119433-v1')}catch{}
 const data=new Uint8Array(modelBytes);
 const loaded=new Uint32Array(Math.ceil(modelBytes/partBytes));
 let next=0,last=-1,network=false;
 function progress(){
  const pct=Math.floor(loaded.reduce((a,b)=>a+b,0)*100/modelBytes);
  if(pct<=last)return;last=pct;
  send((network?'加载配音模型 ':'读取本机模型 ')+pct+'%',pct)
 }
 async function part(i){
  const base=i*partBytes,size=Math.min(partBytes,modelBytes-base);
  const url=new URL('part'+String(i).padStart(2,'0'),self.location.href).href;
  for(let n=0;n<3;n++){
   try{
    loaded[i]=0;
    let res;
    if(!n&&cache)try{res=await cache.match(url)}catch{}
    const hit=!!res;
    if(!res){network=true;res=await fetch(url,{cache:n?'reload':'force-cache'})}
    if(!res.ok)throw Error('network');
    const write=chunk=>{
     if(loaded[i]+chunk.length>size)throw Error('size');
     data.set(chunk,base+loaded[i]);loaded[i]+=chunk.length;progress()
    };
    if(res.body?.getReader){
     const reader=res.body.getReader();
     try{
      for(;;){const p=await reader.read();if(p.done)break;write(p.value)}
     }finally{reader.releaseLock()}
    }else write(new Uint8Array(await res.arrayBuffer()));
    if(loaded[i]!==size)throw Error('incomplete');
    if(!hit&&cache)try{
     await cache.put(url,new Response(data.subarray(base,base+size),{headers:{'Content-Type':'application/octet-stream'}}))
    }catch{cache=null}
    return
   }catch(e){
    if(cache)try{await cache.delete(url)}catch{}
    if(n===2)throw Error('download')
   }
  }
 }
 async function pump(){while(next<loaded.length)await part(next++)}
 progress();
 await Promise.all([pump(),pump(),pump()]);
 send('模型已就绪，正在准备音色…',100);
 await new Promise((resolve,reject)=>{
  self.Module={getPreloadedPackage:()=>data.buffer,print:()=>{},printErr:()=>{},
   onAbort:()=>reject(Error('memory')),onRuntimeInitialized(){
    try{
     delete self.Module.getPreloadedPackage;
     model=createOfflineTts(self.Module);
     if(!model)throw Error('init');
     // The engine retains its own weights. Release the preloaded package now.
     try{const raw=data.buffer;structuredClone(raw,{transfer:[raw]})}catch{}
     resolve()
    }catch(e){reject(e)}
   }};
  importScripts('sherpa-onnx-tts.js',prefix+'.js')
 })
}
self.onmessage=async({data})=>{
 const {kind,id,pcm,rate,ref,words,steps}=data;
 if(kind!=='warm'&&kind!=='run'||kind==='run'&&busy)return;
 if(kind==='run')busy=true;
 try{
  if(!model)await (loading??=boot());
  if(kind==='warm'){self.postMessage({ready:true});return}
  for(let i=0;i<words.length;i++){
   send('正在合成「'+['道歉','哄哄','抱抱'][i]+'」 · '+(i+1)+' / '+words.length);
   const out=model.generateWithConfig(words[i],{referenceAudio:pcm,referenceSampleRate:rate,referenceText:ref,numSteps:steps===4?4:steps===2?2:3,speed:1});
   const a=out.samples;
   if(out.sampleRate!==24000||a.length<7200||a.length>240000)throw Error('output');
   let peak=0;for(let k=0;k<a.length;k++)peak=Math.max(peak,Math.abs(a[k]));
   if(!(peak>.001))throw Error('empty');
   const gain=Math.min(4,.92/peak);
   for(let k=0;k<a.length;k++)a[k]*=gain;
   self.postMessage({id,index:i,clip:a},[a.buffer]);
  }
  self.postMessage({id,done:true})
 }catch(e){self.postMessage({id,error:e.message==='download'?'download':'synth'})}
 finally{if(kind==='run'){pcm.fill(0);busy=false}}
};

