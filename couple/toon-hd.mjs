// The bundled Apache-2.0 DCT-Net head network is convolutional. Adapt only
// spatial tensor metadata, reshape and resize constants. No parameter changes.
import {loadLiteRt, loadAndCompile, Tensor} from './toon/core.js';
function resizeGraph(bytes,size){
 if(size===288)return bytes;
 const view=new DataView(bytes.buffer,bytes.byteOffset,bytes.length);
 const int=p=>view.getInt32(p,true),short=p=>view.getUint16(p,true);
 const field=(t,n)=>{const base=t-int(t),pos=4+2*n,o=pos<short(base)?short(base+pos):0;return o?t+o:0};
 const vector=(t,n)=>{const p=field(t,n);return p?p+int(p):0};
 const ref=(v,k)=>{const p=v+4+4*k;return p+int(p)};
 const root=int(0),tensors=vector(ref(vector(root,2),0),0),buffers=vector(root,4);
 if(int(tensors)!==128||![448,512,576].includes(size))throw Error('模型版本不支持高清尺寸');
 const edits=new Map();
 let paddingRef;
 for(let i=0;i<int(tensors);i++){
   const t=ref(tensors,i),shape=vector(t,0);
   if(i===45){
    if(int(shape)!==4||int(shape+8)!==288||int(shape+12)!==288||int(shape+16)!==1)throw Error('边缘尺寸异常');
    edits.set(shape+8,size);edits.set(shape+12,size);
    paddingRef=field(ref(buffers,int(field(t,2))),0);
    if(!paddingRef||int(paddingRef+int(paddingRef))!==288*288*4)throw Error('边缘参数异常')
   }
   if(i===0||i>=54){
    if(!shape||![3,4].includes(int(shape)))throw Error('模型尺寸异常');
    const start=shape+(int(shape)===4?8:4);
    const n=int(start);
    if(n!==int(start+4)||![288,144,72].includes(n))throw Error('图层尺寸异常');
    edits.set(start,n*size/288);edits.set(start+4,n*size/288);
   }
   if([40,42,43,44].includes(i)){
    const id=int(field(t,2)),vec=vector(ref(buffers,id),0);
    const start=vec+(i<43?8:4);
    if(int(start)!==(i===44?144:288)||int(start)!==int(start+4))throw Error('缩放参数不匹配');
    edits.set(start,i===44?size/2:size);edits.set(start+4,i===44?size/2:size)
   }
 }
 for(const [p,v] of edits)view.setInt32(p,v,true);
 // Regenerate the normalization plane for the 3x3 filter: 9/9 in
 // the interior, 9/6 on a border and 9/4 at a corner.
 const end=(bytes.length+19)&~15,updated=new Uint8Array(end+size*size*4);
 updated.set(bytes);
 const header=new DataView(updated.buffer);
 header.setUint32(paddingRef,end-4-paddingRef,true);
 header.setUint32(end-4,size*size*4,true);
 const norm=new Float32Array(updated.buffer,end);
 norm.fill(1);norm.fill(1.5,0,size);norm.fill(1.5,norm.length-size);
 for(let y=0;y<size;y++){norm[y*size]*=1.5;norm[(y+1)*size-1]*=1.5}
 return updated
}
const file=name=>new URL('./toon/'+name,import.meta.url).href;
let runtime,model,queue=Promise.resolve(),modelSize=0;
async function initialize(size){
 runtime??=loadLiteRt(file('litert_wasm_compat_internal.js')).catch(error=>{runtime=null;throw error});
 const [,response]=await Promise.all([runtime,fetch(file('toon3d.tflite'))]);
 if(!response.ok)throw Error('加载卡通模型失败');
 const bytes=resizeGraph(new Uint8Array(await response.arrayBuffer()),size);
 return loadAndCompile(bytes,{accelerator:'wasm'})
}
async function run(input,size){
 if(modelSize!==size){model?.delete?.();model=null;modelSize=size}
 model??=await initialize(size);
 const tensor=new Tensor(input,[size,size,3]);
 let out;
 try{
  out=await model.run(tensor);
  const data=out[0].toTypedArray();
  if(!(data instanceof Uint8Array)||data.length!==input.length)throw Error('图像尺寸不匹配');
  return data.slice()
 }finally{if(out)for(const t of out)t.delete();tensor.delete()}
}
export function cartoon(input,size=512){
 const task=queue.then(()=>run(input,size));queue=task.catch(()=>{});return task
}
