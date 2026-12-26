import {FaceLandmarker,ImageSegmenter,FilesetResolver} from './models/vision_bundle.mjs'
const clip=(x,a,b)=>Math.max(a,Math.min(b,x)),len=Math.hypot,round=Math.round;
const luma=a=>.299*a[0]+.587*a[1]+.114*a[2];
function canvas(w,h=w){return Object.assign(document.createElement('canvas'),{width:w,height:h})}
let engine;
async function init(){
 const set=await FilesetResolver.forVisionTasks(new URL('./models',import.meta.url).href);
 const task=n=>({baseOptions:{modelAssetPath:new URL('./models/'+n,import.meta.url).href,delegate:'CPU'},runningMode:'IMAGE'});
 let face=await FaceLandmarker.createFromOptions(set,{...task('face.task'),numFaces:3,minFaceDetectionConfidence:.45,minFacePresenceConfidence:.5});
 try{
 const hair=await ImageSegmenter.createFromOptions(set,{...task('hair.tflite'),outputCategoryMask:false,outputConfidenceMasks:true});
 return {face,hair}
 }catch(e){face.close();throw e}
}
const median=arr=>arr.sort((a,b)=>luma(a)-luma(b))[arr.length>>1]
export async function avatar(img){
 if(!engine)engine=init().catch(e=>{engine=null;throw e});
 const {face,hair}=await engine;
 const k=Math.min(1,1080/Math.max(img.width,img.height)),w=round(img.width*k),h=round(img.height*k),pic=canvas(w,h);
 pic.getContext('2d').drawImage(img,0,0,w,h);
 const found=face.detect(pic).faceLandmarks;
 if(!found.length)throw Error('没有检测到清晰人脸，请用正面近照');
 if(found.length>1)throw Error('检测到多人，请先裁成单人照');
 const pts=found[0].map(p=>[p.x*w,p.y*h,p.z*w]);
 const center=ids=>ids.reduce(([x,y],i)=>[x+pts[i][0]/ids.length,y+pts[i][1]/ids.length],[0,0]);
 const [u,v]=center([33,133]),[a,b]=center([263,362]),roll=Math.atan2(b-v,a-u);
 const cos=Math.cos(roll),sin=Math.sin(roll),cx=(u+a)/2,cy=(v+b)/2;
 const F=pts.map(([x,y,z])=>[(x-cx)*cos+(y-cy)*sin,(y-cy)*cos-(x-cx)*sin,z]);
 const width=F[454][0]-F[234][0];
 if(width<54||Math.abs(F[1][0])>width*.19)throw Error('请选更近一些的正面照，避免大角度侧脸');
 const scale=203/width,chin=F[152][1]*scale;
 if(chin<70||chin>230)throw Error('请换一张平视镜头的照片');
 const height=clip(101+(chin-157)*.74,84,126),eyeY=60-height;
 const N=512,side=N/500,ey=258;
 const base=canvas(N),c=base.getContext('2d',{willReadFrequently:true});
 c.fillStyle='#d7c7bb';c.fillRect(0,0,N,N);
 c.translate(N/2,ey);c.scale(scale*side,scale*side);c.rotate(-roll);c.translate(-cx,-cy);c.drawImage(pic,0,0);
 const pixels=c.getImageData(0,0,N,N).data;
 const P=F.map(([x,y,z])=>[x*scale,y*scale,z*scale]);
 const sample=(x,y)=>{let j=4*(clip(round(x*side+N/2),0,N-1)+N*clip(round(y*side+ey),0,N-1));return Array.from(pixels.subarray(j,j+3))};
 function swatch(indices){
  let all=[];
  for(let i of indices)for(let dx=-3;dx<=3;dx+=2)for(let dy=-3;dy<=3;dy+=2)all.push(sample(P[i][0]+dx,P[i][1]+dy));
  return median(all)
 }
 let skin=swatch([50,280,117,346,123,352,205,425,36,266,6]),irises=swatch([468,473,469,474]),lip=swatch([17,84,314,0]);
 const mask=hair.segment(base);let map;
 try{
  const masks=mask.confidenceMasks,m=masks[masks.length-1];
  map=m.getAsFloat32Array().slice();
  if(m.width!==N||m.height!==N)throw Error('分割图尺寸异常')
 }finally{mask.close()}
 let hc=[],top=0,depth=0;
 for(let j=0;j<N;j+=3)for(let i=0;i<N;i+=3){
  const x=(i-N/2)/side,y=(j-ey)/side;
  if(map[i+N*j]>.62&&Math.abs(x)<154&&(y<-23||Math.abs(x)>75)){
   hc.push(sample(x,y));top=Math.min(top,y);depth=Math.max(depth,y)
  }
 }
 const strand=hc.length?median(hc):swatch([70,300]),hairLum=luma(strand);
 const hairScale=clip((185+eyeY)/Math.max(20,-top),.45,1.16);
 const mw=172,mh=176,bytes=new Uint8Array(mw*mh);
 for(let j=0;j<mh;j++)for(let i=0;i<mw;i++){
  let x=(i-mw/2)*2,y=j*2-200-eyeY;
  let xx=x*(.99+.0008*Math.max(0,-y-28)+.0006*Math.max(0,y-22)),yy=y<0?y/hairScale:y*chin/height;
  let n=0,br=0;
  for(let du=-1;du<=1;du++)for(let dv=-1;dv<=1;dv++){
    const ix=round(xx*side+N/2)+du,iy=round(yy*side+ey)+dv;
    if(ix<0||ix>=N||iy<0||iy>=N)continue;
    const q=iy*N+ix;n+=map[q];br+=pixels[q*4+1];
  }
  let alpha=clip((n/9-.20)*1.8,0,1)*clip((171-Math.abs(x))/10,0,1)*clip((j-2)/5,0,1)*clip((169-j)/13,0,1);
  if(yy>0&&Math.abs(xx)<68)alpha=0;
  alpha*=clip((j<75?Math.sqrt(Math.max(0,1-((x/167)**2)))*84+j-84:100)/8,0,1)
  const light=clip(round(7+(br/9-hairLum)/6),0,15);
  bytes[i+mw*j]=alpha<.04?0:(round(alpha*15)<<4)|light
 }
 // Retain locks rooted over this forehead, removing stray background and other people.
 const connected=new Uint8Array(mw*mh),queue=[];
 for(let y=0;y<67;y++)for(let x=42;x<130;x++){
  let j=y*mw+x;
  if(bytes[j]>=184&&y<58){connected[j]=1;queue.push(j)}
 }
 for(let k=0;k<queue.length;k++){
  const i=queue[k],x=i%mw,y=Math.floor(i/mw);
  for(const j of [i+1,i-1,i-mw,i+mw]){
   if(connected[j]||bytes[j]<96||j<0||j>=bytes.length)continue;
   if(y>67&&Math.abs(x-86)>66&&Math.abs(x-86)<Math.abs(j%mw-86))continue;
   connected[j]=1;queue.push(j)
  }
 }
 const long=[0,0];
 for(let i=0;i<bytes.length;i++){
  if(!connected[i])bytes[i]=0;
  else if(i/mw>103)long[+(i%mw>86)]++
 }
 for(let i=0;i<bytes.length;i++){
  let x=i%mw,y=Math.floor(i/mw);
  if(long[0]+long[1]<360&&y>74&&Math.abs(x-86)>43){
   const r=Math.hypot((x-86)/71,(y-68)/27);
   if(r>1)bytes[i]=0
  }
 }
 const point=(i)=>{
  let [x,y]=P[i];let z=y/chin;
  let x2=x*(1+.075*clip(z*1.8,0,1));
  return [round(x2*10)/10,round((eyeY+(y<0?y*.90:y*height/chin))*10)/10]
 }
 const get=ids=>ids.map(point);
 const jaw=get([10,338,297,332,284,251,389,356,454,323,361,288,397,365,379,378,400,377,152,148,176,149,150,136,172,58,132,93,234,127,162,21,54,103,67,109]);
 for(let i=1;i<18;i++){
   const l=jaw[36-i],r=jaw[i],span=(r[0]-l[0])/2,avg=(r[1]+l[1])/2;
   l[0]=.23*l[0]-.77*span;r[0]=.23*r[0]+.77*span;
   l[1]=.34*l[1]+.66*avg;r[1]=.34*r[1]+.66*avg
 }
 const eyes=[get([33,246,161,160,159,158,157,173,133,155,154,153,145,144,163,7]),get([263,466,388,387,386,385,384,398,362,382,381,380,374,373,390,249])];
 const brows=[get([46,53,52,65,55,107,66,105,63,70]),get([276,283,282,295,285,336,296,334,293,300])];
 const lips=get([61,185,40,39,37,0,267,269,270,409,291,375,321,405,314,17,84,181,91,146]);
 const nose=get([98,2,327,1,6]),gap=len(u-a,v-b)*scale/2;
 const darkRow=(x,y)=>[-4,-2,0,2,4].map(d=>luma(sample(x+d,y))).reduce((a,b)=>a+b)/5;
 const bridge=Math.min(...Array.from({length:36},(_,i)=>darkRow(0,i-21)));
 const glasses=bridge<luma(skin)*.74&&[-1,1].some(s=>Math.min(...Array.from({length:30},(_,i)=>darkRow(s*(gap+32),i-19)))<luma(skin)*.61);
 const beard=luma(swatch([175,140,369,18,32,262]))<.59*luma(skin);
 const browDensity=clip((luma(skin)-luma(swatch([52,65,105,295,282,334])))/Math.max(24,luma(skin)),0,1);
 const hairAt=(x,y)=>map[Math.round(ey+y*side)*N+Math.round(N/2+x*side)]||0;
 const outfit=readOutfit(pic,pts,P,scale,roll,cx,cy,chin,skin,strand,hairAt);
 let paint;
 try{paint=await paintFromPhoto(img,roll,cx/k,cy/k,scale*k,gap)}catch(error){console.warn(error)}
 const cloth=median([-.5,-.32,0,.32,.5].map(x=>sample(x*143,chin+64)));
 let accent='#'+cloth.map((v,i)=>round(v*.78+[46,24,32][i]).toString(16).padStart(2,'0')).join('');
 return {style:3,h:4,s:4,glasses,accent,suit:luma(cloth)<56,marked:false,gap:clip(gap,37,59),eye:1,soft:.58,
 mesh:{paint,v:3,outfit,chin,eyeY,skin,strand,irises,lip,beard,browDensity,eyes,brows,nose,lips,jaw,hair:btoa(String.fromCharCode(...bytes))}}
}

// All lengths are in the eye-aligned portrait's coordinates (face width 203).
// Sample from the full image, not the padded square used for hair segmentation.
function readOutfit(pic,pts,P,scale,roll,cx,cy,chin,skin,strand,hairAt){
 const w=pic.width,h=pic.height,px=pic.getContext('2d').getImageData(0,0,w,h).data;
 const {round,abs,min,max,cos,sin}=Math;
 const light=a=>.3*a[0]+.59*a[1]+.11*a[2];
 const diff=(a,b)=>max(abs(a[0]-b[0]),abs(a[1]-b[1]),abs(a[2]-b[2]));
 const mid=arr=>arr.sort((a,b)=>a-b)[arr.length>>1];
 const med=arr=>[0,1,2].map(i=>mid(arr.map(a=>a[i])));
 const rgb=a=>a.map(v=>max(0,min(255,round(v))));
 const mix=(a,b,t)=>rgb(a.map((v,i)=>v*(1-t)+b[i]*t));
 const chroma=(a,b)=>max(abs(a[0]-a[1]-b[0]+b[1]),abs(a[1]-a[2]-b[1]+b[2]),abs(a[0]-a[2]-b[0]+b[2]));
 const same=(a,b,cut=29)=>diff(a,b)<cut&&chroma(a,b)<cut*.91;
 const isSkin=a=>{
  const k=light(a)/max(1,light(skin));
  return k>.49&&k<1.22&&a[0]>a[2]+7&&chroma(a,skin.map(v=>k*v))<max(10,(skin[0]-skin[2])*.36)
 };
 const ax=cos(roll)/scale,ay=sin(roll)/scale;
 function pixel(x,y){
  const u=round(cx+x*ax-y*ay),v=round(cy+x*ay+y*ax);
  if(u<0||v<0||u>=w||v>=h)return null;
  let i=(u+v*w)*4;
  return px[i+3]<190?null:[px[i],px[i+1],px[i+2]]
 }
 const sides=[-1,1];
 // Look for a small isolated metallic glint near the earlobe. Do not
 // attribute bright hair/background edges to an earring.
 const earrings=sides.map((s,j)=>{
  if(scale>2.65)return false;
  const center=P[j?454:234][0],seen=new Set();
  for(let x=-7;x<=18;x+=1.3)for(let y=.28*chin;y<.58*chin;y+=1.3){
   const u=center+s*x,a=pixel(u,y);
   if(!a||light(a)<166||a[2]<93||a[1]<150)continue;
   const near=[[5,0],[-5,0],[0,-5],[0,5]].map(([p,q])=>pixel(u+p,y+q));
   if(near.some(t=>!t)||!near.some(isSkin)||near.some(t=>light(t)>light(a)-39))continue;
   seen.add(round((x+7)/(scale+1))+':'+round(y/(scale+1)));
  }
  return seen.size>=2
 });
 const fallback={kind:'tee',base:[202,194,221],inner:[254,245,230],trim:[152,134,177],pattern:'plain',tie:false,earrings,necklace:false,visible:false};
 // Heads often tilt more than torsos. Blend the measured head rotation
 // with the gravity axis below the chin.
 const shift=y=>(P[152][0]||0)*.52+sin(roll)*(.31*chin+.66*y);
 const at=(x,y)=>pixel(x+shift(y),chin+y);
 const useMask=(x,y)=>hairAt&&chin+y<239&&hairAt(x+shift(y),chin+y)>.52;
 const locks=sides.map(s=>{
  let occupied=0;
  for(let x=79;x<134;x+=6)for(let y=-31;y<17;y+=6){
   const p=at(x*s,y);
   if(useMask(x*s,y)||p&&same(p,strand,21))occupied++;
  }
  return occupied>23
 });
 function fabric(x,y){
  const a=at(x,y);
  if(!a||abs(x)<75&&isSkin(a)||useMask(x,y))return null;
  if(abs(x)>66&&locks[+(x>0)]&&same(a,strand,22)&&y<125){
   const high=at(x,-12);
   if(high&&same(high,a,23))return null;
  }
  return a
 }
 const collect=(lo,hi,a,b,pick=fabric,step=5)=>{
  const list=[];
  for(let y=a;y<=b;y+=step)for(let x=lo;x<=hi;x+=step)for(const s of sides){
   const p=pick(s*x,y);if(p)list.push(p);
  }
  return list
 };
 // Cluster by tone and chroma separately so well-lit and shaded sides of
 // the same jacket vote together. Keep only aggregate colours.
 function dominant(list,def){
  if(!list.length)return def;
  let win=[],best=0;
  const stride=max(1,round(list.length/52));
  for(let i=0;i<list.length;i+=stride){
   const a=list[i],cluster=list.filter(b=>diff(a,b)<43&&chroma(a,b)<33);
   if(cluster.length>best){win=cluster;best=cluster.length}
  }
  return med(win)
 }
 const shoulder=collect(62,120,65,191),upper=collect(60,84,29,62);
 const chest=collect(10,61,87,208),shallow=collect(28,61,36,84);
 if(shoulder.length+upper.length+chest.length+shallow.length<48)return fallback;
 let base=dominant(shoulder.length>=65?shoulder:upper.concat(shallow,chest),fallback.base);
 const center=collect(12,39,52,126),core=collect(0,25,115,189);
 let inner=dominant(center.concat(core),base);
 const across=collect(30,108,85,195),alt=across.filter(p=>diff(p,base)>45);
 let trim=alt.length>across.length*.12?dominant(alt,base):mix(base,light(base)>158?[80,75,90]:[252,246,229],.3);
 const pair=(x0,x1,y0,y1,goal,tol=42)=>sides.every(s=>{
  let n=0,k=0;
  for(let x=x0;x<=x1;x+=4)for(let y=y0;y<=y1;y+=5){
   let p=fabric(s*x,y);if(!p)continue;
   n++;if(same(p,goal,tol))k++;
  }
  return n>=8&&k/n>.31
 });
 const front=collect(22,49,32,97),tip=collect(0,9,59,134);
 const collar=dominant(front,inner),knot=dominant(tip,inner);
 const contrast=(a,b)=>diff(a,b)>49||chroma(a,b)>41;
 const lapels=pair(19,42,37,101,collar)&&contrast(collar,base);
 const layered=contrast(base,inner)&&pair(8,31,85,178,inner)&&pair(66,105,79,150,base,54);
 const tie=tip.length>=16&&lapels&&light(collar)>128&&light(collar)-light(knot)>62&&
  tip.filter(p=>same(p,knot,42)).length>.55*tip.length&&pair(14,29,57,112,collar,46);
 // Distinguish patterned fabric from shading: require repeated signed
 // transitions on multiple adjacent scanlines, away from the neckline.
 function repeats(vertical){
  let good=0,n=0;
  for(let s of sides)for(let i=0;i<9;i++){
   let prev=null,last=0,turns=0,num=0,active=0;
   for(let j=0;j<50;j++){
    const x=vertical?51+i*8:28+j*2,y=vertical?76+j*2.5:90+i*12;
    const a=fabric(s*x,y);
    if(!a){prev=null;continue}
    num++;
    if(prev){
     const d=light(a)-light(prev);
     if(abs(d)>37&&Math.sign(d)!==last&&j-active>=2){turns++;active=j;last=Math.sign(d)}
    }
    prev=a
   }
   if(num>21){n++;if(turns>=4)good++}
  }
  return n>=4&&good/n>.41
 }
 let bands=repeats(true),bars=repeats(false);
 const pattern=bands&&bars?'plaid':bands||bars?'stripe':'plain';
 // The collar of an open shirt widens at the jaw and converges below
 // it. A neck chain must follow both sides of a shallow arc on skin.
 function neckline(x){
  let last=0;
  for(let y=8;y<155;y+=4){
   const a=at(x,y);
   if(!a||y-last>16)break;
   if(isSkin(a))last=y
  }
  return last
 }
 const v=neckline(0)>65&&neckline(0)-(neckline(-32)+neckline(32))/2>28;
 let necklace=false;
 if(!tie&&scale<2.6){
  for(let d=32;d<128;d+=3){
   const hits=sides.map(s=>{
    let n=0;
    for(let x=3;x<43;x+=4){
     const y=d-x*x*.011;
     let p=at(x*s,y),u=at(x*s,y-6),b=at(x*s,y+6);
     if(p&&u&&b&&isSkin(u)&&isSkin(b)&&light(p)>max(light(u),light(b))+21)n++;
    }
    return n
   });
   if(min(...hits)>=3&&hits[0]+hits[1]>=8){necklace=true;break}
  }
 }
 // Require two distinct near-vertical cords before guessing a hoodie.
 const cords=sides.every(s=>{
  for(let x=32;x<=64;x+=3){
   let n=0;
   for(let y=77;y<156;y+=5){
    let a=at(s*x,y),l=at(s*x-7,y),r=at(s*x+7,y);
    if(a&&l&&r&&same(l,r,34)&&contrast(a,l)&&contrast(a,r))n++;
   }
   if(n>8)return true
  }
  return false
 });
 let kind='tee';
 const raised=pair(86,120,7,57,base,62)&&pair(66,105,78,132,base,60);
 if(tie||lapels&&light(collar)>164&&light(base)<101&&pattern==='plain')kind='suit';
 else if((cords||raised&&light(inner)>light(base)+30)&&pattern==='plain')kind='hoodie';
 else if(layered)kind='jacket';
 else if(lapels||pattern==='plaid')kind='collar';
 else if(v)kind='vneck';
 if(kind==='suit'||kind==='collar')inner=collar;
 if(tie)trim=knot;
 return {kind,base:rgb(base),inner:rgb(inner),trim:rgb(trim),pattern,tie,earrings,necklace,visible:true}
}

async function paintFromPhoto(pic,roll,cx,cy,scale,gap){
 try{return await paintSize(pic,roll,cx,cy,scale,gap,512)}
 catch(e){console.warn('高清绘制不可用，将重试标准尺寸',e);return paintSize(pic,roll,cx,cy,scale,gap,288)}
}
async function paintSize(pic,roll,cx,cy,scale,gap,size){
 const factor=size/288,fac=26.5/gap,buf=canvas(size),ctx=buf.getContext('2d');
 ctx.fillStyle='#808080';ctx.fillRect(0,0,size,size);ctx.scale(factor,factor);ctx.translate(144,133);
 ctx.imageSmoothingQuality='high';ctx.scale(fac*scale,fac*scale);ctx.rotate(-roll);ctx.translate(-cx,-cy);ctx.drawImage(pic,0,0);
 const bytes=ctx.getImageData(0,0,size,size),raw=bytes.data,tensor=new Float32Array(size*size*3);
 for(let i=0,j=0;i<raw.length;i+=4,j+=3){tensor[j]=raw[i+2];tensor[j+1]=raw[i+1];tensor[j+2]=raw[i]}
 const {cartoon}=await import('./toon-hd.mjs');
 const result=await cartoon(tensor,size);
 for(let i=0,j=0;i<raw.length;i+=4,j+=3){raw[i]=result[j+2];raw[i+1]=result[j+1];raw[i+2]=result[j]}
 ctx.putImageData(bytes,0,0);
 const {face,hair}=await engine;
 const hit=face.detect(buf).faceLandmarks[0];
 if(!hit)throw Error('手办定位失败');
 const pt=i=>[hit[i].x*size,hit[i].y*size];
 const mid=(a,b)=>pt(a).map((v,k)=>(v+pt(b)[k])/2);
 const [ox,oy]=mid(33,263),sw=pt(454)[0]-pt(234)[0],bottom=pt(152)[1]-oy;
 if(!(sw>70*factor&&sw<211*factor&&bottom>50*factor&&bottom<153*factor))throw Error('手办定位失败');
 const oval=[10,338,297,332,284,251,389,356,454,323,361,288,397,365,379,378,400,377,152,148,176,149,150,136,172,58,132,93,234,127,162,21,54,103,67,109].map(pt);
 const msk=canvas(size),c=msk.getContext('2d');c.fillStyle='#fff';
 c.beginPath();for(let [x,y] of oval)c.lineTo(x,y);c.closePath();c.fill();
 c.beginPath();c.ellipse(ox,oy-.22*sw,sw*.476,.51*sw,0,0,Math.PI*2);c.fill();
 const head=c.getImageData(0,0,size,size).data;
 const resultMask=hair.segment(buf);
 let hairAlpha;
 try{const layers=resultMask.confidenceMasks;hairAlpha=layers[layers.length-1].getAsFloat32Array().slice()}finally{resultMask.close()}
 let top=oy,extent=0;
 // Keep only hair contiguous with the head. Remove all background before persistence.
 const valid=new Uint8Array(size*size),queue=[];
 for(let i=0;i<valid.length;i++){
  const x=i%size,y=(i/size)|0;
  if(hairAlpha[i]>.6&&Math.abs(x-ox)<.39*sw&&y<oy-sw*.21&&y>oy-sw*1.03){valid[i]=1;queue.push(i)}
 }
 for(let j=0;j<queue.length;j++){
  const n=queue[j],x=n%size,y=(n/size)|0;
  if(hairAlpha[n]>.74){top=Math.min(top,y);extent=Math.max(extent,Math.abs(x-ox))}
  for(const k of [n+1,n-1,n+size,n-size])if(!valid[k]&&hairAlpha[k]>.26&&Math.abs(k%size-x)<=1){valid[k]=1;queue.push(k)}
 }
 const norm=a=>clip(a,0,1);
 for(let i=0;i<valid.length;i++){
  const x=(i%size-ox)/sw,y=(((i/size)|0)-oy)/bottom;
  const v=valid[i]?norm((hairAlpha[i]-.50)*2.65):0;
  const warm=norm((raw[i*4]-raw[i*4+2]-9)/18);
  const ear=warm*norm((1-((Math.abs(x)-.491)/.081)**2-((y-.212)/.197)**2)*6);
  const rim=norm((.97-Math.abs(x))*18)*norm((1.91-y)*4);
  raw[i*4+3]=255*Math.max(head[i*4+3]/255,v*rim,ear);
  if(!raw[i*4+3])raw.fill(0,i*4,i*4+3)
 }
 // Clean the matte at the hairline without throwing away individual curls.
 const temp=new Float32Array(valid.length);
 for(let i=0;i<valid.length;i++)temp[i]=raw[i*4+3]/255;
 for(let i=size+1;i<valid.length-size-1;i++){
  const avg=(temp[i-1]+temp[i+1]+temp[i-size]+temp[i+size]+temp[i]*2)*.16667;
  if(temp[i]>0)raw[i*4+3]=255*norm((avg-.15)*1.29)
 }
 // Preserve the light/dark transitions on lashes, lips, rims and hair. Use
 // a bounded luminance correction only inside the fully opaque region.
 const colors=raw.slice();
 for(let i=2*size+2;i<valid.length-2*size-2;i++){
  const k=i*4;if(raw[k+3]!==255)continue;
  const yy=(i/size|0)-oy,xx=Math.abs(i%size-ox);
  const edges=yy<.15*bottom||Math.abs(yy-.64*bottom)<.13*bottom&&xx<.25*sw;
  const lum=j=>.27*colors[j]+.62*colors[j+1]+.11*colors[j+2];
  const n=4*size;
  if(Math.min(colors[k-n*2+3],colors[k+n*2+3],colors[k+11],colors[k-5])<233)continue;
  const avg=(lum(k-4)+lum(k+4)+lum(k-n)+lum(k+n)+lum(k-8)+lum(k+8)+lum(k-2*n)+lum(k+2*n))*.125;
  const diff=lum(k)-avg;
  const tone=clip(diff*(edges?.64:.28)*norm((Math.abs(diff)-1.6)/5),-14,14);
  raw[k]+=tone;raw[k+1]+=tone;raw[k+2]+=tone
 }
 const bin=[];
 for(let i=0;i<raw.length;i+=16384)bin.push(String.fromCharCode(...raw.subarray(i,i+16384)));
 // Keep layout coordinates in the same units as older saved dolls.
 const scaled=xy=>xy.map(x=>x/factor);
 return {size,ox:ox/factor,oy:oy/factor,sw:sw/factor,bottom:bottom/factor,top:top/factor,extent:extent/factor,
  oval:oval.map(scaled),eyes:[mid(33,133),mid(362,263)].map(scaled),irises:[pt(468),pt(473)].map(scaled),mouth:scaled(mid(13,14)),mouthWidth:(pt(291)[0]-pt(61)[0])/factor,data:btoa(bin.join(''))}
}
