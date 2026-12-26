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
 const cloth=median([-.5,-.32,0,.32,.5].map(x=>sample(x*143,chin+64)));
 let accent='#'+cloth.map((v,i)=>round(v*.78+[46,24,32][i]).toString(16).padStart(2,'0')).join('');
 return {style:3,h:4,s:4,glasses,accent,suit:luma(cloth)<56,marked:false,gap:clip(gap,37,59),eye:1,soft:.58,
 mesh:{v:1,eyeY,skin,strand,irises,lip,beard,browDensity,eyes,brows,nose,lips,jaw,hair:btoa(String.fromCharCode(...bytes))}}
}
