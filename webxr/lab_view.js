// Rigid transforms come from MuJoCo. Positions are in the local table frame.
const vs = `
attribute vec3 position, normal, color;
uniform mat3 rot, camera;
uniform vec3 offset, center;
uniform vec2 size;
varying vec3 rgb;
void main(){
 vec3 pos = camera * (rot*position+offset-center);
 gl_Position=vec4(pos.xy*size,-pos.z,1.0);
 vec3 n=rot*normal;
 float k=max(dot(n,normalize(vec3(-.35,-.45,1.))),0.);
 float sky=max(dot(n,normalize(vec3(.6,.6,.1))),0.);
 vec3 eye=camera*n;
 rgb=color*(.56+.48*k+.19*sky)+.10*pow(max(eye.z,0.),12.);
}`;
const fs = `precision mediump float;
varying vec3 rgb;
void main(){gl_FragColor=vec4(rgb,1.0);}`;
const transpose = a=>[a[0],a[3],a[6],a[1],a[4],a[7],a[2],a[5],a[8]];
export function viewer(canvas,labels){
 const gl=canvas.getContext('webgl',{antialias:true,preserveDrawingBuffer:true});
 if(!gl)throw Error('需要 WebGL，请在浏览器启用硬件加速后重试。');
 const program=gl.createProgram();
 for(const [kind,src] of [[gl.VERTEX_SHADER,vs],[gl.FRAGMENT_SHADER,fs]]){
   const s=gl.createShader(kind); gl.shaderSource(s,src);gl.compileShader(s);
   if(!gl.getShaderParameter(s,gl.COMPILE_STATUS))throw Error(gl.getShaderInfoLog(s));
   gl.attachShader(program,s);
 }
 gl.linkProgram(program);
 if(!gl.getProgramParameter(program,gl.LINK_STATUS))throw Error(gl.getProgramInfoLog(program));
 gl.useProgram(program);gl.enable(gl.DEPTH_TEST);
 const loc=Object.fromEntries(['camera','rot','offset','center','size'].map(k=>[k,gl.getUniformLocation(program,k)]));
 const attrs=['position','normal','color'].map(k=>gl.getAttribLocation(program,k));
 let arms=[],whole=false,buffers=[], frame, config, key, yaw=.34, pitch=.67, zoom=1, follow=false;
 function draw(){
   if(!frame||!config)return;
   const w=canvas.clientWidth,h=canvas.clientHeight,dpr=Math.min(devicePixelRatio,1.75);
   const W=Math.round(w*dpr),H=Math.round(h*dpr);
   if(W!==canvas.width||H!==canvas.height){canvas.width=W;canvas.height=H}
   gl.viewport(0,0,W,H);gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);
   let [x,y,z]=config.plan.center;
   const target=whole?[-.34,0,-.155]:follow?frame.xyz[frame.lane]:[x,y,z+.022];
   const c=Math.cos(yaw),s=Math.sin(yaw),a=Math.sin(pitch),b=Math.cos(pitch);
   const camera=[c,s,0,-s*a,c*a,b,s*b,-c*b,a],scale=zoom*(whole?Math.min(w/1.25,h/1.25):Math.min(w/.222,h/.165));
   gl.uniformMatrix3fv(loc.camera,false,transpose(camera));
   gl.uniform3fv(loc.center,target);gl.uniform2f(loc.size,scale*2/w,scale*2/h);
   for (const [body,buffer,count] of [...buffers,...arms]) {
     if(!whole&&body>=7&&body<=21)continue;
     const t=frame.transforms[body];
     gl.uniformMatrix3fv(loc.rot,false,transpose(t));
     gl.uniform3fv(loc.offset,t.slice(9));
     gl.bindBuffer(gl.ARRAY_BUFFER,buffer);
     attrs.forEach((attr,i)=>{gl.enableVertexAttribArray(attr);gl.vertexAttribPointer(attr,3,gl.FLOAT,false,36,i*12)});
     gl.drawArrays(gl.TRIANGLES,0,count);
   }
   const arc=config.plan.task==='arc';
   for(const [i,el] of [...labels.children].entries()){
     const port=el.dataset.index;
     el.hidden=whole!==!!port;
     if(el.hidden)continue;
     const [u,v,height]=whole?config.plan.ports[Number(port)-1].map((t,k)=>t-config.plan.H[k][3]):
       arc?[...config.targets[i],z+.0005]:[...(config.plan.posts_xy_m?.[i]||[x+(.036*i-.061),y+.026]),z+.036];
     const dot=j=>camera[j]*(u-target[0])+camera[j+1]*(v-target[1])+camera[j+2]*(height-target[2]);
     el.style.left=w/2+scale*dot(0)+'px';el.style.top=h/2-scale*dot(3)-(whole?23:17)+'px';
   }
   const marker=document.getElementById('hotspot'),gap=frame.clearance;
   marker.hidden=whole||!gap||gap.mm>=1;
   if(!marker.hidden){
     const p=gap.xyz.map((n,j)=>n-target[j]);
     const dot=j=>camera[j]*p[0]+camera[j+1]*p[1]+camera[j+2]*p[2];
     marker.style.left=w/2+scale*dot(0)+'px';
     marker.style.top=h/2-scale*dot(3)+'px';
     marker.className=gap.mm<=0?'hit':'';
   }
 }
 function angle(h,v,k,lock=false){whole=false;yaw=h;pitch=v;zoom=k;follow=lock;draw()}
 document.getElementById('whole').onclick=()=>{whole=true;follow=false;yaw=-1.45;pitch=.62;zoom=1.10;draw()};
 document.getElementById('iso').onclick=()=>angle(.34,.67,1);
 document.getElementById('side').onclick=()=>angle(-.72,.32,1);
 document.getElementById('topView').onclick=()=>angle(0,Math.PI/2,1.08);
 document.getElementById('near').onclick=()=>angle(.1,.8,2.7,true);
 let prev;
 canvas.onpointerdown=e=>{prev=e;canvas.setPointerCapture(e.pointerId)};
 canvas.onpointermove=e=>{
   if(!prev)return;
   yaw-=(e.clientX-prev.clientX)*.008;
   pitch=Math.max(.06,Math.min(Math.PI/2,pitch+(e.clientY-prev.clientY)*.008));
   prev=e;draw()
 };
 canvas.onlostpointercapture=()=>{prev=null};
 canvas.onwheel=e=>{e.preventDefault();zoom=Math.max(.45,Math.min(5,zoom*Math.exp(-.001*e.deltaY)));draw()};
 new ResizeObserver(draw).observe(canvas);
 return {
   async prepare(info){
     if(!arms.length){
       const res=await fetch('/lab/scene/arms',{headers:{'X-Lab':'desktop'}});
       if(!res.ok)throw Error('无法加载机械臂 CAD');
       for(const [bodies,base64] of await res.json()){
         const bin=atob(base64),raw=new Uint8Array(bin.length);
         for(let i=0;i<bin.length;i++)raw[i]=bin.charCodeAt(i);
         const dv=new DataView(raw.buffer),count=dv.getUint32(80,true);
         if(count*50+84!==bin.length)throw Error('无法解析 STL');
         const v=new Float32Array(count*27);
         for(let f=0;f<count;f++){
           const pos=84+50*f;
           for(let j=0;j<3;j++)for(let k=0;k<3;k++){
             v[f*27+j*9+k]=dv.getFloat32(pos+12+j*12+4*k,true);
             v[f*27+j*9+k+3]=dv.getFloat32(pos+4*k,true);
           }
         }
         for(const b of bodies){
           const color=b>=21?[.61,.70,.77]:b>=14?[.28,.69,.84]:[.84,.88,.94];
           for(let j=0;j<count*3;j++)v.set(color,j*9+6);
           const buf=gl.createBuffer();gl.bindBuffer(gl.ARRAY_BUFFER,buf);
           gl.bufferData(gl.ARRAY_BUFFER,v,gl.STATIC_DRAW);
           arms.push([b,buf,count*3])
         }
       }
     }
     if(key!==info.plan.xml){
       const r=await fetch('/lab/scene/'+info.plan.xml,{headers:{'X-Lab':'desktop'}});
       if(!r.ok)throw Error('网格加载失败，请重新载入任务');
       const groups=await r.json();
       for(const [,buffer] of buffers)gl.deleteBuffer(buffer);
       buffers=groups.map(([body,src])=>{
         const s=atob(src),data=new Uint8Array(s.length);
         for(let i=0;i<s.length;i++)data[i]=s.charCodeAt(i);
         const buffer=gl.createBuffer();gl.bindBuffer(gl.ARRAY_BUFFER,buffer);
         gl.bufferData(gl.ARRAY_BUFFER,data,gl.STATIC_DRAW);
         return [body,buffer,data.byteLength/36]
       });
       key=info.plan.xml;
     }
     config=info;labels.replaceChildren();
     const p=info.plan;
     for(const c of p.task==='arc'?p.targets:'ABCD'){
       const mark=document.createElement('div');
       mark.textContent=c;mark.className='mark';
       const idx=p.targets.indexOf(c);
       if(idx>=0)mark.style.borderColor=mark.style.color=['#ffb45c','#62ecb1'][idx];
       labels.append(mark)
     }
     for(let j=0;j<2;j++){const e=document.createElement('div');e.className='mark';e.textContent=['左 RCM','右 RCM'][j];e.dataset.index=j+1;e.style.padding='1px 6px';e.classList.add('port');labels.append(e)}
   },
   update(f){frame=f;draw()}
 };
}
