// Positions in this local CAD replay are in millimetres.
const $=id=>document.getElementById(id);
const names={approach:'进场',enter:'接近',align:'预闭',close:'闭合',hold:'保持',lift:'提起',transfer:'横移',lower:'下放',release:'松开',withdraw:'撤离',return:'返回',rest:'静置'};
const canvas=$('view'),gl=canvas.getContext('webgl',{antialias:true,preserveDrawingBuffer:true});
const transpose=a=>[a[0],a[3],a[6],a[1],a[4],a[7],a[2],a[5],a[8]];
const identity=[1,0,0,0,1,0,0,0,1,0,0,0];
const mm=x=>x.toFixed(2)+' mm';
const faces=[[0,2,3],[0,3,1],[4,5,7],[4,7,6],[0,1,5],[0,5,4],[2,6,7],[2,7,3],[0,4,6],[0,6,2],[1,3,7],[1,7,5]];
function box(center,half){
 return Array.from({length:8},(_,i)=>center.map((c,j)=>c+((i>>j)&1?1:-1)*half[j]))
}
function triangles(points,indices){
 const vertices=new Float32Array(indices.length*18);
 let i=0;
 for(const [a,b,c] of indices){
   const u=points[b].map((x,j)=>x-points[a][j]),v=points[c].map((x,j)=>x-points[a][j]);
   const n=[u[1]*v[2]-u[2]*v[1],u[2]*v[0]-u[0]*v[2],u[0]*v[1]-u[1]*v[0]];
   const len=Math.hypot(...n)||1;
   for(const k of [a,b,c]){vertices.set(points[k],i);vertices.set(n.map(x=>x/len),i+3);i+=6}
 }
 return vertices
}
let full=false,data,timer,mode,cloth,lines,objects=[],u,program,yaw=.37,pitch=.46,zoom=1,follow=false;
function init(){
 if(!gl)throw Error('需要开启 WebGL');
 program=gl.createProgram();
 for(const [type,src] of [[gl.VERTEX_SHADER,`
 attribute vec3 p,n;
 uniform vec3 origin,center,scale,color;
 uniform mat3 T,V;
 varying vec3 rgb;
 void main(){
   vec3 r=V*(T*p+origin-center);
   gl_Position=vec4(r*scale,1.);
   vec3 normal=T*n;
   rgb=color*(.48+.47*abs(dot(normal,normalize(vec3(-.38,-.42,.87)))))+vec3(.1)*pow(abs((V*normal).z),12.);
 }`],[gl.FRAGMENT_SHADER,'precision mediump float;varying vec3 rgb;void main(){gl_FragColor=vec4(rgb,1.);}']]){
  const s=gl.createShader(type);gl.shaderSource(s,src);gl.compileShader(s);
  if(!gl.getShaderParameter(s,gl.COMPILE_STATUS))throw Error(gl.getShaderInfoLog(s));
  gl.attachShader(program,s);
 }
 gl.linkProgram(program);
 if(!gl.getProgramParameter(program,gl.LINK_STATUS))throw Error(gl.getProgramInfoLog(program));
 gl.useProgram(program);gl.enable(gl.DEPTH_TEST);
 u=Object.fromEntries(['T','V','scale','color','origin','center'].map(k=>[k,gl.getUniformLocation(program,k)]));
 const attrs=['p','n'].map(k=>gl.getAttribLocation(program,k));
 function mesh(raw,color,body=-1,kind=gl.TRIANGLES){
   const buffer=gl.createBuffer();
   gl.bindBuffer(gl.ARRAY_BUFFER,buffer);gl.bufferData(gl.ARRAY_BUFFER,raw,gl.STATIC_DRAW);
   return (f,update)=>{
     gl.bindBuffer(gl.ARRAY_BUFFER,buffer);
     if(update)gl.bufferData(gl.ARRAY_BUFFER,update,gl.DYNAMIC_DRAW);
     const t=body<0?identity:f.transforms[body];
     gl.uniformMatrix3fv(u.T,false,transpose(t));gl.uniform3fv(u.origin,t.slice(9));gl.uniform3fv(u.color,color);
     attrs.forEach((loc,i)=>{gl.enableVertexAttribArray(loc);gl.vertexAttribPointer(loc,3,gl.FLOAT,false,24,i*12)});
     gl.drawArrays(kind,0,(update||raw).length/6);
   }
 }
 for(const [bodies,encoded] of data.assets){
   const buf=new DataView(Uint8Array.from(atob(encoded),c=>c.charCodeAt(0)).buffer);
   const count=buf.getUint32(80,true),v=new Float32Array(count*18);
   for(let i=0;i<count;i++)for(let j=0;j<3;j++)for(let k=0;k<3;k++){
     const o=84+i*50;
     v[i*18+j*6+k]=buf.getFloat32(o+12+j*12+k*4,true)*1000;
     v[i*18+j*6+3+k]=buf.getFloat32(o+k*4,true);
   }
   for(const id of bodies){
     const item=mesh(v,id<14?[.41,.78,.91]:id<21?[.97,.69,.36]:[.72,.78,.85],id-5);
     objects.push(f=>{if(full||id>=21)item(f)})
   }
 }
 for(let i=0;i<2;i++){
   const marker=mesh(triangles(box([0,0,0],[8,8,8]),faces),[.98,.29,.37],0);
   objects.push(()=>{if(full)marker({transforms:[[...identity.slice(0,9),...mode.ports[i]]]})})
 }
 for(const b of data.boxes)objects.push(mesh(triangles(box(b.center,b.half),faces),b.half[0]>50?[.16,.29,.39]:[.40,.58,.69]));
 for(const half of [[4,.28,.04],[.28,4,.04]])objects.push(mesh(triangles(box([21,-32,-18.34],half),faces),[1,.55,.17]));
 for(const [i,jaw] of data.jaws.entries())objects.push(mesh(triangles(jaw.points,jaw.faces),[.82,.9,.98],i));
 cloth=mesh(new Float32Array(),[.18,.94,.76]);
 lines=mesh(new Float32Array(),[.04,.45,.42],-1,gl.LINES);
}
function draw(){
 if(!mode)return;
 const f=mode.frames[Number($('slider').value)],r=mode.result;
 const w=canvas.clientWidth,h=canvas.clientHeight,dpr=Math.min(2,devicePixelRatio);
 if(canvas.width!==Math.round(w*dpr)||canvas.height!==Math.round(h*dpr)){
   canvas.width=Math.round(w*dpr);canvas.height=Math.round(h*dpr)
 }
 gl.viewport(0,0,canvas.width,canvas.height);gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);
 const c=Math.cos(yaw),s=Math.sin(yaw),a=Math.sin(pitch),b=Math.cos(pitch),k=zoom*(full?Math.min(w/1650,h/1200):Math.min(w/102,h/84));
 gl.uniformMatrix3fv(u.V,false,transpose([c,s,0,-s*a,c*a,b,s*b,-c*b,a]));
 gl.uniform3fv(u.scale,[k*2/w,k*2/h,full?-1/2500:-1/240]);
 gl.uniform3fv(u.center,full?[-400,-45,260]:follow?f.row.slice(3,6):[12,-16,4]);
 for(const drawMesh of objects)drawMesh(f);
 gl.enable(gl.POLYGON_OFFSET_FILL);gl.polygonOffset(1,1);
 cloth(f,triangles(f.xyz,data.cloth));
 gl.disable(gl.POLYGON_OFFSET_FILL);
 const edges=[];
 for(let i=0;i<49;i++)for(const j of [i%7<6?i+1:-1,i+7])
   if(j>=0&&j<49)edges.push(...f.xyz[i],0,0,1,...f.xyz[j],0,0,1);
 lines(f,new Float32Array(edges));
 $('clock').textContent=f.t+' / '+mode.frames.at(-1).t+' ms';$('name').textContent=names[f.phase]+'　·　'+f.t+' ms';
 $('touch').textContent=f.row[0]+' / 2 瓣';$('z').textContent=mm(f.row[5]);
 $('force').textContent=(f.row[11]+f.row[12]).toFixed(4)+' N';
 for(const el of $('stages').children)el.classList.toggle('on',el.dataset.phase===f.phase)
}
function pause(){clearInterval(timer);timer=null;$('play').textContent='播放'}
function show(index){$('slider').value=index;draw()}
function choose(){
 pause();
 const atEnd=mode && $('slider').value===$('slider').max;
 mode=data.cases[$('mode').value];
 const r=mode.result;
 const a=mode.audit;
 $('audit').textContent='双臂最小间隙 '+mm(a.arm_gap_mm)+'　·　最大 RCM 偏差 '+a.max_rcm_mm.toFixed(4)+' mm　·　复核 '+a.samples+' 个姿态';
 $('slider').max=mode.frames.length-1;
 if(atEnd)$('slider').value=$('slider').max;
 $('badge').className=r.passed?'':'fail';
 $('badge').textContent=r.passed?'通过夹持与释放检查 · 落点另计':!r.checks.closed?'未通过 · 未建立双瓣夹持':'未通过 · 下放时提前失去夹持';
 $('lift').textContent=mm(r.lift_mm);$('travel').textContent=mm(r.travel_mm);
 $('hold').textContent=(r.phase.lower.dual*100).toFixed(1)+'%';$('error').textContent=mm(r.final_offset_mm);
 draw()
}
function view(y,p,z,lock=false){full=false;yaw=y;pitch=p;zoom=z;follow=lock;draw()}
$('play').onclick=()=>{
 if(timer){pause();return}
 if($('slider').value===$('slider').max)show(0);
 $('play').textContent='暂停';timer=setInterval(()=>{show(Number($('slider').value)+1);if($('slider').value===$('slider').max)pause()},15)
};
$('slider').oninput=()=>{pause();draw()};
$('mode').onchange=choose;
$('iso').onclick=()=>view(.37,.46,1);
$('full').onclick=()=>{full=true;yaw=.50;pitch=.66;zoom=.98;follow=false;draw()};
$('side').onclick=()=>view(0,.08,1.12);
$('top').onclick=()=>view(0,Math.PI/2,1.03);
$('near').onclick=()=>view(.29,.34,2.2,true);
$('reset').onclick=()=>{pause();show(0);$('iso').click()};
let prev;
canvas.onpointerdown=e=>{prev=e;canvas.setPointerCapture(e.pointerId)};
canvas.onpointermove=e=>{if(!prev)return;yaw-=(e.clientX-prev.clientX)*.01;pitch=Math.max(.03,Math.min(1.57,pitch+(e.clientY-prev.clientY)*.01));prev=e;draw()};
canvas.onlostpointercapture=()=>prev=null;
canvas.onwheel=e=>{e.preventDefault();zoom=Math.max(.5,Math.min(4,zoom*Math.exp(-.001*e.deltaY)));draw()};
new ResizeObserver(draw).observe(canvas);
try{
 data=/*DATA*/;init();
 for(const [phase,label] of Object.entries(names)){
   const btn=document.createElement('button');btn.textContent=label;btn.dataset.phase=phase;
   btn.onclick=()=>{pause();show(mode.frames.map(f=>f.phase).lastIndexOf(phase))};$('stages').append(btn)
 }
 for(const id of ['play','reset','mode','slider'])$(id).disabled=false;
 choose()
}catch(e){$('name').textContent='回放加载失败 · '+e.message}



