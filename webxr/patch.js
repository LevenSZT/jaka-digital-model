// Draw the stored MuJoCo vertices at their measured positions, in local mm.
const $=id=>document.getElementById(id);
const canvas=$('view'), ctx=canvas.getContext('2d');
let data,yaw=.52,pitch=.48,zoom=1,timer=null;
function draw(){
 if(!data)return;
 const width=canvas.clientWidth,height=canvas.clientHeight;
 const ratio=Math.min(devicePixelRatio,2);
 canvas.width=width*ratio;canvas.height=height*ratio;ctx.scale(ratio,ratio);
 const k=Math.min(width/70,height/50)*zoom,cy=Math.cos(yaw),sy=Math.sin(yaw),cp=Math.cos(pitch),sp=Math.sin(pitch);
 function project([x,y,z]){
   const a=x*cy-y*sy,b=x*sy+y*cy;
   return [width/2+k*a,height/2-k*(sp*b+cp*(z-11)),cp*b-sp*z]
 }
 function face(points,color,line,thickness=1){
   ctx.beginPath();
   for(const [x,y] of points)ctx.lineTo(x,y);
   ctx.closePath();ctx.fillStyle=color;ctx.fill();
   ctx.strokeStyle=line;ctx.lineWidth=thickness;ctx.stroke()
 }
 const mode=$('mode').value,t=Number($('time').value),frame=data[mode][t],stats=data.summary[mode];
 const z=frame.map(p=>p[2]),low=Math.min(...z),high=Math.max(...z);
 $('tag').textContent=(mode==='flat'?'平面落下':'支撑柱上落下')+'　/　'+t*2+' ms';
 $('clock').textContent=t*2+' / 160 ms';
 $('span').textContent=(high-low).toFixed(3)+' mm';
 $('range').textContent=low.toFixed(2)+' – '+high.toFixed(2)+' mm';
 $('depth').textContent=stats.max_overlap_mm.toFixed(3)+' mm';
 $('strain').textContent=(stats.peak_edge_strain*100).toFixed(2)+'%';
 for(let x=-25;x<25;x+=5)for(let y=-25;y<25;y+=5)
   face([[x,y,0],[x+5,y,0],[x+5,y+5,0],[x,y+5,0]].map(project),'#254458','#416076',.7);
 const pieces=[];
 function add(points,fill,stroke){
   const xy=points.map(project);
   pieces.push([xy.reduce((s,v)=>s+v[2],0)/xy.length,xy,fill,stroke])
 }
 if(mode!=='flat'){
   const point=(j,h)=>[2.5*Math.cos(j*Math.PI/16),2.5*Math.sin(j*Math.PI/16),h];
   for(let j=0;j<32;j++){
     for(let l=0;l<18;l+=2)add([point(j,l),point(j+1,l),point(j+1,l+2),point(j,l+2)],'#c2d3e0','#b8cad9');
     add([[0,0,18],point(j,18),point(j+1,18)],'#f3f8fb','#f3f8fb')
   }
 }
 for(let x=0;x<10;x++)for(let y=0;y<10;y++){
   const i=x*11+y;
   const nodes=[frame[i],frame[i+1],frame[i+12],frame[i+11]];
   const h=nodes.reduce((s,p)=>s+p[2],0)/4;
   add(nodes,'hsl('+(182-1.15*h)+' 66% '+(42+1.35*h)+'%)','#146363')
 }
 pieces.sort((a,b)=>b[0]-a[0]);
 for(const [,points,fill,line] of pieces)face(points,fill,line,.85)
}
function pause(){clearInterval(timer);timer=null;$('play').textContent='播放'}
$('play').onclick=()=>{
 if(timer){pause();return}
 if($('time').value==='80')$('time').value=0;
 $('play').textContent='暂停';draw();
 timer=setInterval(()=>{$('time').value=Number($('time').value)+1;draw();if($('time').value==='80')pause()},50)
};
$('reset').onclick=()=>{pause();yaw=.52;pitch=.48;zoom=1;$('time').value=0;draw()};
$('time').oninput=()=>{pause();draw()};$('mode').onchange=draw;
let drag;
canvas.onpointerdown=e=>{drag=e;canvas.setPointerCapture(e.pointerId)};
canvas.onpointermove=e=>{if(!drag)return;yaw+=(e.clientX-drag.clientX)*.01;pitch=Math.max(.06,Math.min(1.56,pitch+(e.clientY-drag.clientY)*.01));drag=e;draw()};
canvas.onlostpointercapture=()=>drag=null;
canvas.onwheel=e=>{e.preventDefault();zoom=Math.max(.5,Math.min(3,zoom*Math.exp(-e.deltaY*.001)));draw()};
new ResizeObserver(draw).observe(canvas);
try{data=await (await fetch('/patch.json')).json();draw()}catch{ $('tag').textContent='未能读取柔性片回放，请检查服务。' }

