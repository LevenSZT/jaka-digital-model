// Top-down drafting surface, in mm relative to the centre of the stock plate.
// Draft state never changes the active MuJoCo world.
const $=id=>document.getElementById(id);
const items=['A 柱','B 柱','C 柱','D 柱','橙环','绿环'];
const home=[[-61,26],[-25,26],[11,26],[47,26],[15.5,-26.5],[60.5,-11.5]];
const paint=['#ffab50','#49dfac'];
const signed=n=>n>0?'+'+n:String(n);
const clamp=n=>Math.max(-5,Math.min(5,Math.round(n)));

export function boardEditor(change,load){
 const svg=$('map'), panel=$('editor'), values=Array(12).fill(0);
 let selected=0,drag=null,blocked=true;
 for(const [i,name] of items.entries())$('object').add(new Option(name,i));
 for(const id of ['localX','localY']){
   for(let k=-5;k<=5;k++)$(id).add(new Option(signed(k),k,k===0,k===0))
 }
 function paintBoard(){
   const offsets=items.flatMap((s,i)=>{
     const x=values[2*i],y=values[2*i+1];
     return x||y?[s+' ('+signed(x)+', '+signed(y)+')']:[]
   });
   $('changes').textContent=offsets.length?'独立偏移 mm · '+offsets.join('　'):'单位 mm · 柱排相对台面移动。各对象可单独偏移 ±5 mm。';
   if(panel.hidden)return;
   $('object').value=selected;
   $('localX').value=values[2*selected];$('localY').value=values[2*selected+1];
   $('selection').textContent=items[selected]+'　ΔX '+signed(values[2*selected])+'　ΔY '+signed(values[2*selected+1])+' mm';
   const row=Number($('postY').value),targets=[$('orange').value,$('green').value];
   const xy=home.map(([x,y],i)=>[x+values[2*i],-y-(i<4?row:0)-values[2*i+1]]);
   let html='<defs><pattern id="grid" width="5" height="5" patternUnits="userSpaceOnUse"><path d="M5 0H0V5" fill="none" stroke="#3d5d71" stroke-width=".25"/></pattern></defs>'+
     '<rect x="-85" y="-51" width="170" height="102" rx="3" fill="#18374a" stroke="#7191a4" stroke-width=".45"/>'+
     '<rect x="-85" y="-51" width="170" height="102" rx="3" fill="url(#grid)"/>'+
     '<path d="M-85 0H85 M0 -51V51" stroke="#7091a7" stroke-width=".22" stroke-dasharray="1.5 1.5"/>';
   for(let k=0;k<2;k++){
     const j='ABCD'.indexOf(targets[k]),[x,y]=xy[j];
     html+='<circle cx="'+x+'" cy="'+y+'" r="17" stroke="'+paint[k]+'" opacity=".62" stroke-dasharray="2 1.5" stroke-width=".45" fill="none"/>';
   }
   for(let i=0;i<6;i++){
     const [x,y]=xy[i],c=i<4?targets.indexOf('ABCD'[i]):i-4;
     const color=paint[c]||'#b8d1df', ring=i>3;
     const [hx,hy]=home[i],cy=-hy-(ring?0:row);
     html+='<g data-object="'+i+'"><title>'+items[i]+'</title>';
     if(i===selected)html+='<rect x="'+(hx-5)+'" y="'+(cy-5)+'" width="10" height="10" fill="#77c8ff22" stroke="#a9ddff" stroke-width=".45" stroke-dasharray="1 1"/>';
     html+='<circle cx="'+x+'" cy="'+y+'" r="'+(ring?15:4)+'" fill="'+(ring?'#18374a77':color)+'" stroke="'+color+'" stroke-width="'+(ring?4:.3)+'"/>';
     if(i===selected)html+='<circle cx="'+x+'" cy="'+y+'" r="'+(ring?18.7:6.5)+'" stroke="#fff" stroke-width=".65" fill="none"/>';
     html+='<text x="'+x+'" y="'+(y+1.35)+'" font-size="4" text-anchor="middle" font-weight="700" fill="'+(ring?color:'#0e2a3b')+'">'+(ring?items[i]:items[i][0])+'</text>'+
       '<circle cx="'+x+'" cy="'+y+'" r="'+(ring?17:8)+'" fill="transparent"/></g>'
   }
   svg.innerHTML=html;
 }
 function show(open){
   panel.hidden=$('objectFields').hidden=!open;
   $('edit').textContent=open?'返回三维画面':'拖动布置 · 单柱与起始环';
   if(!open)drag=null;
   paintBoard()
 }
 svg.onpointerdown=e=>{
   const node=e.target.closest('[data-object]');
   if(!node||blocked||drag||e.button!==0)return;
   selected=Number(node.dataset.object);
   // Freeze the scale when grabbing. Scrollbar or text reflow must not
   // translate a stationary pointer into a different physical offset.
   drag={px:e.clientX,py:e.clientY,scale:svg.getScreenCTM().a,id:e.pointerId,
         x:values[selected*2],y:values[selected*2+1]};
   svg.setPointerCapture(e.pointerId);paintBoard();
 };
 svg.onpointermove=e=>{
   if(!drag||blocked||drag.id!==e.pointerId)return;
   values[2*selected]=clamp(drag.x+(e.clientX-drag.px)/drag.scale);
   values[2*selected+1]=clamp(drag.y-(e.clientY-drag.py)/drag.scale);
   paintBoard()
 };
 svg.onpointerup=e=>{
   if(!drag||drag.id!==e.pointerId)return;
   svg.onpointermove(e);
   const moved=drag.x!==values[selected*2]||drag.y!==values[selected*2+1];
   drag=null;change();
   if(moved&&$('autoPlan').checked&&!blocked)load()
 };
 svg.onlostpointercapture=()=>{
   if(!drag)return;
   values[selected*2]=drag.x;values[selected*2+1]=drag.y;
   drag=null;paintBoard()
 };
 $('edit').onclick=()=>{show(panel.hidden);change()};
 $('closeEdit').onclick=()=>{show(false);change()};
 $('zeroObjects').onclick=()=>{values.fill(0);change()};
 $('object').addEventListener('change',()=>{selected=Number($('object').value);paintBoard()});
 for(const [i,id] of ['localX','localY'].entries()){
   $(id).addEventListener('change',()=>{values[2*selected+i]=Number($(id).value);paintBoard()})
 }
 return {
   get open(){return !panel.hidden},
   get offsets(){return values.some(Boolean)?values.slice():[]},
   close(){show(false)},
   refresh(busy){
     blocked=busy;
     for(const id of ['edit','closeEdit','autoPlan','zeroObjects'])$(id).disabled=busy;
     if($('task').value==='arc'&&!panel.hidden)show(false);
     else paintBoard()
   }
 }
}

