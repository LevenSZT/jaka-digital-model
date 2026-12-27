import {viewer} from './lab_view.js';
const $=id=>document.getElementById(id);
const route=['pick','up','across','drop','retreat'],keys=['x','y','z'];
let view,run,info,frames=[],inputs=[],targets,busy=false,epoch=0,playing=false,archive=false;
let held=null;
const header={'X-Lab':'desktop'};
function status(state,text){$('status').dataset.state=state;$('status').textContent=text}
function lock(){
  const live=run && !busy && !archive && run.state!=='done';
  const review=!busy && (archive||run?.state==='done');
  for(const b of document.querySelectorAll('aside button,aside input,aside select'))b.disabled=!live;
  $('reset').disabled=busy;
  $('pick').disabled=$('close').disabled=!live || run.state!=='approach';
  for(const id of ['up','across','drop','open'])$(id).disabled=!live || run.state!=='holding';
  $('retreat').disabled=$('finish').disabled=!live || run.state!=='released';
  $('seek').disabled=$('replay').disabled=!review;
  $('export').disabled=busy || !frames.length;
  $('load').disabled=$('archive').disabled=busy || !$('archive').value || (live && run.revision>0);
}
async function get(path){
  const r=await fetch('/xyz/history'+path,{headers:header,cache:'no-store'});
  if(!r.ok)throw Error('读取历史记录失败');
  return r.json();
}
async function refresh(){
  const {records}=await get('');
  $('archive').replaceChildren(...records.map(r=>new Option(
    r.created.slice(0,19).replace('T',' ')+' · '+(r.state==='completed'?'完整':'中止')+' · '+(r.ms/1000).toFixed(2)+' s',r.uid)));
  if(!records.length)$('archive').add(new Option('暂无历史记录',''));
}
function show(i){
  const f=frames[i];
  view.update(f);
  $('seek').value=i;
  $('time').textContent=(f.ms/1000).toFixed(3)+' s';
  $('contact').textContent='接触钳瓣 '+f.contacts[0]+' / 2';
  $('lift').textContent='最大提升 '+f.lift[0].toFixed(2)+' mm';
}
function stop(){epoch++;playing=false;$('replay').textContent='回放'}
async function animate(from){
  const id=epoch,t0=performance.now();
  let i=from;
  do{
    await new Promise(requestAnimationFrame);
    if(id!==epoch)return;
    const t=frames[from].ms+3*(performance.now()-t0);
    while(i<frames.length-1 && frames[i+1].ms<=t)i++;
    show(i);
  }while(i<frames.length-1);
  stop();
}
function describe(){
  const e=inputs.at(-1), a=e?.audit;
  $('check').textContent=a?'RCM 最大误差 '+a.max_rcm_mm.toFixed(3)+' mm · '+(a.gap_bound?'双臂间隙下界 ':'双臂最小间隙 ')+a.gap_mm.toFixed(2)+' mm · 最小奇异值比 '+a.min_ratio.toFixed(4)+' · '+a.samples+' 个几何采样':'等待输入';
  if(a?.gap_bound)$('check').textContent+=' · 左侧关节余量 '+a.min_margin_deg.toFixed(2)+'°';
  if(a && a.min_margin_deg<.01)$('check').textContent+=' · 注意，存在关节贴近限位';
  $('coords').textContent=(run.tip||e?.tip_mm||[]).map(x=>x.toFixed(2)).join('  ');
  const r=run.assessment;
  if(r){
    const text=(r.passed?'通过':'未通过')+' · '+r.count+'/'+r.total+' 项 · 偏差 '+r.error_mm.toFixed(3)+' mm';
    status(archive?'archive':r.passed?'done':'failed',(archive?'回放 · ':'')+text);
    if(!r.passed)$('check').textContent+=' · 未通过 '+Object.keys(r.checks).filter(k=>!r.checks[k]).join(' / ');
  }else if(archive)status('archive','只读回放 · 中止片段 · 未计分');
  else status(run.state,({approach:'接近完成 · 定位至橙环后夹取',holding:'夹取中 · 提起 → 移至 B → 下降 → 释放',released:'已释放 · 撤离后点击验收'})[run.state]);
}
async function send(action,delta){
  if(busy)return;
  busy=true;stop();lock();status('busy',action==='start'?'正在载入工位…':'正在检查轨迹并计算接触…');
  try{
    const r=await fetch('/xyz/action',{method:'POST',headers:{...header,'Content-Type':'application/json'},
      body:JSON.stringify({action,delta,token:run?.token,revision:run?.revision})});
    if(!r.ok)throw Error('会话失效，请重置');
    const data=await r.json();
    if(data.rejected){held=null;status('rejected','已拒绝 · '+data.rejected);return}
    run=data;
    if(action==='start'){
      archive=false;info=data.scene;targets=data.targets;inputs=[];frames=data.frames.slice();
      if(info.approach)$('hint').textContent='按住方向键或点动按钮连续走最多 5 步，PageUp / PageDown 控制 Z。松开后当前一步仍会完成。腕部预留 2°。';
      await view.prepare(info);show(frames.length-1);
    }else{
      inputs.push(data.entry);
      const n=frames.length;
      frames.push(...data.frames);
      await animate(n);
    }
    $('seek').max=frames.length-1;
    show(frames.length-1);
    if(action==='start'||data.assessment)await refresh();
    describe();
  }catch(e){held=null;run=null;frames=[];archive=false;status('error',e.message)}
  finally{busy=false;lock()}
}
for(const k of route)$(k).onclick=()=>send('move',targets[k].map((v,i)=>v-run.tip[i]));
for(const k of ['open','close','finish'])$(k).onclick=()=>send(k);
$('reset').onclick=()=>send('start');
$('apply').onclick=()=>send('move',keys.map(k=>$(k).valueAsNumber));
async function hold(button,source){
  if(held||busy||button.disabled)return;
  const input=held={source};
  let remaining=5;
  do{
    await button.jog();
    if(!info?.approach || held!==input || button.disabled || --remaining===0)break;
    await new Promise(resolve=>setTimeout(resolve,100));
  }while(held===input && !busy && !button.disabled && !document.hidden);
  if(held===input)held=null;
}
function release(){held=null}
for(const event of ['blur','pointerup','pointercancel','pagehide'])window.addEventListener(event,release);
window.addEventListener('pointermove',e=>{if(held?.source===e.pointerId && !(e.buttons&1))release()});
document.addEventListener('visibilitychange',release);
document.addEventListener('keyup',e=>{if(held?.source===e.code)release()});
for(const sign of [1,-1])keys.forEach((k,i)=>{
  const b=document.createElement('button');
  b.id=k+(sign>0?'Plus':'Minus');b.textContent=k.toUpperCase()+(sign>0?' +':' −');
  b.jog=()=>send('move',keys.map((_,j)=>j===i?sign*Number($('step').value):0));
  b.onpointerdown=e=>{if(e.button===0 && e.isPrimary){
    if(b.hasPointerCapture(e.pointerId)||e.isTrusted)b.setPointerCapture(e.pointerId);
    hold(b,e.pointerId);
  }};
  b.onclick=e=>{if(!e.detail)b.jog()};
  $('jog').append(b);
});
document.addEventListener('keydown',e=>{
  if(e.repeat||e.metaKey||e.ctrlKey||e.altKey||['INPUT','SELECT'].includes(e.target.tagName))return;
  const id=({ArrowRight:'xPlus',ArrowLeft:'xMinus',ArrowUp:'yPlus',ArrowDown:'yMinus',PageUp:'zPlus',PageDown:'zMinus'})[e.code];
  if(id){e.preventDefault();hold($(id),e.code)}
});
$('load').onclick=async()=>{
  stop();busy=true;lock();status('busy','正在读取历史记录…');
  try{
    const r=await get('/'+$('archive').value);
    archive=true;info=r.scene;inputs=r.meta.inputs;frames=r.frames;
    run={assessment:r.assessment};
    await view.prepare(info);$('seek').max=frames.length-1;show(0);describe();
  }catch(e){run=null;archive=false;frames=[];status('error',e.message)}
  finally{busy=false;lock()}
};
$('seek').oninput=()=>{stop();show(+$('seek').value)};
$('replay').onclick=()=>{
  if(playing)return stop();
  playing=true;$('replay').textContent='暂停';
  animate(+$('seek').value===frames.length-1?0:+$('seek').value);
};
$('export').onclick=()=>{
  const a=document.createElement('a');
  a.href=URL.createObjectURL(new Blob([JSON.stringify({scene:info,frames,inputs,assessment:run?.assessment})],{type:'application/json'}));
  a.download='C7-XYZ.json';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),2000);
};
try{view=viewer($('view'),$('labels'));send('start')}catch(e){status('error',e.message)}
