import {viewer} from './lab_view.js';
const $=id=>document.getElementById(id);
let scene, run, info, busy=false, frames=[], playing=false, generation=0;
const gate=()=>({close:'clamp',open:'release'}[info?.stages[run?.index]?.[1]] || 'advance');
function status(state,text){
  $('status').dataset.state=state;
  $('status').textContent=text;
}
function controls(){
  for(const name of ['task','reset']) $(name).disabled=busy;
  for(const id of ['go','clamp','release','grip']){
    const cmd=({go:'advance',grip:'clamp'})[id] || id;
    $(id).disabled=busy || !run || run.done || cmd!==gate();
  }
  for(const id of ['replay','export','seek']) $(id).disabled=busy || !run?.done;
  $('archive').disabled=$('load').disabled=busy || !run || (!run.done && run.revision>0) || !$('archive').value;
}
function display(i){
  const f=frames[i];
  scene.update(f);
  $('seek').value=i;
  $('metric').textContent=(f.ms/1000).toFixed(3)+' s　·　当前接触钳瓣 '+f.contacts[f.lane]+' / 2　·　最大提升 '+f.lift.map(v=>v.toFixed(1)).join(' / ')+' mm';
}
async function saved(path){
  const r=await fetch('/guided'+path,{headers:{'X-Lab':'desktop'},cache:'no-store'});
  if(!r.ok)throw Error('读取记录失败 · '+r.status);
  return r.json();
}
async function refresh(){
  const {records}=await saved('');
  $('archive').replaceChildren(...records.map(r=>new Option(
    r.created.slice(0,19).replace('T',' ')+' · '+r.key+(r.state==='completed'?' · 完整':' · 中止'),r.uid)));
  if(!records.length)$('archive').add(new Option('暂无记录',''));
}
function showInputs(){
  $('inputs').replaceChildren(...run.inputs.map(e=>{
    const item=document.createElement('li');
    item.textContent=(e.ms/1000).toFixed(2)+' s　'+(e.action==='clamp'?'夹取 '+e.percent+'%':'释放');
    return item;
  }));
}
$('load').onclick=async()=>{
  stop();busy=true;controls();
  try{
    const r=await saved('/'+$('archive').value);
    info=r.scene;frames=r.frames;
    run={done:true,assessment:r.assessment,inputs:r.meta.inputs,meta:r.meta};
    $('task').value=info.key;
    await scene.prepare(info);
    $('seek').max=frames.length-1;
    $('progress').value=r.assessment?1:0;
    showInputs();display(0);
    $('verdict').textContent=r.assessment?'最大误差 '+r.assessment.error_mm.toFixed(3)+' mm':'中止片段 · 未计分';
    status('archive','只读回放 · '+(r.assessment?(r.assessment.passed?'通过':'未通过'):'中止')+' · 重置可重新训练');
  }catch(e){run=null;status('error',e.message)}
  finally{busy=false;controls()}
};
function stop(){generation++;playing=false;$('replay').textContent='回放'}
async function animate(from){
  const epoch=generation, start=performance.now();
  let i=from;
  do {
    await new Promise(requestAnimationFrame);
    if(epoch!==generation)return;
    const t=frames[from].ms+4*(performance.now()-start);
    while(i+1<frames.length && frames[i+1].ms<=t)i++;
    display(i);
  }while(i+1<frames.length);
  stop();
}
async function send(action){
  const res=await fetch('/manual/action',{method:'POST',headers:{'Content-Type':'application/json','X-Lab':'desktop'},
    body:JSON.stringify({action,key:$('task').value,token:run?.token,revision:run?.revision,
      percent:action==='clamp'?Number($('grip').value):undefined})});
  if(!res.ok)throw Error('指令未执行，请重置 · '+res.status);
  return res.json();
}
async function move(command){
  if(busy)return;
  busy=true;stop();controls();
  status('busy',command==='start'?'载入模型…':'仿真推进中 · 4 倍速显示');
  try{
    if(command==='start'){
      $('verdict').textContent='等待操作';
      $('grip').value=100;$('pct').textContent='100%';
      $('inputs').replaceChildren();
      info=run=await send('start');
      frames=run.frames.slice();
      $('seek').max=0;
      await scene.prepare(info);
      display(0);
    }else{
      do{
        run=await send(command);
        const offset=frames.length;
        frames.push(...run.frames);
        $('seek').max=frames.length-1;
        $('progress').value=run.index/info.stages.length;
        showInputs();
        await animate(offset);
        command='advance';
      }while(!run.done && gate()==='advance');
    }
    $('progress').value=run.index/info.stages.length;
    if(run.done || run.revision===0)await refresh();
    if(run.done){
      const a=run.assessment, failed=Object.keys(a.checks).filter(k=>!a.checks[k]);
      status('done',(a.passed?'通过':'未通过')+' · '+a.count+' / '+a.total+' 项');
      $('verdict').textContent='最大落点误差 '+a.error_mm.toFixed(3)+' mm'+(failed.length?' · 未通过 '+failed.join('、'):'');
    }else{
      status(gate(),({advance:'模型就绪，点击下方前进',clamp:'选择夹合量，按 A 夹取',release:'到达目标，按 B 释放'})[gate()]);
    }
  }catch(e){
    run=null;status('error',e.message);
  }finally{busy=false;controls()}
}
$('grip').oninput=()=>$('pct').textContent=$('grip').value+'%';
$('task').onchange=$('reset').onclick=()=>move('start');
$('go').onclick=()=>move('advance');
for(const k of ['clamp','release'])$(k).onclick=()=>move(k);
$('seek').oninput=()=>{stop();display(+$('seek').value)};
$('replay').onclick=()=>{
  if(playing)return stop();
  playing=true;$('replay').textContent='暂停';
  animate(+$('seek').value===frames.length-1?0:+$('seek').value);
};
$('export').onclick=()=>{
  const a=document.createElement('a');
  const payload={assessment:run.assessment,meta:run.meta,inputs:run.inputs,stages:info.stages,frames};
  a.href=URL.createObjectURL(new Blob([JSON.stringify(payload)],{type:'application/json'}));
  a.download=info.key+'-guided.json';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),2000);
};
document.addEventListener('keydown',e=>{
  if(e.repeat||e.ctrlKey||e.altKey||e.metaKey||e.target.tagName==='SELECT')return;
  if(e.code==='KeyA')$('clamp').click();
  if(e.code==='KeyB')$('release').click();
});
let last;
function pad(){
  const device=Array.from(navigator.getGamepads?.()||[]).find(p=>p?.mapping==='standard');
  const pressed=device?.buttons.slice(0,2).map(b=>b.pressed);
  if(device && last)pressed.forEach((down,i)=>{if(down&&!last[i])$(i?'release':'clamp').click()});
  if(!!pressed!==!!last)$('pad').textContent=device?'已连接标准手柄 · A / B':'未连接手柄';
  last=pressed;
  requestAnimationFrame(pad);
}
try{scene=viewer($('view'),$('labels'));move('start');pad()}catch(e){status('error',e.message)}
