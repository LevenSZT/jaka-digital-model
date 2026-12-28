import {viewer} from './lab_view.js';
const $=id=>document.getElementById(id);
const route=['pick','up','across','drop','retreat'],keys=['x','y','z'];
let view,run,info,frames=[],inputs=[],targets,busy=false,epoch=0,playing=false,archive=false;
let held=null;
const requested=new URLSearchParams(location.search).get('task');
const task=['arc','servo','sensor'].includes(requested)?requested:'rings';
const profiles={clean:'无扰动 · 最新帧',mixed:'常规扰动',stress:'强扰动',burst:'短时中断',outage:'持续中断'};
const hints={clean:'仅使用当前样本，无附加延迟、噪声和丢帧。',mixed:'位置噪声 σ 0.10 mm · 角度 σ 0.35° · 延迟 8–32 ms · 丢帧 12%',
  stress:'位置噪声 σ 0.22 mm · 角度 σ 0.80° · 延迟 30–80 ms · 丢帧 30%',
  burst:'常规扰动下，绿件夹紧后额外中断 35 ms，等待新帧后自动继续。',
  outage:'绿件夹紧后额外中断 500 ms，等待上限 120 ms。触发保护后请重置。'};
function hint(){
  $('channelHint').textContent=hints[$('profile').value];
  $('filtering').disabled=busy||auto||$('profile').value==='clean';
}
$('profile').onchange=hint;
let auto=false;
const phases={above:'移至上方',pick:'定位',close:'夹取',up:'提起',turn:'转向',across:'横移',
  align:'偏航修正',drop:'下降',open:'释放',retreat:'撤离',reset_yaw:'空钳回正',finish:'验收'};
function showFeedback(frame){
  const last=inputs.findLast(e=>e.ms<=frame.ms && (e.feedback||e.wait));
  $('signal').textContent='';
  if(last?.wait){
    $('feedback').textContent='反馈不足 · 保持当前位置';
    $('signal').textContent='累计等待 '+last.wait.elapsed+' / 120 ms · 物理积分继续';
    return;
  }
  const event=last?.feedback.at(-1);
  if(!event){$('feedback').textContent='接近工位 · 等待首条指令';return}
  const obs=event.observation, v=event.output;
  if(obs.samples){
    const times=obs.samples.map(x=>x.capture);
    $('signal').textContent='决策 '+obs.ms+' ms · 最新帧延迟 '+obs.age_ms+' ms · 使用 '+times.length+' 帧';
  }
  const correction=Array.isArray(v)?'ΔXY '+v.map(n=>n.toFixed(2)).join(' / ')+' mm':
    (v!=null?'Δ偏航 '+v.toFixed(1)+'°':'');
  const measured=frame.orientation?.yaw_deg[obs.lane];
  $('feedback').textContent=(obs.lane?'绿':'橙')+'件 · '+phases[event.stage]+'　'+correction+
    '　动作前观测 '+obs.yaw.toFixed(2)+'°　仿真真值 '+(measured==null?'—':measured.toFixed(2)+'°');
}
const header={'X-Lab':'desktop'};
function status(state,text){$('status').dataset.state=state;$('status').textContent=text}
function lock(){
  const live=run && !busy && !archive && run.state!=='done';
  const review=!busy && (archive||run?.state==='done');
  for(const b of document.querySelectorAll('aside button,aside input,aside select'))b.disabled=!live;
  $('reset').disabled=busy;
  for(const k of ['orange','green','assign'])$(k).disabled=busy;
  $('assign').disabled=busy || $('orange').value===$('green').value;
  $('pick').disabled=$('close').disabled=!live || run.state!=='approach';
  $('above').hidden=!live || !(info?.pair||info?.arc36) || !run.first || run.state!=='approach';
  const turn=inputs.at(-1)?.command_deg||0;
  const canTurn=live && info?.arc36 && run.state==='holding' && run.tip[2]-targets.pick[2]>=25;
  $('negative').disabled=!canTurn || turn<=-8;
  $('positive').disabled=!canTurn || turn>=8;
  $('zero').disabled=!canTurn || !turn;
  $('correct').disabled=!canTurn || turn!==0 || run.lane!==0;
  $('greenTurn').disabled=!canTurn || turn!==0 || run.lane!==1;
  if(!$('above').hidden){
    const near=k=>Math.hypot(...targets[k].map((v,i)=>v-run.tip[i]))<.05;
    $('above').disabled=near('above');
    $('pick').disabled=!near('above');
  }
  for(const id of ['up','across','drop','open'])$(id).disabled=!live || run.state!=='holding';
  $('retreat').disabled=$('finish').disabled=!live || run.state!=='released';
  $('seek').disabled=$('replay').disabled=!review;
  $('export').disabled=busy || !frames.length;
  $('load').disabled=$('archive').disabled=busy || !$('archive').value || (live && run.revision>0);
  $('policy').disabled=$('seed').disabled=busy || auto;
  $('profile').disabled=busy||auto;
  hint();
  $('advance').disabled=$('autoRun').disabled=!live || auto || !info?.servo37;
  $('pauseRun').disabled=!auto;
  if(!busy)$('pauseRun').textContent='暂停';
  $('reset').disabled=busy || auto;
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
  const lane=f.lane??0;
  if(info?.servo37)showFeedback(f);
  $('contact').textContent=(info?.pair?(lane?'绿环 · ':'橙环 · '):'')+'接触钳瓣 '+f.contacts[lane]+' / 2';
  $('lift').textContent='最大提升 '+f.lift[lane].toFixed(2)+' mm';
  if(info?.arc36){
    const last=inputs.findLast(e=>e.ms<=f.ms);
    const obj=f.orientation?.yaw_deg[lane];
    $('heading').textContent='钳尖指令 '+(last?.command_deg||0)+'°　'+(lane?'绿':'橙')+'件偏航 '+(obj==null?'—':obj.toFixed(2)+'°');
  }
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
  const lane=run.lane??e?.lane??0, dest=info.arc36?'目标区':info.plan.targets[lane];
  const color=(lane?'绿':'橙')+(info.arc36?'件':'环');
  $('headline').textContent=color+' → '+dest+' 柱';
  $('across').textContent='移至 '+dest;
  $('pair').hidden=!info.pair;
  $('arcPanel').hidden=!info.arc36 || !!info.servo37;
  $('manualPanel').hidden=!!info.servo37;
  $('servoPanel').hidden=!['servo','sensor'].includes(task) && !info.servo37;
  $('channelPanel').hidden=task!=='sensor';
  $('strategy').hidden=task==='sensor';
  if(info.servo37){
    const c=info.case;
    $('trialInfo').textContent=(archive?'回放':'本局')+' · '+(info.policy==='servo'?'状态反馈':'固定角度')+
      ' · '+(c.seed??'标称')+' · 摩擦 '+c.mu.toFixed(3);
    if(info.sensor38){
      $('trialInfo').textContent+=' · '+profiles[info.profile]+(info.width===3?' / 三帧':' / 单帧');
      document.title='C7 · 传感器与中断恢复';
    }
  }else $('trialInfo').textContent=$('feedback').textContent='';
  $('above').textContent=info.arc36?'移至橙件上方':'移至绿环上方';
  if(info.arc36){
    document.title='C7 · 左臂双弧件';
    $('headline').textContent='双弧件 · '+color;
    $('pick').textContent=lane?'定位':'下降定位';
    $('finish').textContent=lane?'验绿件':'总验收';
    $('guide').textContent=lane?'定位、夹取、提起，点「绿件 −4°」。移至目标区后点「回正」，再下降、释放、撤离并验绿件。基准组可省略转向和回正。':
      '移至橙件上方，下降定位、夹取、提起。点击补偿后移至目标区，下降、释放、撤离并总验收。';
    $('round').textContent=run.assessment?.rings?.map((r,i)=>
      (i?'绿件':'橙件')+' '+r.error_mm.toFixed(2)+' mm / '+r.yaw_deg.toFixed(2)+'°').join('　')||
      (lane?'第一步 · 绿件':'绿件已通过 · 第二步 · 橙件')+'　落点 ≤ 3 mm　偏航 ≤ 5°';
  }
  if(info.pair){
    const posts=info.plan.targets;
    $('orange').value=posts[0];$('green').value=posts[1];
    $('pick').textContent=lane?'下降定位':'定位';
    $('finish').textContent=lane?'总验收':'验橙环';
    $('guide').textContent=lane?'先移至绿环上方，再下降定位。释放后请撤离，总验收会复查两只环。':'先完成橙环，撤离后点击验橙环。通过后继续搬运绿环。换柱开局将重置当前进度。';
    const first=run.first||run.assessment?.first||inputs.find(v=>v.checkpoint)?.checkpoint;
    $('round').textContent='本局 '+posts[0]+' → '+posts[1]+'　'+(first?'橙环已通过 · '+first.error_mm.toFixed(3)+' mm':'第一步 · 橙环')+'　'+(info.warm?'复用接近位':'首次准备')+' '+info.setup_s.toFixed(2)+' s';
    if(run.assessment?.rings)$('round').textContent=run.assessment.rings.map((r,i)=>
      (i?'绿':'橙')+'环 '+posts[i]+' · '+r.error_mm.toFixed(3)+' mm').join('　');
  }
  $('check').textContent=a?'RCM 最大误差 '+a.max_rcm_mm.toFixed(3)+' mm · '+(a.gap_bound?'双臂间隙下界 ':'双臂最小间隙 ')+a.gap_mm.toFixed(2)+' mm · 最小奇异值比 '+a.min_ratio.toFixed(4)+' · '+a.samples+' 个几何采样':'等待输入';
  if(a?.gap_bound)$('check').textContent+=' · 左侧关节余量 '+a.min_margin_deg.toFixed(2)+'°';
  if(a && a.min_margin_deg<.01)$('check').textContent+=' · 注意，存在关节贴近限位';
  $('coords').textContent=(run.tip||e?.tip_mm||[]).map(x=>x.toFixed(2)).join('  ');
  const r=run.assessment;
  if(r){
    const early=info.servo37 && !r.first;
    if(early)$('round').textContent='绿件 '+r.rings[1].error_mm.toFixed(2)+' mm / '+r.rings[1].yaw_deg.toFixed(2)+'° · 橙件未执行';
    const text=early?'绿件未通过 · 本轮提前结束':
      (r.passed?'通过':'未通过')+' · '+r.count+'/'+r.total+' 项 · 偏差 '+r.error_mm.toFixed(3)+' mm';
    status(archive?'archive':r.passed?'done':'failed',(archive?'回放 · ':'')+text);
    if(!r.passed)$('check').textContent+=' · 未通过 '+Object.keys(r.checks).filter(k=>!r.checks[k] && (!early || k.startsWith('2_'))).join(' / ');
  }else if(archive)status('archive','只读回放 · 中止片段 · 未计分');
  else if(info.servo37)status(run.state,color+' · '+(auto?'连续计算中':'等待下一步')+' · 已执行 '+inputs.length+' 条指令');
  else status(run.state,({approach:'请定位至'+color+'后夹取',holding:'提起 → 移至 '+dest+' → 下降 → 释放',released:'已释放 · 撤离后点击验收'})[run.state]);
}
async function send(action,delta,goal,posts){
  if(busy)return;
  if(['servo','sensor'].includes(task) && action==='start' && !$('seed').reportValidity())return;
  const options=task==='sensor'?{profile:$('profile').value,filtering:$('filtering').value,seed:$('seed').valueAsNumber}:
    task==='servo'?{policy:$('policy').value,seed:$('seed').valueAsNumber}:{};
  busy=true;stop();lock();status('busy',action==='start'?'正在载入工位…':'正在检查轨迹并计算接触…');
  try{
    const r=await fetch('/xyz/action',{method:'POST',headers:{...header,'Content-Type':'application/json'},
      body:JSON.stringify({action,delta,goal,posts,task,...options,token:run?.token,revision:run?.revision})});
    if(!r.ok)throw Error('会话失效，请重置');
    const data=await r.json();
    if(data.rejected){held=null;status('rejected','已拒绝 · '+data.rejected);return}
    run=data;
    if(data.targets)targets=data.targets;
    if(action==='start'){
      archive=false;info=data.scene;targets=data.targets;inputs=[];frames=data.frames.slice();
      if(info.approach)$('hint').textContent='按住方向键或点动按钮连续走最多 5 步，PageUp / PageDown 控制 Z。松开后当前一步仍会完成。腕部预留 2°。';
      await view.prepare(info);show(frames.length-1);
    }else{
      inputs.push(...(data.entries||[data.entry]));
      const n=frames.length;
      frames.push(...data.frames);
      await animate(n);
    }
    $('seek').max=frames.length-1;
    show(frames.length-1);
    if(action==='start'||data.assessment)await refresh();
    describe();
    return true;
  }catch(e){held=null;run=null;frames=[];archive=false;status('error',e.message)}
  finally{busy=false;lock()}
}
$('advance').onclick=()=>send('advance');
$('autoRun').onclick=async()=>{
  auto=true;
  try{
    while(auto && run && run.state!=='done' && !archive){
      if(!await send('advance'))break;
    }
  }finally{
    auto=false;lock();
    if(run && run.state!=='done' && $('status').dataset.state!=='rejected')describe();
  }
};
$('pauseRun').onclick=()=>{auto=false;$('pauseRun').disabled=true;$('pauseRun').textContent='本步后暂停'};
for(const k of [...route,'above'])$(k).onclick=()=>(info.pair||info.arc36)?send('go',undefined,k):send('move',targets[k].map((v,i)=>v-run.tip[i]));
for(const [id,degrees] of [['negative',-2],['positive',2],['correct',8],['greenTurn',-4]])$(id).onclick=()=>send('yaw',degrees);
$('zero').onclick=()=>send('yaw',-inputs.at(-1).command_deg);
for(const k of ['open','close','finish'])$(k).onclick=()=>send(k);
$('reset').onclick=()=>send('start',undefined,undefined,info?.pair?info.plan.targets:undefined);
$('assign').onclick=()=>send('start',undefined,undefined,$('orange').value+$('green').value);
for(const k of ['orange','green'])$(k).onchange=()=>{
  lock();
  $('round').textContent=$('assign').disabled?'请为两只环选择不同的柱位':'点击换柱开局使新分配生效';
};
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
  if(info?.servo37)return;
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
