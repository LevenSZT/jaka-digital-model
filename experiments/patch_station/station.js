
// User controls for the stage 28 local solver. 'mode' always refers to a completed run.
let epoch=0, job=null, busy=false, paused=false, presets=[], ready=false;
const recent=new Map();
const labels={P:'一次修正',L:'局部近似',D:'下放逆解'};
const reasons={over_budget:'超过 5 ms 预算',no_slot:'截止前无可用周期',invalid_plan:'规划拒绝',compute_timeout:'计算超过截止',missing_by_deadline:'截止未收到',invalid_stamp_or_age:'时戳或包龄无效',invalid_plan_or_signal:'轨迹或信号异常',invalid_geometry:'几何拒绝'};
const set=(id,s)=>$(id).textContent=s;
const millis=x=>x==null?'—':(x/1000)+' ms';
function pause(){clearInterval(timer);timer=null;set('play','播放')}
function show(index){if(!mode)return;$('slider').value=Math.min(mode.frames.length-1,Math.max(0,index));draw();rest()}
function notice(s){set('status',s)}
async function request(path,body){
 const res=await fetch(path,body?{method:'POST',body:JSON.stringify(body),headers:{'X-Lab':'24','Content-Type':'application/json'}}:{});
 if(!res.ok)throw Error('当前记录尚不可用，请选择新计算或其他工况');
 const json=await res.json();if(json.error)throw Error(json.error);return json
}
function enabled(flag){
 busy=flag;
 for(const id of ['scenario','policy','run','load'])$(id).disabled=flag||!ready;
 for(const id of ['play','next','prev','pair','json','csv','slider'])$(id).disabled=flag||!mode;
 for(const btn of $('stages').children)btn.disabled=flag||!mode;
 $('halt').disabled=!job;$('tick').disabled=!job||!paused;
 $('progress').hidden=!job;
 if(!flag && ready)configure();
}
function clear(){
 pause(); mode=null; $('view').style.visibility='hidden';
 for(const id of ['stable','revoked','source','criteria','error','xy','age','apply','cmd','solve','why','touch','force','z','audit','clock','name'])set(id,'—');
 $('dot').style.visibility='hidden';$('slider').value=0;set('verdict','待验收');$('badge').className='';
 set('label','尚未完成');$('progress').value=0
}
function preset(){return presets.find(c=>c.id===$('scenario').value+'_'+$('policy').value)}
function available(c){return c&&(c.archived||recent.has(c.id))}
function pair(){
 if(!mode)return;
 const keys=presets.filter(c=>c.group===mode.index.case.group&&available(c));
 if(keys.length<2)return;
 return keys[(keys.findIndex(c=>c.id===mode.index.case.id)+1)%keys.length]
}
function configure(){
 const c=preset();
 $('load').disabled=busy||!available(c);
 $('load').textContent=c&&recent.has(c.id)?'最新回放':'历史回放';
 $('pair').disabled=busy||!pair();
}
function rest(){
 if(!mode)return;
 const tick=Number($('slider').value)+1, trace=mode.events.rest;
 const r=trace[tick-trace[0].tick];
 set('stable',!r?'尚未开钳':r.ms<100?'收集中':r.ready?'稳定':'未稳定');
 set('revoked',r?r.revoked:0)
}
function display(rec,frame){
 mode=rec;const {result:r,audit:a,index:idx,events:ev}=rec;
 const c=idx.case,t=ev.event,pass=idx.qualified;
 const xy=r.target_mm.map((v,i)=>r.end_mm[i]-v);
 set('source',(mode.job==='archive'?'历史回放':'新计算 '+mode.job)+' · '+c.id);
 set('label',labels[c.policy]+'　·　'+c.lag+' ms　·　起点 +'+c.shift+' mm　·　μ '+c.mu);
 $('badge').className=pass?'':'fail';
 set('verdict',pass?'综合通过':!a.passed?'几何未通过':!r.checks.resting?'静置未通过':!r.passed?'接触未通过':'落点超差');
 set('error',mm(r.final_offset_mm));set('xy',xy.map(x=>x.toFixed(2)).join(' / ')+' mm');
 const reasonsCN={closed:'闭合',bilateral:'双瓣保持',lift:'提起',transport:'横移',held_until_open:'开钳前接触',released:'释放',resting:'末段静置',rigid_clear:'刚体碰撞',overlap:'接触重叠',hinge:'铰链范围'};
 const failed=Object.entries(r.checks).filter(([k,v])=>!v).map(([k])=>reasonsCN[k]||k);
 if(r.final_offset_mm>5)failed.push('落点超差');
 set('criteria',failed.length?'未通过 · '+failed.join('、'):'物理、几何及落点检查通过');
 $('dot').style.visibility='visible';$('dot').setAttribute('cx',xy[0]*7);$('dot').setAttribute('cy',-xy[1]*7);
 set('age',millis(t.poll==null?null:t.poll-t.stamp));set('apply',t.apply!=null&&!idx.correction.some(Boolean)?'零修正':millis(t.apply));set('why',(reasons[t.fallback]||(!idx.correction.some(Boolean)?'观测未触发修正':'无'))+(ev.wall.injected_us?'（注入 6 ms）':''));
 if(t.standby_us!=null)set('apply','备用轨迹 · '+millis(t.standby_us));
 if(t.recovery){
   const s=t.recovery;
   set('apply',(s.method==='strong'?'加强补偿':'原轨迹')+' · '+millis(t.standby_us));
   set('age',millis(s.poll_us-s.stamp_us)+' · '+s.slip_mm_s.toFixed(3)+' mm/s');
 }
 set('cmd',idx.correction.map(x=>x.toFixed(2)).join(' / ')+' mm');
 set('solve',ev.wall.elapsed_ms==null?'未触发':ev.wall.elapsed_ms.toFixed(2)+' / 5 ms');
 set('audit','最小臂间隙 '+mm(a.arm_gap_mm)+'　·　最大 RCM 误差 '+a.max_rcm_mm.toFixed(5)+' mm　·　已审计 '+a.samples+' 个姿态');
 $('slider').max=rec.frames.length-1;$('view').style.visibility='visible';
 show(frame??(r.phase_start.lower*r.dt*200-1));enabled(false);
 notice('已完成 · '+c.id+'　/　同帧切换可比较本工况已完成的各项策略。')
}
async function record(key,jid,token,frame){
 const rec=await request('/data/'+key+'/'+jid);
 if(token!==epoch)return;
 if(rec.job!==jid||rec.index.case.id!==key)throw Error('记录不匹配');
 if(jid!=='archive')recent.set(key,jid);
 job=null;display(rec,frame)
}
function fail(e,token){if(token!==epoch)return;notice(e.message);enabled(!!job)}
async function load(c,jid='archive',frame){
 if(!c||busy)return;
 const token=++epoch;pause();enabled(true);notice('载入已审计记录 '+c.id+' …');
 try{await record(c.id,jid,token,frame)}catch(e){fail(e,token)}
}
async function compute(){
 if(busy)return;
 const c=preset(),token=++epoch;clear();enabled(true);notice('创建新的物理计算…');
 $('reset').disabled=true;
 try{
   const {id}=await request('/run',{key:c.id});
   $('reset').disabled=false;
   job=id;paused=false;set('halt','暂停计算');enabled(true);
   while(token===epoch){
     const s=await request('/status/'+id);
     if(token!==epoch)return;
     if(s.state==='done'){
       job=null;enabled(true);notice('正在校验并载入新记录…');
       return await record(c.id,id,token)
     }
     if(s.state!=='running'){job=null;throw Error('计算中止，请查阅任务日志 '+id)}
     paused=s.paused;$('tick').disabled=!paused;set('halt',paused?'继续计算':'暂停计算');
     $('progress').value=s.tick;
     notice('新计算 '+id+'　·　'+(paused?'已暂停':s.tick>=905?'几何审计中':s.tick?'物理积分中':'初始化中')+'　·　'+s.tick*5+' / 4525 ms'+(s.elapsed_ms!=null?'　·　反馈 '+s.elapsed_ms.toFixed(2)+' ms':'')+(s.fallback?'　·　'+reasons[s.fallback]:'')+(s.stable==null?'':s.stable?'　·　已稳定':'　·　监测静置中'))
     await new Promise(r=>setTimeout(r,450))
   }
 }catch(e){$('reset').disabled=false;fail(e,token)}
}
function exportResult(csv){
 const r=mode.result,e=mode.events.event,a=mode.audit,c=mode.index.case;
 const row={run:mode.job,key:c.id,policy:c.policy,stable100:mode.index.stable,revoked:mode.index.revoked,elapsed_ms:mode.events.wall.elapsed_ms,injected_us:mode.events.wall.injected_us,policy_tick_us:e.poll,seed:c.seed,lag_ms:c.lag,steps:r.steps,dt_s:r.dt,
   final_ms:mode.frames.at(-1).t,x_mm:r.end_mm[0],y_mm:r.end_mm[1],error_mm:r.final_offset_mm,
   age_us:e.age,apply_us:e.apply,standby_us:e.standby_us,compute_us:e.compute_us,plan_ms:mode.events.wall.plan_ms,
   command_x_mm:mode.index.correction[0],command_y_mm:mode.index.correction[1],
   recovery:e.recovery?.method,slip_mm_s:e.recovery?.slip_mm_s,selection_us:e.recovery?.selection_us,
   fallback:e.fallback,gap_mm:a.arm_gap_mm,rcm_mm:a.max_rcm_mm,passed:mode.index.qualified};
 const text=csv?Object.keys(row).join(',')+'\r\n'+Object.values(row).join(',')+'\r\n':JSON.stringify({row,...mode});
 const aTag=document.createElement('a');aTag.download=c.id+'_'+mode.job+(csv?'.csv':'.json');
 aTag.href=URL.createObjectURL(new Blob([text],{type:csv?'text/csv':'application/json'}));aTag.click();
 setTimeout(()=>URL.revokeObjectURL(aTag.href),3000)
}
$('scenario').onchange=$('policy').onchange=()=>{configure();notice('待选工况 · '+preset().id+'　/　'+(available(preset())?'可载入回放或启动新仿真':'暂无回放，请启动新仿真'))};
$('load').onclick=()=>load(preset(),recent.get(preset().id)||'archive');
$('run').onclick=compute;
$('reset').onclick=async()=>{
 ++epoch;pause();enabled(true);const old=job;
 try{if(old)await request('/reset',{id:old});job=null;clear();$('scenario').value='center';$('policy').value='P';enabled(false);notice('已重置，可加载历史回放或启动新计算');$('iso').click()}
 catch(e){notice(e.message)}
};
$('halt').onclick=()=>request(paused?'/resume':'/pause',{id:job}).catch(e=>notice(e.message));
$('tick').onclick=()=>request('/step',{id:job}).catch(e=>notice(e.message));
$('csv').onclick=()=>exportResult(true);$('json').onclick=()=>exportResult(false);
$('slider').oninput=()=>{pause();draw();rest()};
$('next').onclick=()=>{pause();show(+$('slider').value+1)};
$('prev').onclick=()=>{pause();show(+$('slider').value-1)};
$('pair').onclick=()=>{
 const p=pair();if(!p)return;
 $('scenario').value=p.group;$('policy').value=p.policy;
 load(p,recent.get(p.id)||'archive',+$('slider').value)
};
$('play').onclick=()=>{
 if(timer)return pause();
 if($('slider').value===$('slider').max)show(0);
 set('play','暂停回放');timer=setInterval(()=>{show(+$('slider').value+1);if($('slider').value===$('slider').max)pause()},20)
};
function view(y,p,z,lock=false){full=false;yaw=y;pitch=p;zoom=z;follow=lock;draw()}
$('full').onclick=()=>{full=true;yaw=.50;pitch=.66;zoom=.98;follow=false;draw()};
$('iso').onclick=()=>view(.37,.46,1);
$('top').onclick=()=>view(0,Math.PI/2,1.03);
$('near').onclick=()=>view(.29,.34,2.2,true);
async function start(){
 enabled(true);$('reset').disabled=true;
 try{
   presets=await request('/cases');data=await request('/assets');init();
   if(presets[0].recovery){
     set('edition','JAKA　/　离线实验台　 30');
     set('backup','回退在 15 ms 读取转运结束前 5 ms 的观测。末段滑移低于 3.30 mm/s 时在 20 ms 加强补偿，否则保持原轨迹');
     document.querySelector('h1').textContent='柔性片放置 · 滑移反馈与回退';
     $('scenario').querySelector('[value="early"]').remove();
     $('scenario').value='loss';
   }else if(presets[0].standby){
     set('edition','JAKA　/　离线实验台　 29');
     set('backup','缺包或超时时在 20 ms 启用预排的备用轨迹，及时零修正会取消备用轨迹');
     document.querySelector('h1').textContent='柔性片放置 · 异常回退';
     $('scenario').value='loss';
   }
   for(const [phase,label] of Object.entries(names)){
     const b=document.createElement('button');b.textContent=label;b.dataset.phase=phase;
     b.onclick=()=>{pause();show(mode.frames.map(f=>f.phase).lastIndexOf(phase))};$('stages').append(b)
   }
   ready=true;enabled(false);$('reset').disabled=false;if(available(preset()))await load(preset());else notice('请选择工况并启动新计算')
 }catch(e){notice(e.message)}
}
start();
