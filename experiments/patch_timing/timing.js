
// User controls for the stage 24 local solver. 'mode' always refers to a completed run.
let epoch=0, job=null, busy=false, paused=false, presets=[], ready=false;
const recent=new Map();
const faults={normal:'固定延迟',jitter:'随机抖动',loss:'连续丢包',timeout:'计算超时',reorder:'乱序到达'};
const labels={A:'旧观测',B:'指定包',D:'旧观测延后'};
const reasons={compute_timeout:'计算超过截止',missing_by_deadline:'截止未收到',invalid_stamp_or_age:'时戳或包龄无效',invalid_plan_or_signal:'轨迹或信号异常',invalid_geometry:'几何拒绝'};
const set=(id,s)=>$(id).textContent=s;
const millis=x=>x==null?'—':(x/1000)+' ms';
function pause(){clearInterval(timer);timer=null;set('play','播放')}
function show(index){if(!mode)return;$('slider').value=Math.min(mode.frames.length-1,Math.max(0,index));draw()}
function notice(s){set('status',s)}
async function request(path,body){
 const res=await fetch(path,body?{method:'POST',body:JSON.stringify(body),headers:{'X-Lab':'24','Content-Type':'application/json'}}:{});
 if(!res.ok)throw Error('当前记录尚不可用，请选择新计算或其他工况');
 const json=await res.json();if(json.error)throw Error(json.error);return json
}
function enabled(flag){
 busy=flag;
 for(const id of ['fault','policy','seed','lag','run','load'])$(id).disabled=flag||!ready;
 for(const id of ['play','next','prev','pair','json','csv','slider'])$(id).disabled=flag||!mode;
 for(const btn of $('stages').children)btn.disabled=flag||!mode;
 $('halt').disabled=!job;$('tick').disabled=!job||!paused;
 $('progress').hidden=!job;
 if(!flag && ready)configure();
}
function clear(){
 pause(); mode=null; $('view').style.visibility='hidden';
 for(const id of ['source','criteria','error','xy','age','apply','cmd','solve','why','touch','force','z','audit','clock','name'])set(id,'—');
 $('dot').style.visibility='hidden';$('slider').value=0;set('verdict','待验收');$('badge').className='';
 set('label','尚未完成');$('progress').value=0
}
function configure(){
 const normal=$('fault').value==='normal';
 $('lag').disabled=!normal;
 if(!normal)$('lag').selectedIndex=0;
 if($('seed').options.length!==(normal?1:3)){
   $('seed').replaceChildren(...(normal?[new Option('无噪声','0')]:[2401,2402,2403].map(s=>new Option(s,s))))
 }
 $('seed').disabled=normal;
 const canDelay=normal&&$('lag').selectedIndex===0;
 $('policy').options[2].disabled=!canDelay;
 if(!canDelay&&$('policy').value==='D')$('policy').value='B'
}
function preset(){
 return presets.find(c=>c.fault===$('fault').value&&c.lag===parseInt($('lag').value)&&c.mode===$('policy').value&&c.seed===+$('seed').value)
}
function display(rec,frame){
 mode=rec;const {result:r,audit:a,index:idx,events:ev}=rec;
 const c=idx.case,t=ev.event,pass=idx.qualified;
 const xy=r.target_mm.map((v,i)=>r.end_mm[i]-v);
 set('source',(mode.job==='archive'?'历史回放':'新计算 '+mode.job)+' · '+c.id);
 set('label',c.mode+' / '+labels[c.mode]+'　·　'+c.lag+' ms　·　'+faults[c.fault]+'　'+(c.seed||''));
 $('badge').className=pass?'':'fail';
 set('verdict',pass?'综合通过':!a.passed?'几何未通过':!r.checks.resting?'静置未通过':!r.passed?'接触未通过':'落点超差');
 set('error',mm(r.final_offset_mm));set('xy',xy.map(x=>x.toFixed(2)).join(' / ')+' mm');
 const reasonsCN={closed:'闭合',bilateral:'双瓣保持',lift:'提起',transport:'横移',held_until_open:'开钳前接触',released:'释放',resting:'末段静置',rigid_clear:'刚体碰撞',overlap:'接触重叠',hinge:'铰链范围'};
 const failed=Object.entries(r.checks).filter(([k,v])=>!v).map(([k])=>reasonsCN[k]||k);
 if(r.final_offset_mm>5)failed.push('落点超差');
 set('criteria',failed.length?'未通过 · '+failed.join('、'):'物理、几何及落点检查通过');
 $('dot').style.visibility='visible';$('dot').setAttribute('cx',xy[0]*7);$('dot').setAttribute('cy',-xy[1]*7);
 set('age',millis(t.age));set('apply',millis(t.apply));set('why',reasons[t.fallback]||'无');
 set('cmd',idx.correction.map(x=>x.toFixed(2)).join(' / ')+' mm');
 set('solve',ev.wall.plan_ms==null?'未触发':ev.wall.plan_ms.toFixed(1)+' ms');
 set('audit','最小臂间隙 '+mm(a.arm_gap_mm)+'　·　最大 RCM 误差 '+a.max_rcm_mm.toFixed(5)+' mm　·　已审计 '+a.samples+' 个姿态');
 $('slider').max=rec.frames.length-1;$('view').style.visibility='visible';
 show(frame??(r.phase_start.lower*r.dt*200-1));enabled(false);
 notice('已完成 · '+c.id+'　/　同帧切换优先使用本次计算记录，缺少配对时读取历史结果。')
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
     notice('新计算 '+id+'　·　'+(paused?'已暂停':s.tick>=905?'几何审计中':s.tick?'物理积分中':'初始化中')+'　·　'+s.tick*5+' / 4525 ms')
     await new Promise(r=>setTimeout(r,450))
   }
 }catch(e){$('reset').disabled=false;fail(e,token)}
}
function exportResult(csv){
 const r=mode.result,e=mode.events.event,a=mode.audit,c=mode.index.case;
 const row={run:mode.job,key:c.id,mode:c.mode,seed:c.seed,lag_ms:c.lag,steps:r.steps,dt_s:r.dt,
   final_ms:mode.frames.at(-1).t,x_mm:r.end_mm[0],y_mm:r.end_mm[1],error_mm:r.final_offset_mm,
   age_us:e.age,apply_us:e.apply,compute_us:e.compute_us,plan_ms:mode.events.wall.plan_ms,
   fallback:e.fallback,gap_mm:a.arm_gap_mm,rcm_mm:a.max_rcm_mm,passed:mode.index.qualified};
 const text=csv?Object.keys(row).join(',')+'\r\n'+Object.values(row).join(',')+'\r\n':JSON.stringify({row,...mode});
 const aTag=document.createElement('a');aTag.download=c.id+'_'+mode.job+(csv?'.csv':'.json');
 aTag.href=URL.createObjectURL(new Blob([text],{type:csv?'text/csv':'application/json'}));aTag.click();
 setTimeout(()=>URL.revokeObjectURL(aTag.href),3000)
}
$('fault').onchange=$('lag').onchange=configure;
$('load').onclick=()=>load(preset());
$('run').onclick=compute;
$('reset').onclick=async()=>{
 ++epoch;pause();enabled(true);const old=job;
 try{if(old)await request('/reset',{id:old});job=null;clear();$('fault').value='normal';$('lag').selectedIndex=0;$('policy').value='B';enabled(false);notice('已重置，可加载历史回放或启动新计算');$('iso').click()}
 catch(e){notice(e.message)}
};
$('halt').onclick=()=>request(paused?'/resume':'/pause',{id:job}).catch(e=>notice(e.message));
$('tick').onclick=()=>request('/step',{id:job}).catch(e=>notice(e.message));
$('csv').onclick=()=>exportResult(true);$('json').onclick=()=>exportResult(false);
$('slider').oninput=()=>{pause();draw()};
$('next').onclick=()=>{pause();show(+$('slider').value+1)};
$('prev').onclick=()=>{pause();show(+$('slider').value-1)};
$('pair').onclick=()=>{
 const c=mode.index.case,key=c.group+'_'+(c.mode==='B'?'A':'B');
 const p=presets.find(v=>v.id===key);
 $('fault').value=p.fault;$('lag').value=p.lag+' ms';configure();$('seed').value=p.seed;$('policy').value=p.mode;
 load(p,recent.get(key)||'archive',+$('slider').value)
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
   for(const [phase,label] of Object.entries(names)){
     const b=document.createElement('button');b.textContent=label;b.dataset.phase=phase;
     b.onclick=()=>{pause();show(mode.frames.map(f=>f.phase).lastIndexOf(phase))};$('stages').append(b)
   }
   ready=true;enabled(false);$('reset').disabled=false;await load(preset())
 }catch(e){notice(e.message)}
}
start();
