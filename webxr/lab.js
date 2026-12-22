import {viewer} from './lab_view.js';
import {boardEditor} from './lab_editor.js';
const $=id=>document.getElementById(id);
const names={start:'初始静置',depart:'离开根姿',approach:'接近目标',grasp_pose:'对准夹持点',close:'闭合钳瓣',lift:'提起',transfer:'搬运',lower_to_peg:'下放',open:'张开钳瓣',retreat:'撤离',bridge:'转向下一件',return:'回到根姿',settle:'静置验收'};
const colors=['橙','绿'];
let scene, info, current, frames=[], busy=false, playing=false, failed=false;
const axes=['boardX','boardY','postY'];
const editor=boardEditor(controls,load);
let closest=-1;
for(const id of axes){
 for(let x=-5;x<=5;x++)$(id).add(new Option(x>0?'+'+x:String(x),String(x),x===0,x===0));
}
function layout(){
 return $('task').value==='arc'?[0,0,0]:[...axes.map(id=>Number($(id).value)),...editor.offsets]
}
function key(){
 const prefix=$('rcm').value+'-';
 if($('task').value==='arc'){
   const n=5+8*$('angle').selectedIndex+2*$('mass').selectedIndex+$('dx').selectedIndex;
   return prefix+'arc'+String(n).padStart(2,'0')
 }
 return prefix+$('orange').value+$('green').value+$('order').value;
}
function notice(msg,error=false){
 $('status').textContent=msg;$('status').className=error?'error':''
}
function controls(){
 const offset=layout();
 editor.refresh(busy);
 const pending=info&&(key()!==info.key||Array.from({length:15},(_,i)=>i).some(i=>(offset[i]||0)!==(info.plan.layout_mm?.[i]||0)));
 const lock=!current||busy||failed||editor.open;
 $('state').textContent=failed?'需要重载':playing?'正在演算':busy?'计算中':pending?'设置未载入':current?.done?'已结束':'就绪';
 for(const s of document.querySelectorAll('select'))s.disabled=busy;
 $('load').disabled=busy;
 $('load').textContent=offset.some(Boolean)?'重新规划并载入':'载入任务';
 $('play').disabled=!playing&&(lock||current.done||pending);
 $('play').textContent=playing?'暂停':'连续运行';
 $('reset').disabled=busy||!info;
 $('step').disabled=lock||current.done||pending;
 $('step').textContent=current&&!current.done?'下一步 · '+names[info.stages[current.index][1]]:'下一步';
 $('scrub').disabled=busy||frames.length<2||editor.open;
 $('closest').disabled=busy||editor.open;
 $('export').disabled=busy||!current;
 if(!busy&&editor.open&&!failed)notice('拖动台面上的柱或环。虚线圆表示目标环外缘。关闭自动规划可一次调整多个对象。');
 else if(!busy&&!failed&&pending)notice('设置已更改，请载入新任务。');
}
function display(index){
 const frame=frames[index]; if(!frame)return;
 $('scrub').value=index;
 scene.update(frame);
 const p=info.plan,review=index!==frames.length-1&&!busy;
 const gap=frame.clearance;
 $('clearance').hidden=p.task!=='ring';
 $('clearance').className=gap&&gap.mm<=0?'hit':gap&&gap.mm<1?'warn':'';
 $('distance').textContent='钳瓣至夹具　'+(gap?gap.mm.toFixed(3)+' mm · '+gap.jaw+' / '+gap.fixture:'≥ 5 mm')+
    (gap&&gap.mm<1?'　'+(gap.mm<=0?'接触':'间隙小于 1 mm'):'');
 $('closest').hidden=closest<0;
 if(closest>=0)$('closest').textContent='回看最近点 · '+frames[closest].clearance.mm.toFixed(3)+' mm';
 $('phaseTag').textContent=review?'历史回看':(current.done&&!busy?'演算结束':'MuJoCo · 接触仿真');
 $('phase').textContent=(frame.phase==='start'?'':colors[frame.lane]+' → '+p.targets[frame.lane]+'　')+names[frame.phase];
 $('time').textContent=(frame.ms/1000).toFixed(2)+' / '+(p.ms/1000).toFixed(2)+' s';
 $('metrics').innerHTML=colors.map((color,i)=>{
   const dist=1000*Math.hypot(...info.targets[i].map((x,j)=>x-frame.xyz[i][j]));
   const hold=frame.retained[i];
   return '<div class="readout '+(i?'green':'')+'"><div class="line"><b>'+color+(p.task==='ring'?'环':'件')+' → '+p.targets[i]+'</b><span>接触 '+frame.contacts[i]+' / 2 瓣</span></div>'+
   '<div class="values"><div><span>距目标中心</span><strong>'+dist.toFixed(2)+' mm</strong></div><div><span>搬运双瓣接触</span><strong>'+(hold==null?'—':(100*hold).toFixed(1)+'%')+'</strong></div></div>'+
   (frame.orientation?'<div class="line"><span>相对静置姿态</span><span>偏航 '+frame.orientation.yaw_deg[i].toFixed(2)+'°　倾斜 '+frame.orientation.tilt_deg[i].toFixed(2)+'°</span></div>':'')+'</div>'
 }).join('');
}
async function request(action,route){
 const response=await fetch('/lab/action',{method:'POST',headers:{'Content-Type':'application/json','X-Lab':'desktop'},
   body:JSON.stringify({action,key:route,layout_mm:action==='plan'?layout():undefined,token:current?.token,revision:current?.revision})});
 if(action==='plan'&&response.status===400)throw Error('请用 start_lab.bat 启动新版服务并检查输入。');
 if(!response.ok)throw Error(({403:'请使用本机 127.0.0.1 地址。',400:'任务或输入模型校验失败。',409:'会话已过期，请重新载入。',503:'需要安装项目物理仿真依赖。'})[response.status]||'仿真服务未响应，请重新载入。');
 const data=await response.json();
 if(data.rejected)throw Error('布局未通过 · '+data.rejected+'。请减小偏移或更换路线。');
 return data
}
function updateHistory(){
 $('history').replaceChildren();
 for(const h of current.history){
   const b=document.createElement('button');b.textContent=colors[h.lane]+' · '+names[h.phase];
   b.onclick=()=>{if(!busy)display(frames.findIndex(f=>f.ms===h.ms))};
   $('history').append(b)
 }
}
async function load(){
 if(busy)return;
 busy=true;failed=false;controls();notice('正在初始化自由物体和真实钳瓣…');
 const custom=layout().some(Boolean),start=Date.now();
 $('audit').hidden=true;
 const progress=()=>notice('正在拟合轨迹并检查双臂碰撞 · '+Math.floor((Date.now()-start)/1000)+' 秒。首次规划需等待，请勿刷新。');
 if(custom)progress();
 const clock=custom?setInterval(progress,1000):null;
 try{
   const data=await request(custom?'plan':'start',key());
   if(custom&&(!data.plan.preflight||layout().some((x,i)=>x!==data.plan.layout_mm[i])))throw Error('服务返回的布局与请求不符。');
   await scene.prepare(data);
   editor.close();
   info=current=data;frames=data.frames.slice();closest=frames[0].clearance?0:-1;
   const p=info.plan;
   if(p.preflight){
     const g=p.preflight;
     $('audit').hidden=false;
     $('audit').textContent='规划通过 · '+g.samples+' 个姿态 · 最小臂间隙 '+g.gap_mm.toFixed(2)+' mm · 最大 RCM 误差 '+g.max_rcm_mm.toFixed(2)+' mm · 最小奇异值比 '+g.min_ratio.toFixed(4);
     if(g.departure_lift_mm)$('audit').textContent+=' · 起步绕行抬高 '+g.departure_lift_mm+' mm';
     if(g.retreat_lift_mm)$('audit').textContent+=' · 撤离绕行抬高峰值 '+g.retreat_lift_mm+' mm';
     if(g.refined_lanes?.length)$('audit').textContent+=' · 已细分'+g.refined_lanes.map(s=>names[s.phase]).join('、')+'指令';
     const bias=Math.hypot(...(p.release_bias_mm?.[0]||[0,0]));
     if(bias>1e-8)$('audit').textContent+=' · 两环释放点各向外偏移 '+bias.toFixed(2)+' mm';
   }
   $('sceneName').innerHTML=p.rcm+'　/　'+(p.task==='ring'?'四柱双环':'钝弧形件')+'　·　'+colors[Number(p.order[0])]+'先行<small>橙 → '+p.targets[0]+'　绿 → '+p.targets[1]+(p.task==='arc'?'　±'+p.angle+'°　'+p.mass+' g　X '+p.dx+' mm':'　170 × 102 mm')+'</small>';
   $('ports').innerHTML=p.ports.map((xyz,i)=>(i?'右':'左')+'　'+xyz.map(v=>(v*1000).toFixed(2)).join('　')).join('<br>');
   $('outcome').hidden=true;$('scrub').max=0;
   display(0);updateHistory();notice('连续运行完整任务，或按“下一步”逐段操作。暂停后可拖动时间条回看。')
   if(p.preflight)$('sceneName').querySelector('small').textContent+='　台面 XY ('+p.layout_mm.slice(0,2).join(', ')+')　柱排 Y '+p.layout_mm[2]+' mm';
 }catch(e){failed=true;notice(e.message+(info?' 当前画面保留上次任务。':''),true)}
 finally{clearInterval(clock);busy=false;controls()}
}
async function advance(auto){
 if(busy||!current||current.done||failed)return;
 playing=auto;busy=true;controls();
 notice(auto?'正在逐步求解接触。暂停时将完成当前短段。':'正在完成当前动作…');
 try{
   do{
     current=await request(auto?'tick':'next');
     const start=frames.length;frames.push(...current.frames);
     for(let j=start;j<frames.length;j++){
       const g=frames[j].clearance;
       if(g&&(closest<0||g.mm<frames[closest].clearance.mm))closest=j;
     }
     $('scrub').max=frames.length-1;
     for(let i=start;i<frames.length;i++){
       if(auto&&!playing)break;
       display(i);
       if(i<frames.length-1)await new Promise(resolve=>setTimeout(resolve,auto?24:7))
     }
     updateHistory()
   }while(playing&&!current.done)
   if(current.done){
     const r=current.result;
     $('outcome').hidden=false;$('outcome').className=r.passed?'':'fail';
     $('outcome').textContent=(r.passed?(info.plan.preflight?'验收通过 · 新布局物理仿真':'验收通过 · 参考轨迹一致'):'验收未通过 · '+Object.keys(r.checks).filter(k=>!r.checks[k]).concat(r.issues).join(', '))+
       '　最大落点偏差 '+Math.max(...r.errors).toFixed(3)+' mm'+(r.yaw.length?'　最大偏航 '+Math.max(...r.yaw.map(Math.abs)).toFixed(3)+'°':'');
     notice('本次仿真已结束。可回看、导出或重新载入任务。')
   }else notice('已暂停。继续运行将从最新物理状态推进。')
 }catch(e){failed=true;notice(e.message,true)}
 finally{busy=playing=false;controls();display(frames.length-1)}
}
$('play').onclick=()=>{if(playing){playing=false;controls()}else advance(true)};
$('step').onclick=()=>advance(false);
$('load').onclick=load;
$('reset').onclick=load;
$('scrub').oninput=()=>display(Number($('scrub').value));
$('closest').onclick=()=>{if(!busy&&closest>=0){$('iso').click();display(closest)}};
$('export').onclick=()=>{
 const out={key:info.key,plan:info.plan,root:info.root,history:current.history,completed:current.done,
    result:current.result,frames,units:{xyz:'m',ms:'ms',lift:'mm',errors:'mm',yaw:'deg'}};
 const url=URL.createObjectURL(new Blob([JSON.stringify(out)],{type:'application/json'}));
 const a=document.createElement('a');a.href=url;a.download=[info.key,...(info.plan.layout_mm||[]),Date.now()].join('_')+'.json';a.click();
 setTimeout(()=>URL.revokeObjectURL(url),2000)
};
for(const s of document.querySelectorAll('select'))s.onchange=()=>{
 $('rings').hidden=$('task').value==='arc';$('arcs').hidden=!$('rings').hidden;
 if($('green').value===$('orange').value){
   const other=s.id==='orange'?$('green'):$('orange');other.selectedIndex=(other.selectedIndex+1)%4
 }
 controls()
};
try{scene=viewer($('view'),$('labels'));load()}catch(e){notice(e.message,true)}

