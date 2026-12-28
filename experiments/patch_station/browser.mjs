// Exercise the installed Edge browser on a private profile and an ephemeral local server.
import assert from 'node:assert/strict';
import {spawn} from 'node:child_process';
import {mkdtemp, mkdir, readFile, readdir, writeFile} from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';

import {setTimeout as delay} from 'node:timers/promises';

const recovery = process.argv[2]==='recoverycheck';
const backup = process.argv[2]==='backupcheck' || recovery;
if (!['livecheck','faultcheck','backupcheck','recoverycheck','trainingcheck','operatorcheck','xyzcheck','paircheck','arccheck','servocheck','sensorcheck'].includes(process.argv[2]) || !process.argv[3]) {
  throw Error('Usage: node browser.mjs livecheck|faultcheck|backupcheck|recoverycheck|trainingcheck|operatorcheck|xyzcheck|paircheck|arccheck|servocheck|sensorcheck <station-output-directory>');
}
const out=path.resolve(process.argv[3]);
const url=new URL((await readFile(path.join(out,'lab_url.txt'),'utf8')).trim());
if(url.protocol!=='http:' || url.hostname!=='127.0.0.1' || !url.port || url.pathname!=='/' || url.username || url.password) {
  throw Error('Expected local station.py server');
}
const capture=await mkdtemp(path.join(out,'browser-check-'));
console.log('Capture directory',capture);
const temp = await mkdtemp(path.join(os.tmpdir(),'ring-browser-'));
let edge;
async function until(check, message) {
  const end = Date.now()+900000;
  while(Date.now()<end) {
    const result = await check();
    if(result) return result;
    await delay(150);
  }
  throw Error(message);
}

try {
  await mkdir(path.join(temp,'profile'));edge=spawn(path.join(process.env['ProgramFiles(x86)'],'Microsoft/Edge/Application/msedge.exe'),
    ['--headless=new','--no-default-browser-check','--disable-background-networking','--no-first-run','--disable-extensions','--window-size=1440,960','--use-angle=swiftshader','--enable-unsafe-swiftshader','--remote-debugging-port=0','--remote-debugging-address=127.0.0.1',
     '--user-data-dir='+path.join(temp,'profile'),'about:blank'],
    {windowsHide:true,stdio:['ignore','ignore','pipe']});
  const pending=new Map();
  let id=0;
  edge.stderr.on('data',b=>console.log(String(b).slice(0,250)))
  const endpoint=path.join(temp,'profile','DevToolsActivePort');
  let lines;
  await until(async()=>{

    try{lines=(await readFile(endpoint,'utf8')).trim().split(/\r?\n/);return lines.length===2}catch{return false}
  },'start');
  const sock=new WebSocket('ws://127.0.0.1:'+lines[0]+lines[1]);
  await new Promise((res,rej)=>{sock.onopen=res;sock.onerror=rej})
  sock.onmessage=ev=>{
    const msg=JSON.parse(ev.data),request=pending.get(msg.id);
    if(request){
      pending.delete(msg.id);
      if(msg.error)request.reject(Error(msg.error.message));else request.resolve(msg.result)
    }
  }
  function call(method,params={},sessionId) {
    const request=++id;
    return new Promise((resolve,reject)=>{
      const timer=setTimeout(()=>{pending.delete(request);reject(Error(method+' timed out'));},95000);
      pending.set(request,{resolve:r=>{clearTimeout(timer);resolve(r);},reject:e=>{clearTimeout(timer);reject(e);}});
      sock.send(JSON.stringify({id:request,method,params,sessionId}));
    });
  }
  const {targetId}=await call('Target.createTarget',{url:'about:blank'});
  const {sessionId}=await call('Target.attachToTarget',{targetId,flatten:true});
  await call('Browser.setDownloadBehavior',{behavior:'allow',downloadPath:temp});
  await call('Page.navigate',{url:url.href},sessionId);
  async function evaluate(expression) {
    const res=await call('Runtime.evaluate',{expression,returnByValue:true},sessionId);
    if(res.exceptionDetails) throw Error(res.exceptionDetails.exception?.description || res.exceptionDetails.text);
    return res.result.value;
  }
  async function shot(name){
    const pic=await call('Page.captureScreenshot',{format:'png',captureBeyondViewport:true},sessionId);
    await writeFile(path.join(capture,name+'.png'),Buffer.from(pic.data,'base64'))
  }
  const click=id=>evaluate("document.getElementById('"+id+"').click()");
  const sel=async (id,value)=>evaluate("document.getElementById('"+id+"').value='"+value+"';document.getElementById('"+id+"').dispatchEvent(new Event('change'))");
  const ui=()=>evaluate("document.getElementById('status')?.textContent");
  const waitCase=async key=>until(async()=>{
    const status=await ui();
    if(status?.includes('中止')) throw Error(status);
    return status?.includes('已完成 · '+key)
  },key);
  if(process.argv[2]==='sensorcheck'){
    const {check} = await import('../patch_sensor/check38.mjs');
    await check({evaluate,until,shot,click,sel,ui,temp,capture});
  }else if(process.argv[2]==='servocheck'){
    const {check} = await import('../patch_servo/check37.mjs');
    await check({evaluate,until,shot,click,sel,ui,temp,capture});
  }else if(process.argv[2]==='arccheck'){
    const {check} = await import('../patch_arc/check36.mjs');
    await check({evaluate,until,shot,click,sel,ui,temp,capture});
  }else if(process.argv[2]==='paircheck'){
    const {check} = await import('../patch_pair/check35.mjs');
    await check({evaluate,until,shot,click,sel,ui,temp,capture});
  }else if(process.argv[2]==='xyzcheck'){
    const {check} = await import('../patch_xyz/check33.mjs');
    await check({evaluate,until,shot,click,sel,ui,temp});
  }else if(process.argv[2]==='operatorcheck'){
    const {check} = await import('../patch_operator/operator_check.mjs');
    await check({evaluate,until,shot,click,sel,ui,temp});
  }else if(process.argv[2]==='trainingcheck'){
    const {check} = await import('../patch_training/training_check.mjs');
    await check({evaluate,until,shot,click,sel,ui,waitCase,temp,capture});
  }else{
  await until(async()=>{const msg=await ui();if(msg?.includes("失败")||msg?.includes("无法"))throw Error(msg);return await evaluate("document.getElementById('run')?.disabled===false")},'init');
  console.log('init',await ui());await shot('initial');
  await waitCase(backup?'loss_P':'center_P');
  await click('full');await delay(800);await shot('whole');
  await click('near');await delay(800);await shot('near');
  await click('next');
  assert.equal(await evaluate("document.getElementById('slider').value"),'480');
  await click('prev');await click('play');await delay(560);await click('play');
  assert.ok(+(await evaluate("document.getElementById('slider').value"))>479);
  await click('iso');
  async function verify(key,archive){
    const id=await evaluate("mode.job");
    const baseDir=archive?out:path.join(out,'browser',id);
    const folder=path.join(baseDir,'records',key);
    const trial=JSON.parse(await readFile(path.join(folder,'index.json')));
    const base=JSON.parse(await readFile(path.join(folder,trial.folder,'result.json')));
    const audit=JSON.parse(await readFile(path.join(folder,'events.json')));
    if(archive)assert.equal(id,'archive');else assert.notEqual(id,'archive');
    assert.equal(await evaluate("mode.events.rest.length"),389);
    assert.equal(await evaluate("mode.events.event.fallback"),audit.event.fallback);
    await evaluate("document.querySelector('[data-phase=rest]').click()");
    assert.equal(await evaluate("document.getElementById('stable').textContent"),trial.stable?'稳定':'未稳定');
    await click('json');await click('csv');
    const name=key+'_'+id;
    await until(async()=>(await readdir(temp)).filter(f=>f===name+'.csv'||f===name+'.json').length===2, 'downloads', true);
    const rec=JSON.parse(await readFile(path.join(temp,name+'.json')));
    const csv=(await readFile(path.join(temp,name+'.csv'),'utf8')).trim().split(/\r?\n/);
    const keys=csv[0].split(','), vals=csv[1].split(',');
    assert.equal(rec.row.key,key);assert.equal(rec.row.run,id);
    assert.deepEqual(rec.result.end_mm,base.end_mm);
    assert.equal(rec.row.passed,trial.qualified);
    assert.equal(rec.row.final_ms,4525);
    assert.equal(rec.row.stable100,trial.stable);
    assert.equal(rec.row.policy,trial.case.policy);
    assert.equal(rec.row.apply_us,audit.event.apply);
    if(backup && archive){
      assert.equal(rec.row.standby_us,20000);
      assert.equal(rec.row.apply_us,null);
      assert.deepEqual([rec.row.command_x_mm,rec.row.command_y_mm],recovery?[-3.5,-2.6]:[-3,-2]);
      assert.equal(await evaluate("document.getElementById('apply').textContent"),recovery?'加强补偿 · 20 ms':'备用轨迹 · 20 ms');
      if(recovery){
        assert.equal(vals[keys.indexOf('recovery')],'strong');
        assert.equal(+vals[keys.indexOf('slip_mm_s')],audit.event.recovery.slip_mm_s);
        assert.equal(rec.row.selection_us,audit.event.recovery.selection_us);
      }
      assert.equal(vals[keys.indexOf('standby_us')],'20000');
    }
    assert.equal(rec.row.error_mm,base.final_offset_mm);
    for(const k of ['run','key','x_mm','y_mm','error_mm','final_ms','passed','apply_us','fallback'])
      assert.equal(vals[keys.indexOf(k)],String(rec.row[k]??''));
    await writeFile(path.join(capture,name+'.export.json'),JSON.stringify(rec.row,null,2));
    console.log('verified',name,rec.row.error_mm,rec.row.fallback,rec.row.passed)
  }
  if(backup){
    await verify('loss_P',true);
    await shot('standby');
    for(const key of ['late_P','overrun_P','reorder_P','center_D']){
      const [group,policy]=key.split('_');
      await sel('scenario',group);await sel('policy',policy);await click('load');
      await waitCase(key);await verify(key,true);
    }
    if(recovery){
      await sel('scenario','center');await sel('policy','P');
      await click('run');
      await until(()=>evaluate("!document.getElementById('halt').disabled"),'run');
      await click('halt');
      await until(async()=> (await ui()).includes('已暂停'),'pause');
      const t=await evaluate("document.getElementById('progress').value");
      await click('tick');
      await until(async()=> (await evaluate("document.getElementById('progress').value"))===t+1,'step');
      await click('halt');await waitCase('center_P');
      await verify('center_P',false);await shot('computed');
    }
  }else if(process.argv[2]==='livecheck'){
    await verify('center_P',true);
    await click('run');
    await until(()=>evaluate("!document.getElementById('halt').disabled"),'begin');
    await click('halt');
    await until(async()=> (await ui()).includes('已暂停'),'pause');
    const t=await evaluate("document.getElementById('progress').value");
    await click('tick');
    await until(async()=> (await evaluate("document.getElementById('progress').value"))===t+1,'physical step');
    await delay(550);assert.equal(await evaluate("document.getElementById('progress').value"),t+1);
    await shot('stepped');await click('halt');
    await waitCase('center_P');
    await verify('center_P',false);
    await shot('computed');
    const frame=await evaluate("document.getElementById('slider').value");
    await click('pair');await waitCase('center_L');
    assert.equal(await evaluate("document.getElementById('slider').value"),frame);
    await verify('center_L',true);await shot('over');
    await click('pair');await waitCase('center_D');await verify('center_D',true);
    await click('pair');await waitCase('center_P');
    assert.notEqual(await evaluate("mode.job"),'archive');
  }else{
    for(const [group,reason] of [['overrun','over_budget'],['loss','missing_by_deadline'],['reorder','no_slot'],['late','no_slot'],['early',null],['novel1',null],['novel2',null]]){
      await sel('scenario',group);await click('load');await waitCase(group+'_P');
      await verify(group+'_P',true);
      if(reason)assert.equal(await evaluate("mode.events.event.fallback"),reason);
      if(group==='overrun')await shot('timeout');
    }
    await click('run');await until(()=>evaluate("!document.getElementById('halt').disabled"),'run');
    await click('reset');await until(async()=> (await ui()).includes('已重置'),'reset');
    await click('load');await waitCase('center_P');await delay(1200);
    assert.equal(await evaluate("mode.index.case.id"),'center_P')
  }
  }
  console.log('browser checks passed');await call('Browser.close');
}finally{edge?.kill()}
