// Exercise the installed Edge browser on a private profile and an ephemeral local server.
import assert from 'node:assert/strict';
import {spawn} from 'node:child_process';
import {mkdtemp, mkdir, readFile, readdir, rm, writeFile} from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
import {setTimeout as delay} from 'node:timers/promises';

const root = fileURLToPath(new URL('../', import.meta.url));
const needle=process.argv.includes('--needle');
const out = path.join(root,needle?'outputs/workspace/desktop_needle_check':'outputs/workspace/desktop_ring_check/bilateral');
const temp = await mkdtemp(path.join(os.tmpdir(),'ring-browser-'));
const server = spawn(path.join(root,'.venv/Scripts/python.exe'),['scripts/desktop_twin.py','--port','0'],
  {cwd:root,windowsHide:true,env:{...process.env,OPENBLAS_NUM_THREADS:'1'}});
server.stderr.pipe(process.stderr);
let edge;
async function until(check, message) {
  const end = Date.now()+90000;
  while(Date.now()<end) {
    const result = await check();
    if(result) return result;
    await delay(150);
  }
  throw Error(message);
}

try {
  let log='';
  server.stdout.on('data', chunk=>log+=chunk);
  const base=await until(()=>log.match(/http:\/\/127\.0\.0\.1:\d+/)?.[0], 'Desktop startup failed');
  edge=spawn(path.join(process.env['ProgramFiles(x86)'],'Microsoft/Edge/Application/msedge.exe'),
    ['--headless','--no-first-run','--disable-extensions','--disable-gpu','--remote-debugging-pipe',
     '--user-data-dir='+path.join(temp,'profile'),'about:blank'],
    {windowsHide:true,stdio:['ignore','ignore','ignore','pipe','pipe']});
  const pending=new Map();
  let id=0, buffer='';
  edge.stdio[4].setEncoding('utf8');
  edge.stdio[4].on('data',chunk=>{
    buffer+=chunk;
    let i;
    while((i=buffer.indexOf('\0'))>=0) {
      const msg=JSON.parse(buffer.slice(0,i));buffer=buffer.slice(i+1);
      const request=pending.get(msg.id);
      if(request) {
        pending.delete(msg.id);
        if(msg.error) request.reject(Error(msg.error.message)); else request.resolve(msg.result);
      }
    }
  });
  function call(method,params={},sessionId) {
    const request=++id;
    return new Promise((resolve,reject)=>{
      const timer=setTimeout(()=>{pending.delete(request);reject(Error(method+' timed out'));},30000);
      pending.set(request,{resolve:r=>{clearTimeout(timer);resolve(r);},reject:e=>{clearTimeout(timer);reject(e);}});
      edge.stdio[3].write(JSON.stringify({id:request,method,params,sessionId})+'\0');
    });
  }
  const {targetId}=await call('Target.createTarget',{url:'about:blank'});
  const {sessionId}=await call('Target.attachToTarget',{targetId,flatten:true});
  await call('Browser.setDownloadBehavior',{behavior:'allow',downloadPath:temp});
  await call('Page.navigate',{url:base+'/ring.html'+(needle?'?task=needle':'')},sessionId);
  async function evaluate(expression) {
    const res=await call('Runtime.evaluate',{expression,returnByValue:true},sessionId);
    if(res.exceptionDetails) throw Error(res.exceptionDetails.exception?.description || res.exceptionDetails.text);
    return res.result.value;
  }
  const ready=()=>evaluate('document.querySelector("#export")?.disabled===false');
  await until(ready,'Scene did not load');
  await mkdir(out,{recursive:true});
  const cases=needle?['nominal','shift'].flatMap(layout=>[0,20,-20].map(yaw=>[layout+'_'+yaw,layout,true,yaw])):
    [['nominal','nominal',true],['shift','shift',true]];
  cases.push(['open_control','nominal',false,0]);
  for(const [name,layout,grasp,yaw] of cases) {
    if(await evaluate('document.querySelector("#layout").value')!==layout) {
      await evaluate(`document.querySelector("#layout").value=${JSON.stringify(layout)};document.querySelector("#layout").dispatchEvent(new Event("change"))`);
      await until(ready,'Layout change failed');
    }
    if(needle && await evaluate('Number(document.querySelector("#yaw").value)')!==yaw){
      await evaluate(`document.querySelector("#yaw").value="${yaw}";document.querySelector("#yaw").dispatchEvent(new Event("change"))`);
      await until(ready,'Orientation change failed');
    }
    for(const action of ['reset','next','next',...(grasp?['close']:[]),'next','next','next','open','next','settle']) {
      await evaluate(`document.querySelector('[data-action="${action}"]').click()`);
      await until(ready,'Action failed: '+action);
      if(needle && name==='nominal_0' && await evaluate('state.last==="lift"')){
        const shot=await call('Page.captureScreenshot',{format:'png',captureBeyondViewport:true},sessionId);
        await writeFile(path.join(out,'lift.png'),Buffer.from(shot.data,'base64'));
      }
    }
    const before=new Set(await readdir(temp));
    await evaluate('document.querySelector("#export").click()');
    const file=await until(async()=>(await readdir(temp)).find(f=>f.endsWith('.json')&&!before.has(f)),'No download');
    const result=JSON.parse(await readFile(path.join(temp,file),'utf8'));
    assert.equal(result.baseline.layout,layout);
    assert.equal(result.baseline.candidate,'wrist_plus');
    if(needle) assert.equal(result.baseline.needle_yaw_deg,yaw);
    const passed=needle?result.placed:result.seated;
    await writeFile(path.join(out,name+'.json'),JSON.stringify(result,null,2));
    assert.equal(passed,grasp);
    assert.equal(result.phase,result.total);
    const lift=result.history.find(r=>r.last==='lift');
    if(grasp) {
      const [minimum,maximum] = needle?[25,40]:[29,32];
      assert.ok(lift.lift_mm>minimum && lift.lift_mm<maximum);
    } else assert.ok(Math.abs(lift.lift_mm)<1);
    assert.ok(lift.right_insertion_mm>14 && lift.right_insertion_mm<17);
    assert.ok(Math.abs(result.right_insertion_mm)<1);
    console.log(name,passed,lift.lift_mm,lift.right_insertion_mm);
  }
  await call('Browser.close');
} finally {
  edge?.kill();
  server.kill();
  const profileDir=path.resolve(temp);
  if(path.dirname(profileDir)===path.resolve(os.tmpdir()) && path.basename(profileDir).startsWith('ring-browser-')) {
    await rm(profileDir,{recursive:true,force:true,maxRetries:6,retryDelay:300});
  }
}
