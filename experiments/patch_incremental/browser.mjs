// Exercise the installed Edge browser on a private profile using the local offline replay.
import assert from 'node:assert/strict';
import {spawn} from 'node:child_process';
import {mkdtemp, mkdir, readFile, writeFile} from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import {pathToFileURL} from 'node:url';
import {setTimeout as delay} from 'node:timers/promises';

if(!process.argv[2])throw Error('Expected stage 25 directory');
const out=path.resolve(process.argv[2]);
const temp = await mkdtemp(path.join(os.tmpdir(),'ring-browser-'));
let edge;
async function until(check, message) {
  const end = Date.now()+60000;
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
  await call('Page.navigate',{url:pathToFileURL(path.join(out,'replay.html')).href},sessionId);
  async function evaluate(expression) {
    const res=await call('Runtime.evaluate',{expression,returnByValue:true},sessionId);
    if(res.exceptionDetails) throw Error(res.exceptionDetails.exception?.description || res.exceptionDetails.text);
    return res.result.value;
  }
  async function shot(name){
    const pic=await call('Page.captureScreenshot',{format:'png',captureBeyondViewport:true},sessionId);
    await writeFile(path.join(out,name+'.png'),Buffer.from(pic.data,'base64'))
  }
  const click=id=>evaluate("document.getElementById('"+id+"').click()");
  await until(()=>evaluate("document.querySelector('#stages')?.children.length===12"),'load');
  assert.equal(await evaluate("document.getElementById('mode').options.length"),10);
  await click('full');await delay(350);await shot('whole');
  await click('near');await delay(350);await shot('close');
  const summary=JSON.parse(await readFile(path.join(out,'display.json'),'utf8'));
  for(let i=0;i<10;i++){
    await evaluate("document.getElementById('mode').value='"+i+"';document.getElementById('mode').dispatchEvent(new Event('change'));document.getElementById('slider').value=510;document.getElementById('slider').dispatchEvent(new Event('input'))");
    const ui=await evaluate("({error:document.getElementById('error').textContent,passed:!document.getElementById('badge').classList.contains('fail'),phase:document.getElementById('name').textContent})");
    assert.equal(ui.error,summary[i].error_mm.toFixed(2)+' mm');
    assert.equal(ui.passed,summary[i].passed);
    const radius=await evaluate("(()=>{const point=document.getElementById('"+(i%2?'newPoint':'refPoint')+"');return Math.hypot(point.cx.baseVal.value,point.cy.baseVal.value)/10})()");
    assert.ok(Math.abs(radius-summary[i].error_mm)<1e-5);
    if(i===3){
      await evaluate("document.querySelector('[data-phase=rest]').click()");
      await delay(350);await shot('slow');
      await evaluate("document.getElementById('slider').value=510;document.getElementById('slider').dispatchEvent(new Event('input'))");
    }
    await click('toggle');
    assert.equal(await evaluate("Number(document.getElementById('mode').value)"),i^1);
    assert.equal(await evaluate("document.getElementById('name').textContent"),ui.phase);
    console.log(i,ui.error,ui.passed,ui.phase);
  }
  await click('toggle');await click('iso');
  await evaluate("document.querySelector('[data-phase=rest]').click()");
  await delay(350);await shot('landing');
  console.log('browser checks passed');await call('Browser.close');
}finally{edge?.kill()}
