import assert from 'node:assert/strict';
import {readFile,access} from 'node:fs/promises';
import {setTimeout as delay} from 'node:timers/promises';
import path from 'node:path';

export async function check({evaluate,until,shot,click,sel,ui,temp}){
  async function ready(state){
    const end=Date.now()+90000;
    await until(async()=>{
      const s=await evaluate("document.getElementById('status')?.dataset.state");
      if(s==='error'||Date.now()>end)throw Error(state+' '+await ui());
      return s===state;
    },state);
  }
  await until(()=>evaluate("!!document.getElementById('manual')"),'portal');
  await click('manual');
  for(const [key,name] of [['C7-BA01','ring'],['C7-arc07','arc']]){
    if(name==='arc')await sel('task',key);
    await ready('advance');
    await click('go');
    for(let i=0;i<2;i++){
      await ready('clamp');
      assert.equal(await evaluate("document.querySelector('#release').disabled"),true);
      if(!i)await shot(name+'-clamp');
      if(i===0)await click('clamp');
      else await evaluate("document.dispatchEvent(new KeyboardEvent('keydown',{code:'KeyA'}))");
      await ready('release');
      if(!i)await shot(name+'-release');
      if(i===0)await click('release');
      else await evaluate("document.dispatchEvent(new KeyboardEvent('keydown',{code:'KeyB'}))");
    }
    await ready('done');
    console.log(key,await ui(),await evaluate("document.querySelector('#verdict').textContent"));
    await shot(name+'-done');
    await click('replay');await delay(450);
    const pos=await evaluate("Number(document.querySelector('#seek').value)");
    assert.ok(pos>0 && pos<await evaluate("Number(document.querySelector('#seek').max)"));
    await click('replay');await click('export');
    const file=path.join(temp,key+'-guided.json');
    await until(()=>access(file).then(()=>true,()=>false),'download');
    const {frames,assessment:a}=JSON.parse(await readFile(file,'utf8'));
    assert.ok(a.guided && a.passed && a.checks.reference && a.total===a.count);
    assert.deepEqual(a.inputs.map(i=>i.action),['clamp','release','clamp','release']);
    assert.equal(frames.at(-1).ms,a.time_ms);
    assert.ok(frames.every((f,i)=>!i||f.ms>frames[i-1].ms));
  }
  await evaluate("location.reload()");
  await ready('advance');
  await click('load');await ready('archive');
  assert.ok((await ui()).includes('通过'));
  await click('reset');await ready('advance');
  await click('go');await ready('clamp');
  await click('reset');await ready('advance');
  await click('load');await ready('archive');
  assert.ok((await ui()).includes('中止'));
  await shot('interrupted');
  await evaluate("location.assign('/')");
  await until(()=>evaluate("document.querySelectorAll('tbody tr').length>=2"),'history');
  await shot('portal');
}
