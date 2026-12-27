import assert from 'node:assert/strict';
import {readFile,access} from 'node:fs/promises';
import {setTimeout as delay} from 'node:timers/promises';
import path from 'node:path';

export async function check({evaluate,until,shot,click,sel,ui,temp}){
  async function ready(state){
    const end=Date.now()+65000;
    await until(async()=>{
      const s=await evaluate("document.getElementById('status')?.dataset.state");
      if(s===state)return true;
      if(['error','failed','rejected'].includes(s)||Date.now()>end){
        await shot('failure');
        throw Error(state+' '+await ui());
      }
    },state);
  }
  const read=id=>evaluate("document.getElementById('"+id+"').textContent");
  await until(()=>evaluate("!!document.getElementById('xyz')"),'portal');
  await click('xyz');await ready('approach');await shot('initial');
  const start=await read('coords');
  await evaluate("document.dispatchEvent(new KeyboardEvent('keydown',{code:'ArrowRight'}))");
  await ready('approach');
  assert.notEqual(start,await read('coords'));
  await click('reset');await ready('approach');
  assert.equal(start,await read('coords'));
  await click('pick');await ready('approach');
  const pose=await read('coords');
  await sel('z',-11);await click('apply');await ready('rejected');
  assert.match(await ui(),/platform/);
  assert.equal(pose,await read('coords'));await shot('blocked');
  await sel('z',0);
  for(const [id,state] of [['close','holding'],['up','holding'],['across','holding'],
      ['drop','holding'],['open','released'],['retreat','released'],['finish','done']]){
    await click(id);await ready(state);console.log(id,await ui());
    if(['up','across','finish'].includes(id))await shot(id);
  }
  await click('export');
  const file=path.join(temp,'C7-XYZ.json');
  await until(()=>access(file).then(()=>true,()=>false),'download');
  const r=JSON.parse(await readFile(file,'utf8'));
  assert.ok(r.assessment.passed && r.inputs.length===8);
  assert.ok(r.frames.every((f,i)=>!i || r.frames[i-1].ms<f.ms));
  assert.equal(r.frames.at(-1).ms,r.assessment.time_ms);
  await click('load');await ready('archive');
  await click('replay');await delay(800);
  assert.ok(await evaluate("Number(document.getElementById('seek').value)>0"));
  await click('replay');
  await sel('archive',await evaluate("document.querySelector('#archive').options[1].value"));
  await click('load');await ready('archive');
  assert.match(await ui(),/中止/);
  await evaluate("location.assign('/')");
  await until(()=>evaluate("!!document.querySelector('tbody tr')"),'history');
  await shot('portal');
}
