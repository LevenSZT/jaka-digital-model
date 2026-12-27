import assert from 'node:assert/strict';
import {readFile,writeFile,access} from 'node:fs/promises';
import {setTimeout as delay} from 'node:timers/promises';
import path from 'node:path';

export async function check({evaluate,until,shot,click,sel,ui,temp,capture}){
  const read=id=>evaluate("document.getElementById('"+id+"').textContent");
  const disabled=id=>evaluate("document.getElementById('"+id+"').disabled");
  async function ready(state){
    const end=Date.now()+90000;
    await until(async()=>{
      const s=await evaluate("document.getElementById('status')?.dataset.state");
      if(s===state)return true;
      if(['error','failed','rejected'].includes(s)||Date.now()>end){
        await shot('failure');
        throw Error(state+' '+await ui());
      }
    },state);
  }
  await until(()=>evaluate("!!document.getElementById('xyz')"),'portal');
  await click('xyz');await ready('approach');await shot('initial');
  const cold=await read('round');
  await sel('orange','D');assert.ok(await disabled('assign'));
  await sel('orange','A');await sel('green','C');await click('assign');await ready('approach');
  const warm=await read('round');
  assert.match(warm,/A → C/);
  for(const lane of [0,1]){
    if(lane){
      assert.ok(await disabled('pick'));
      await click('above');await ready('approach');
    }
    for(const [id,s] of [['pick','approach'],['close','holding'],['up','holding'],['across','holding'],
               ['drop','holding'],['open','released'],['retreat','released'],['finish',lane?'done':'approach']]){
      assert.equal(await disabled(id),false,id);
      await click(id);await ready(s);
      console.log(lane,id,await ui());
      if(id==='across'||id==='finish')await shot(id+lane);
    }
    if(!lane)assert.match(await read('round'),/橙环已通过/);
  }
  await click('export');
  const file=path.join(temp,'C7-XYZ.json');
  await until(()=>access(file).then(()=>true,()=>false),'download');
  const {frames,inputs,assessment:a}=JSON.parse(await readFile(file,'utf8'));
  assert.ok(a.passed && a.posts==='AC' && a.count===12 && a.total===12);
  assert.ok(a.first.passed && a.rings.every(r=>r.passed));
  assert.equal(inputs.filter(s=>s.checkpoint).length,1);
  assert.ok(inputs.every(s=>s.audit.min_margin_deg>=2-1e-8));
  assert.ok(frames.every((f,i)=>!i||frames[i-1].ms<f.ms));
  assert.equal(frames.at(-1).ms,a.time_ms);
  await click('load');await ready('archive');await click('replay');await delay(800);
  assert.ok(await evaluate("Number(document.getElementById('seek').value)>0"));
  await click('replay');
  await writeFile(path.join(capture,'verified.json'),JSON.stringify({cold,warm,a,frames:frames.length},null,2));
  await evaluate("location.assign('/')");
  await until(()=>evaluate("!!document.querySelector('tbody tr')"),'scores');
  await shot('portal');
}
