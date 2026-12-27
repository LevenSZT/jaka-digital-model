import assert from 'node:assert/strict';
import {readFile,writeFile,access} from 'node:fs/promises';
import {setTimeout as delay} from 'node:timers/promises';
import path from 'node:path';

export async function check({evaluate,until,shot,click,ui,temp,capture}){
  const corrected=process.argv.includes('--green-turn');
  const disabled=id=>evaluate("document.getElementById('"+id+"').disabled");
  async function ready(state){
    await until(async()=>{
      const s=await evaluate("document.getElementById('status')?.dataset.state");
      if(s===state)return true;
      if(['error','failed','rejected'].includes(s)){
        await shot('failure');
        throw Error(state+' '+await ui());
      }
    },state);
  }
  await until(()=>evaluate("!!document.getElementById('arc36')"),'portal');
  await click('arc36');await ready('approach');await shot('initial');
  for(const lane of [1,0]){
    if(!lane){
      assert.ok(await disabled('pick'));
      await click('above');await ready('approach');
    }
    for(const [id,s] of [['pick','approach'],['close','holding'],['up','holding'],
              ...(!lane?[['correct','holding']]:corrected?[['greenTurn','holding']]:[]),
              ['across','holding'],...(lane && corrected?[['zero','holding']]:[]),['drop','holding'],
              ['open','released'],['retreat','released'],['finish',lane?'approach':'done']]){
      assert.equal(await disabled(id),false,id);
      await click(id);await ready(s);
      if(id==='close')assert.ok(await disabled('positive'));
      if(id==='across'||id==='finish'||id==='correct')await shot(id+lane);
    }
  }
  await click('export');
  const file=path.join(temp,'C7-XYZ.json');
  await until(()=>access(file).then(()=>true,()=>false),'download');
  const {scene,frames,inputs,assessment:a}=JSON.parse(await readFile(file,'utf8'));
  assert.ok(scene.arc36 && a.passed && a.count===16 && a.total===16);
  assert.ok(a.first.passed && a.rings.every(r=>r.passed && r.release_ms>=80 && Math.abs(r.yaw_deg)<=5));
  assert.deepEqual(inputs.filter(s=>s.action==='yaw').map(s=>s.delta),corrected?[-4,4,8]:[8]);
  assert.ok(inputs.every(s=>s.audit.min_margin_deg>=2-1e-8));
  assert.ok(frames.every((f,i)=>!i||frames[i-1].ms<f.ms));
  assert.equal(frames.at(-1).ms,a.time_ms);
  await click('load');await ready('archive');await click('replay');await delay(800);
  assert.ok(await evaluate("Number(document.getElementById('seek').value)>0"));
  await click('replay');
  await writeFile(path.join(capture,'verified.json'),JSON.stringify({a,frames:frames.length},null,2));
  await evaluate("location.assign('/')");
  await until(()=>evaluate("!!document.querySelector('tbody tr')"),'scores');
  await shot('portal');
}
