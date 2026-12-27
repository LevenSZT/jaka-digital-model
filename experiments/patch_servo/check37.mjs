import assert from 'node:assert/strict';
import {readFile,writeFile,access} from 'node:fs/promises';
import {setTimeout as delay} from 'node:timers/promises';
import path from 'node:path';

export async function check({evaluate,until,shot,click,sel,ui,temp,capture}){
  const read=id=>evaluate("document.getElementById('"+id+"')?.textContent");
  async function waitFor(state){
    await until(async()=>{
      const s=await evaluate("document.getElementById('status')?.dataset.state");
      if(s===state)return true;
      if(['error','failed','rejected'].includes(s)){
        await shot('failure');
        throw Error(state+' '+await ui());
      }
    },state);
  }
  await until(()=>evaluate("!!document.getElementById('servo37')"),'portal');
  await click('servo37');await waitFor('approach');await shot('initial');
  await click('advance');await waitFor('approach');
  assert.match(await read('feedback'),/定位/);
  await click('autoRun');await click('pauseRun');await waitFor('holding');
  assert.match(await read('feedback'),/夹取/);
  await shot('paused');
  await click('autoRun');await waitFor('done');await shot('complete');
  await click('export');
  const file=path.join(temp,'C7-XYZ.json');
  await until(()=>access(file).then(()=>true,()=>false),'download');
  const {scene,frames,inputs,assessment:a}=JSON.parse(await readFile(file,'utf8'));
  assert.ok(scene.servo37 && scene.case.seed===2 && scene.policy==='servo');
  assert.ok(a.passed && a.count===16 && a.total===16);
  assert.ok(a.first.passed && a.rings.every(r=>r.passed && r.release_ms>=80));
  assert.equal(inputs.flatMap(i=>i.feedback||[]).filter(f=>f.stage==='drop').length,2);
  assert.ok(frames.every((f,i)=>!i||frames[i-1].ms<f.ms));
  assert.equal(frames.at(-1).ms,a.time_ms);
  await click('load');await waitFor('archive');await click('replay');await delay(800);
  assert.ok(await evaluate("Number(document.getElementById('seek').value)>0"));
  await click('replay');
  await sel('policy','fixed');await click('reset');await waitFor('approach');
  assert.match(await read('trialInfo'),/固定角度/);
  await click('autoRun');await waitFor('failed');await shot('control');
  assert.match(await read('round'),/橙件未执行/);
  await writeFile(path.join(capture,'verified.json'),JSON.stringify({
    a,frames:frames.length,control:await read('round'),condition:scene.case},null,2));
}
