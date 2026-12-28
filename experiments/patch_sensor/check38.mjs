import assert from 'node:assert/strict';
import {readFile,writeFile,access} from 'node:fs/promises';
import {setTimeout as delay} from 'node:timers/promises';
import path from 'node:path';

export async function check({evaluate,until,shot,click,sel,ui,temp,capture}){
  const read=id=>evaluate("document.getElementById('"+id+"')?.textContent");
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
  await until(()=>evaluate("!!document.getElementById('sensor38')"),'portal');
  await click('sensor38');await ready('approach');await shot('initial');
  await click('advance');await ready('approach');
  await click('autoRun');await click('pauseRun');await ready('holding');
  assert.match(await read('feedback'),/夹取/);
  await click('advance');await ready('holding');
  assert.match(await read('signal'),/20 \/ 120/);
  await shot('waiting');
  await click('autoRun');await ready('done');await shot('complete');
  await click('export');
  const file=path.join(temp,'C7-XYZ.json');
  await until(()=>access(file).then(()=>true,()=>false),'download');
  const {scene,frames,inputs,assessment:a}=JSON.parse(await readFile(file,'utf8'));
  assert.ok(scene.sensor38 && scene.case.seed===2 && scene.profile==='burst');
  assert.ok(a.passed && a.count===16 && a.total===16);
  const waits=inputs.filter(i=>i.wait).map(i=>i.wait.elapsed);
  assert.deepEqual(waits,[20,40,60,80]);
  assert.ok(frames.every((f,i)=>!i||frames[i-1].ms<f.ms));
  assert.equal(frames.at(-1).ms,a.time_ms);
  await click('load');await ready('archive');await click('replay');await delay(800);
  assert.ok(await evaluate("Number(document.getElementById('seek').value)>0"));
  await click('replay');
  await sel('profile','outage');await click('reset');await ready('approach');
  await click('autoRun');await ready('rejected');
  assert.match(await ui(),/120 ms/);
  assert.match(await read('signal'),/120 \/ 120/);
  await shot('outage');
  await writeFile(path.join(capture,'verified.json'),JSON.stringify({
    a,frames:frames.length,waits,stop:await ui(),time:await read('time')},null,2));
}
