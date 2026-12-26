import assert from 'node:assert/strict';
import {readFile, readdir, writeFile} from 'node:fs/promises';
import path from 'node:path';
import {setTimeout as delay} from 'node:timers/promises';

export async function check({evaluate,until,shot,click,sel,ui,waitCase,temp,capture}) {
  const home = () => until(()=>evaluate("document.querySelector('#stats')?.textContent.includes('完成')||document.querySelector('#stats')?.textContent.includes('暂无')"),'dashboard');
  const follow = async route => {
    await evaluate("document.querySelector('a[href=\""+route+"\"]').click()");
    await delay(900);
    await until(()=>evaluate('location.pathname==='+JSON.stringify(route)),'route '+route);
  };
  const rigidReady = async () => {
    if(await evaluate("document.querySelector('#status')?.classList.contains('error')"))throw Error(await ui());
    return evaluate("document.querySelector('#step')?.disabled===false")
  };
  await home();
  const count=await evaluate("document.querySelectorAll('#rows tr').length");
  await follow('/flex');
  await waitCase('loss_P');
  await shot('flex');
  await click('run');
  await until(()=>evaluate("!document.getElementById('halt').disabled"),'integration');
  await follow('/');
  await home();
  for(const task of ['ring','arc']){
    await follow('/'+task);
    await until(rigidReady,task);
    assert.equal(await evaluate("document.querySelector('#task').value"),task);
    await click('step');await until(rigidReady,'step');
    await click('play');
    await until(async()=>{
      if(await evaluate("document.querySelector('#status').classList.contains('error')"))throw Error(await ui());
      return evaluate("!document.getElementById('outcome').hidden")
    },task+' done');
    const verdict=await evaluate("document.getElementById('outcome').textContent");
    console.log(task,verdict);
    assert.ok(verdict.includes('验收通过'));
    await shot(task);
    await follow('/');
    await home();
  }
  await until(async()=>{
    await click('refresh');await delay(800);
    return await evaluate("document.querySelectorAll('#rows tr').length")>=count+3;
  },'completed runs');
  await shot('portal');
  await click('json');await click('csv');
  await until(async()=>['training.csv','training.json'].every(f=>readdirCache.includes(f))||
    (readdirCache=await readdir(temp),false),'downloads');
  const json=JSON.parse(await readFile(path.join(temp,'training.json')));
  const csv=await readFile(path.join(temp,'training.csv'),'utf8');
  assert.equal(csv.trim().split(/\r?\n/).length,json.length+1);
  for(const name of ['ring','arc','flex']){
    await sel('filter',name);
    const expected=json.filter(r=>r.task===name);
    assert.ok(expected.length>0 && expected[0].passed);
    assert.equal(await evaluate("document.querySelectorAll('#rows tr').length"),expected.length);
  }
  await writeFile(path.join(capture,'verified.json'),JSON.stringify(json,null,2));
}
let readdirCache=[];
