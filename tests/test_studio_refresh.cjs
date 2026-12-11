const assert=require("node:assert/strict");
const {readFileSync}=require("node:fs");
const vm=require("node:vm");
const js=readFileSync("ui/dashboard_assets/app.js","utf8");
const block=js.slice(js.indexOf("let refreshRun ="),js.indexOf('$("file").addEventListener("change"'));
const states = [
  {run_id:"run-1",busy:true,state:{status:"RUNNING"}},
  Error("network"),
  {run_id:"run-1",busy:false,state:{status:"WAITING_APPROVAL"}},
  {run_id:"run-1",busy:false,state:{status:"SUCCEEDED"},decision:{status:"approved"}}
];
let timer, online, visible;
const log=[], seen=[], requests=[], saved=[];
const box={job:null,posting:false,watcher:null,watchVersion:0,
  setTimeout:(fn,ms)=>{timer={fn,ms};return 1;},clearTimeout:()=>{timer=null;},
  set:(n,s)=>log.push([n,s]),controls:()=>{},
  render:(j)=>{box.job=j;seen.push(j.state.status);},
  historyPage:false, validRun:()=>true,
  sessionStorage:{setItem:(k,v)=>saved.push(v),removeItem:(k)=>saved.push("cleared")},
  localStorage:{getItem:()=>null,setItem:()=>{}},
  window:{addEventListener:(e,f)=>online=f},
  document:{hidden:false,addEventListener:(e,f)=>visible=f},
  api:async (...args)=>{requests.push(args);const s=states.shift();if(s instanceof Error)throw s;return s;}
};
async function advance(ms){assert.equal(timer.ms,ms);const {fn}=timer;timer=null;await fn();}
(async()=>{
  vm.runInNewContext(block+"\nwatch('job-temp',null);",box);
  await advance(1); await advance(2000);
  assert.ok(log.some(x=>x[1].includes("Reconnexion")));
  await advance(2000); await advance(5000);
  assert.deepEqual(seen,["RUNNING","WAITING_APPROVAL","SUCCEEDED"]);
  assert.equal(timer,null);
  assert.ok(saved.includes("run-1"));
  assert.equal(saved.at(-1),"cleared");
  assert.ok(requests.every(r=>r[1]===null));
  assert.equal(requests[0][0],"/api/runs/job-temp");
  assert.equal(requests[1][0],"/api/runs/run-1");
  states.push({run_id:"run-1",busy:false,state:{status:"SUCCEEDED"}});
  online();
  await new Promise(setImmediate);
  assert.equal(seen.at(-1),"SUCCEEDED");
  assert.equal(typeof visible,"function");
  console.log("Test Studio: attente, coupure, reprise, fin et retour en ligne OK.");
})().catch(e=>{console.error(e);process.exitCode=1});

