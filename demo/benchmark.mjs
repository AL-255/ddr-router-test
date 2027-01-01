// Run the same editable inputs through the browser solver under Node.
import assert from 'node:assert/strict';
import { readFileSync, writeFileSync } from 'node:fs';
import { bundleGroup, pinMap } from './board.mjs';
import { conflict } from './clearance.mjs';
import { examples, loadExample, reproduces, totals } from './scenarios.mjs';
import { solveAll, measure } from './routing.mjs';
import { reference } from './reference.mjs';
import factory from './dist/router.mjs';

const record=process.argv.includes('--record');
const results={};
for (const example of examples) {
  const input=JSON.parse(readFileSync(new URL('./'+example.scenario+'.json',import.meta.url)));
  const model=loadExample(input,example);
  assert.deepEqual(model.routes,{});
  const guided=model.groups.filter(g=>g.path.length);
  const group=bundleGroup(guided),pins=pinMap(model);
  const result=await solveAll(model,factory);
  assert.equal(result.completed,guided.length,example.id);
  const paths=Object.values(result.routes).flatMap(r=>r.paths);
  assert.equal(conflict(model,group,paths),null);
  const check=measure(model,group,paths);
  assert.equal(check.nets,group.nets.length);
  assert.equal(check.sinks,group.nets.reduce((n,k)=>n+pins[k].length-1,0));
  for (const pair of check.timing.filter(t=>t.enforced)) {
    assert.ok(pair.pairOK && pair.coupledPct>=model.limits.min_coupled_pct);
  }
  const report=totals(result.routes,result.seconds);
  assert.equal(report.matched,report.data,example.id+' data skew');
  assert.equal(report.pairs,report.pairCount,example.id+' pair skew');
  assert.equal(report.viaIssues,0,example.id+' via count');
  assert.equal(report.overLength,example.id==='tall' ? 4 : 0,example.id+' path limits');
  assert.equal(report.commandMissing,0,example.id+' missing clock');
  if (example.id==='matched' || example.id==='row') {
    assert.equal(report.commands,example.id==='row'?96:48);
    assert.equal(report.commandMatched,report.commands);
    assert.equal(report.hits,report.checkpoints);
  }
  if (example.id==='bank') assert.equal(report.hits,report.checkpoints);
  console.log(example.id,report.nets+' nets',report.sinks+' receivers',report.seconds+' s');
  if (!record) assert.ok(reproduces(reference[example.id],report),JSON.stringify(report));
  results[example.id]=report;
}
if (record) {
  const header='// WebAssembly measurements. Regenerate with node demo/benchmark.mjs --record.\n';
  writeFileSync(new URL('./reference.mjs',import.meta.url),header+'export const reference='+JSON.stringify(results,null,2)+';\n');
}
