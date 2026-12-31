import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { bundleGroup, initialBoard, layoutJSON, minimumWidth, place, resizeBoard,
  shareGuide, sharedKeys, pinMap } from '../board.mjs';
import { localBoard, measure, solve, solveAll } from '../routing.mjs';
import { conflict } from '../clearance.mjs';
import { stats } from '../lengths.mjs';
import factory from '../dist/router.mjs';
import { layouts } from './layouts.mjs';

const data=JSON.parse(readFileSync(new URL('../zynq.json',import.meta.url)));
const initial=()=>initialBoard(data);

test('initial guides are empty and the 3W slider accounts for every selected net',()=>{
  const model=initial();
  assert.equal(model.groups.reduce((n,g)=>n+g.nets.length,0),71);
  assert.equal(Object.keys(pinMap(model)).length,71);
  assert.equal(layoutJSON(model).guides.length,0);
  assert.equal(minimumWidth([model.groups[0]]),4.62);
  assert.equal(minimumWidth(model.groups),29.82);
  const keys=model.groups.slice(0,4).map(g=>g.key);
  shareGuide(model,keys,{path:[{x:24,y:18}],width:1,layer:1});
  assert.deepEqual(sharedKeys(model,keys[2]),keys);
  for (const g of model.groups.slice(0,4)) assert.equal(g.width,18.48);
  const own=model.groups[0];
  shareGuide(model,[own.key],own);
  assert.equal(sharedKeys(model,'byte2').length,3);
  assert.deepEqual(sharedKeys(model,'byte0'),['byte0']);
});

test('growing left and up preserves existing paths and moving chips invalidates copper',()=>{
  const model=initial();
  model.routes.other={paths:[{net:'test',points:[[10,11,0],[10,11,1],[13,11,1]]}]};
  model.groups[0].path=[{x:-10,y:-12}];
  const dx=model.chips[0].x-10;
  assert.ok(resizeBoard(model));
  assert.ok(model.groups[0].path[0].x>0);
  assert.ok(Math.abs(model.chips[0].x-model.routes.other.paths[0].points[0][0]-dx)<1e-8);
  assert.ok(place(model,'U3',{x:100,y:60,q:0}));
  resizeBoard(model);
  assert.deepEqual(model.routes,{});
  assert.ok(model.width>100 && model.height>60);
});

test('canvas and unrelated chip coordinates do not inflate the search',async()=>{
  const model=initial();
  const grids=[];
  for (const size of [100,10000,10000000]) {
    model.width=model.height=size;
    place(model,'U2',{x:size-12});
    const region=localBoard(model,['byte0']);
    const r=await solve(model,'byte0',factory);
    assert.equal(r.nets,11);
    assert.equal(conflict(model,model.groups[0],r.paths),null);
    grids.push([region.model.width,region.model.height]);
  }
  assert.deepEqual(grids[0],grids[2]);
  place(model,'U3',{x:9000000,y:8000000});
  const large=await solve(model,'byte0',factory);
  assert.equal(large.nets,11);
  assert.ok(large.grids[0]<600000);
  assert.equal(conflict(model,model.groups[0],large.paths),null);
  for (const path of large.paths) for (let i=1;i<path.points.length;i++) {
    const [x,y]=path.points[i-1],[u,v]=path.points[i];
    assert.ok(x===u || y===v || Math.abs(Math.abs(u-x)-Math.abs(v-y))<1e-6);
  }
});

test('the default clock and optional strobes are coupled through each receiver',async()=>{
  const model=initial();
  for (const g of model.groups.filter(g=>g.kind!=='bus')) {
    assert.equal(g.differential,g.kind==='clock');
    g.differential=true;
    const r=await solve(model,g.key,factory);
    assert.equal(r.ok,true,g.key);
    assert.equal(r.nets,g.nets.length);
    assert.equal(conflict(model,g,r.paths),null);
    assert.ok(r.timing[0].pairOK);
    assert.ok(r.timing[0].coupledPct>=model.limits.min_coupled_pct);
  }
});

for (const layout of layouts) test('shared four-byte guide on the '+layout.name+' board',async()=>{
  const model=initial();
  model.width=layout.width;
  model.height=layout.height;
  for (const [ref,x,y] of layout.positions) assert.ok(place(model,ref,{x,y}));
  const groups=model.groups.slice(0,4);
  const keys=groups.map(g=>g.key);
  const path=layout.path.map(([x,y])=>({x,y}));
  shareGuide(model,keys,{path,width:minimumWidth(groups),layer:-1});
  resizeBoard(model);
  const before=JSON.stringify(model);
  const result=await solveAll(model,factory);
  assert.equal(JSON.stringify(model),before);
  assert.equal(result.completed,4);
  assert.deepEqual(Object.keys(result.routes),keys);
  const paths=Object.values(result.routes).flatMap(r=>r.paths);
  const group=bundleGroup(groups);
  assert.equal(conflict(model,group,paths),null);
  assert.equal(measure(model,group,paths).nets,44);
  for(const count of Object.values(stats(paths).viaCounts)) assert.equal(count,2);
  for (const r of Object.values(result.routes)) {
    assert.deepEqual(r.members,keys);
    assert.equal(r.algorithm,'local');
    assert.equal(r.timing[0].matched,9);
    assert.equal(r.timing[0].pairOK,true);
    assert.equal(r.timing[0].lengthOK,layout.name!=='tall');
    assert.equal(r.timing[0].viaOK,true);
    assert.ok(r.guide.hits/r.guide.total>.95);
    assert.ok(r.grids.reduce((a,b)=>a+b)<150000);
  }
  console.info(layout.name,result.seconds.toFixed(2)+' s',result.routes.byte0.grids);
});
