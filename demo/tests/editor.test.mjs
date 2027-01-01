import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { bundleGroup, clipLine, initialBoard, layoutJSON, minimumWidth, place, resizeBoard,
  shareGuide, sharedKeys, pinMap, translate } from '../board.mjs';
import { boardSpec, localBoard, measure, solve, solveAll } from '../routing.mjs';
import { copper, copperPaths, frame, viewport } from '../render.mjs';
import { conflict } from '../clearance.mjs';
import { busPaths, commandStats, receiverPaths, stats } from '../lengths.mjs';
import { rowTree } from '../row.mjs';
import { clockTree } from '../differential.mjs';
import factory from '../dist/router.mjs';
import { layouts } from '../layouts.mjs';
import { examples, inputs, loadExample, reproduces, totals } from '../scenarios.mjs';
import { reference } from '../reference.mjs';

const data=JSON.parse(readFileSync(new URL('../zynq.json',import.meta.url)));
const initial=()=>initialBoard(data);

function recordPaths(t) {
  const original=globalThis.Path2D;
  t.after(()=>{
    if (original===undefined) delete globalThis.Path2D;
    else globalThis.Path2D=original;
  });
  globalThis.Path2D=class {
    commands=[];
    moveTo(x,y) {this.commands.push(['M',x,y]);}
    lineTo(x,y) {this.commands.push(['L',x,y]);}
    arc(x,y,r) {this.commands.push(['A',x,y,r]);}
  };
  return {x:0,y:0,s:100,contains:()=>true,line:(...xy)=>clipLine(...xy,[0,0,10,10])};
}

test('copper uses one outline per net and layer across bends and branches',t=>{
  const view=recordPaths(t);
  const {layers,holes}=copperPaths([
    {net:'a',points:[[1,1,0],[4,1,0],[6,3,0],[6,8,0],[6,8,1],[7,8,1]]},
    {net:'a',points:[[4,1,0],[4,5,0]]},
    {net:'b',points:[[1,7,0],[3,7,0]]},
    {net:'c',points:[[7,1,0],[12,1,0],[12,6,0],[7,6,0]]},
  ],view);
  assert.deepEqual(layers.get(0).get('a').commands,[
    ['M',1,1],['L',4,1],['L',6,3],['L',6,8],['M',4,1],['L',4,5],
  ]);
  assert.deepEqual(layers.get(1).get('a').commands,[['M',6,8],['L',7,8]]);
  assert.deepEqual(holes,[{x:6,y:8}]);
  assert.deepEqual(layers.get(0).get('b').commands,[['M',1,7],['L',3,7]]);
  assert.deepEqual(layers.get(0).get('c').commands,[
    ['M',7,1],['L',10,1],['M',10,6],['L',7,6],
  ]);
});

test('a via joins both traces without painting a border across either one',t=>{
  const view=recordPaths(t);
  const route={paths:[{net:'a',points:[[1,2,0],[4,2,0],[4,2,1],[7,2,1]]}]};
  const group={key:'byte',color:'#abcd12'};
  const events=[],hit=[];
  const ctx={
    setLineDash(){},beginPath(){},arc(x,y,r){this.radius=r;},
    fill(){events.push(['disc',this.radius,this.fillStyle]);},
    stroke(path){events.push(['trace',this.strokeStyle,path]);},
  };
  copper(ctx,route,group,false,view,hit,false);
  assert.equal(hit.length,1);
  const path=hit[0].path;
  assert.deepEqual(path.commands,[
    ['M',1,2],['L',4,2],['M',4.1275,2],['A',4,2,.1275],['M',4,2],['L',7,2],
  ]);
  assert.deepEqual(events,[
    ['trace','#0a1b16',path],['trace',group.color,path],['disc',.105,'#14211c'],
  ]);
  events.length=hit.length=0;
  copper(ctx,route,group,true,view,hit,true);
  assert.equal(hit.length,2);
  assert.deepEqual(events.map(e=>e[0]),['disc','trace','trace','trace','trace','disc','disc']);
  assert.deepEqual(events.slice(-2),[['disc',.185,'#ffdb87'],['disc',.105,'#14211c']]);
});

test('opening a wide guide preserves the stock outline and records clock edits',()=>{
  const model=loadExample(data,examples.find(e=>e.id==='matched'));
  assert.deepEqual([model.width,model.height],[data.width,data.height]);
  assert.deepEqual(model.chips,data.chips);
  const original=inputs(model);
  assert.ok(layoutJSON(model).groups.find(g=>g.key==='clock').split);
  model.groups.find(g=>g.kind==='clock').split=false;
  assert.notEqual(inputs(model),original);
});

test('command timing uses the clock at the same receiver and counts only traversed vias',()=>{
  const model=initial();
  const pins={};
  const net='address',reset='reset';
  const group={key:'bus',kind:'bus',nets:[net,reset]};
  model.groups=[group];
  model.resets=[reset];
  const receivers=[10,20,30,40];
  const paths=[];
  for (const name of group.nets) {
    pins[name]=[0,...receivers].map((x,i)=>({x,y:i?5:0,ref:'U'+(i+1)}));
    paths.push({net:name,points:[[0,0,0],[0,0,1],...receivers.map(x=>[x,0,1])]});
    for (const x of receivers) paths.push({net:name,points:[[x,0,1],[x,5,1],[x,5,0]]});
  }
  assert.equal(stats(paths).viaCounts[net],5);
  assert.deepEqual(receiverPaths(paths,net,pins).map(p=>[p.mm,p.vias]),[[15,2],[25,2],[35,2],[45,2]]);
  const bus=busPaths(model,group,paths,pins);
  assert.ok(bus.viaOK);
  const routes={bus:{bus}};
  assert.equal(commandStats(routes).unmeasured,4);
  const reference=receivers.map((x,i)=>({ref:'U'+(i+2),mm:x+5})).reverse();
  routes.clock={timing:[{key:'clock',reference}]};
  assert.equal(commandStats(routes).matched,4);
  reference[0].mm+=22;
  const check=commandStats(routes);
  assert.equal(check.total,4);
  assert.equal(check.matched,3);
  assert.equal(check.worst.ref,'U5');
  assert.equal(check.worst.skew,22);
  delete routes.clock;
  assert.equal(commandStats(routes).total,0);
});

test('a split clock has two coupled and matched receiver paths on a rotated layout',()=>{
  const model=loadExample(data,examples.find(e=>e.id==='seven'));
  const g=model.groups.find(g=>g.kind==='clock');
  const turn=p=>({x:Math.round((model.height-p.y)*10)/10,y:p.x});
  for (let i=0;i<4;i++) {
    const result=clockTree(model,g);
    assert.ok(result);
    assert.equal(conflict(model,g,result.paths),null);
    const check=measure(model,g,result.paths);
    assert.equal(check.sinks,4);
    assert.equal(check.timing[0].reference.length,2);
    assert.ok(check.timing[0].pairOK && check.timing[0].viaOK);
    assert.ok(check.timing[0].coupledPct>=model.limits.min_coupled_pct);
    for (const c of model.chips) Object.assign(c,turn(c),{q:(c.q+1)%4});
    g.path=g.path.map(turn);
    [model.width,model.height]=[model.height,model.width];
  }
});

test('a regular row follows the clock guide in all four rotations and declines irregular spacing',async()=>{
  const source=JSON.parse(readFileSync(new URL('../kintex.json',import.meta.url)));
  const model=loadExample(source,examples.find(e=>e.id==='row'));
  const clock=model.groups.find(g=>g.kind==='clock');
  const turn=p=>({x:Math.round((model.height-p.y)*10)/10,y:p.x});
  for (let i=0;i<4;i++) {
    const row=await rowTree(model,model.groups,factory);
    assert.ok(row);
    assert.equal(row.hubs.size,25);
    assert.equal(row.reserveVias,2);
    const check=measure(model,clock,row.fixed);
    assert.equal(check.sinks,8);
    assert.ok(check.timing[0].viaOK && check.timing[0].pairOK);
    assert.ok(check.timing[0].coupledPct>=model.limits.min_coupled_pct);
    for (const c of model.chips) Object.assign(c,turn(c),{q:(c.q+1)%4});
    for (const g of model.groups) g.path=g.path.map(turn);
    [model.width,model.height]=[model.height,model.width];
  }
  const base=await rowTree(model,model.groups,factory);
  clock.path[1].x+=1;
  clock.path[2].x+=1;
  const edited=await rowTree(model,model.groups,factory);
  assert.ok(edited);
  assert.ok(Math.abs(measure(model,clock,edited.fixed).timing[0].longest-
    measure(model,clock,base.fixed).timing[0].longest-2)<1e-6);
  model.chips[2].x+=.1;
  assert.equal(await rowTree(model,model.groups,factory),null);
});

test('Kintex exports an independent four-memory scenario with editable guides',async()=>{
  const source=JSON.parse(readFileSync(new URL('../kintex.json',import.meta.url)));
  const example=examples.find(e=>e.id==='clock');
  const model=loadExample(source,example);
  const pins=pinMap(model);
  assert.equal(Object.keys(pins).length,115);
  assert.equal(Object.values(pins).reduce((n,p)=>n+p.length-1,0),196);
  assert.equal(model.groups.length,11);
  assert.equal(new Set(model.groups.map(g=>g.color)).size,11);
  assert.equal(layoutJSON(model).scenario,'kintex');
  assert.equal(layoutJSON(model).example,'clock');
  const before=inputs(model);
  const result=await solveAll(model,factory);
  assert.equal(result.completed,1);
  const r=result.routes.clock;
  assert.equal(r.sinks,8);
  assert.equal(r.timing[0].pairOK,true);
  assert.ok(r.timing[0].coupledPct>=90);
  assert.ok(reproduces(reference.clock,totals(result.routes,result.seconds)));
  assert.equal(inputs(model),before);
  model.groups.at(-1).path[0].x+=1;
  assert.notEqual(inputs(model),before);
  assert.equal(inputs(loadExample(source,example)),before);
});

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

test('translating an entire guided layout preserves the solver input and visible geometry',()=>{
  let baseline;
  for (const size of [200,10000,1e7,1e10]) {
    const model=initial(),d=size/2;
    model.width=model.height=size;
    model.groups[0].path=[{x:26,y:24},{x:28,y:25}];
    translate(model,d,d);
    const {model:crop}=localBoard(model,['byte0']);
    const input=boardSpec(crop,crop.groups[0]);
    baseline??=input;
    assert.equal(input,baseline);
    const view={x:-25*16,y:-18*16,zoom:1};
    view.zoom=16/frame(model,view,1094,804).s;
    const v=viewport(model,view,1094,804);
    assert.deepEqual([v.x-d,v.y-d,v.tx,v.ty],[25,17,547,402]);
    assert.ok(v.line(0,d+17,size,d+17).every(n=>Math.abs(n)<36));
    assert.equal(v.line(0,1,size,1),null);
  }
});

test('clip distant copper without dropping a crossing or moving a via',()=>{
  const box=[10,12,20,25];
  assert.deepEqual(clipLine(-1e9,-1e9,1e9,1e9,box).map(x=>Math.round(x)),[12,12,20,20]);
  assert.deepEqual(clipLine(19,14,19,14,box),[19,14,19,14]);
  assert.equal(clipLine(0,20,20,0,box),null);
  const model=initial();
  model.width=model.height=1e10;
  model.routes.remote={paths:[
    {net:'outside',points:[[1e9,5,1],[1e9,20,1]]},
    {net:'crossing',points:[[1e9,13,0],[0,13,0]]},
  ]};
  const {model:crop,dy}=localBoard(model,['byte0']);
  assert.deepEqual(crop.routes.remote.paths,[
    {net:'crossing',points:[[crop.width+1,13-dy,0],[0,13-dy,0]]},
  ]);
});

test('a remote waypoint and a U-turn survive empty-space compression',async()=>{
  const model=initial();
  const g=model.groups[0];
  model.width=model.height=10000000;
  const y=model.height-20;
  for (const path of [[{x:27,y}],[{x:22,y:29},{x:22,y},{x:32,y},{x:32,y:30}]]) {
    g.path=path;
    g.pinned=true;
    const r=await solve(model,g.key,factory);
    assert.equal(r.nets,11);
    assert.equal(r.algorithm,'compact');
    assert.ok(r.grids[0]<400000);
    assert.equal(r.guide.hits,r.guide.total);
    assert.equal(r.timing[0].matchedLengths,true);
    assert.equal(r.timing[0].lengthOK,false);
    assert.equal(conflict(model,g,r.paths),null);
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

test('Route All negotiates seven independent guides and keeps all 98 receivers',async()=>{
  const model=initial();
  const y=[27,22,13,8,18.5,16.2,14.9];
  for (const [i,g] of model.groups.entries()) {
    g.path=[{x:26,y:y[i]}];g.pinned=true;
  }
  const result=await solveAll(model,factory);
  assert.equal(result.completed,7);
  const paths=Object.values(result.routes).flatMap(r=>r.paths);
  const all=bundleGroup(model.groups);
  assert.equal(conflict(model,all,paths),null);
  const check=measure(model,all,paths);
  assert.equal(check.sinks,98);
  assert.equal(check.timing.length,5);
  assert.ok(check.timing.every(t=>t.matchedLengths && t.lengthOK && t.viaOK));
  assert.equal(result.routes.clock.algorithm,'joint');
  assert.equal(result.routes.clock.timing[0].pairOK,true);
  console.info('Independent guides',result.seconds.toFixed(2)+' s');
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
