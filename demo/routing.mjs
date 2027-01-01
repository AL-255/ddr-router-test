import { bounds, bundleGroup, centers, checkpoints, clamp, corridors, distance, guidePenalty, pads, pinMap,
         project, snap } from './board.mjs';
import { planRibbon } from './ribbon.mjs';
import { localBoard } from './compact.mjs';
import { terminalRegion, terminalSpec } from './terminals.mjs';
import { conflict } from './clearance.mjs';
import { busPaths, checkLengths, stats } from './lengths.mjs';
import { tuneBank, tuneSpan } from './bank.mjs';
import { rowTree } from './row.mjs';
import { differentialPair } from './differential.mjs';
import { tuneBytes, tuneCommands } from './tune.mjs';

const grid = x => Math.round(x*10);
const pair = name => /_([PN])$/.test(name);

export { localBoard };

// Rank escape pads along the normal of the stroke. Adjacent signals then
// have different targets at each bend instead of fighting for its centre.
function lanes(group, pins, stops, pitch) {
  if (!pitch || !stops.length) return new Map();
  const normal=(a,b)=>{
    const d=Math.max(.1,distance(a,b));
    return {x:(a.y-b.y)/d,y:(b.x-a.x)/d};
  };
  const [first,...ends]=centers(group,pins);
  const last=ends.reduce((r,p)=>({x:r.x+p.x/ends.length,y:r.y+p.y/ends.length}),{x:0,y:0});
  const normals=stops.length===1 ? [normal(first,last)] :
    stops.map((_,i)=>normal(stops[Math.max(0,i-1)],stops[Math.min(i+1,stops.length-1)]));
  const dot=(p,n)=>p.x*n.x+p.y*n.y;
  const score=net=>dot(pins[net][0],normals[0])+dot(pins[net][1],normals.at(-1));
  const ordered=group.nets.slice().sort((a,b)=>score(a)-score(b));
  return new Map(ordered.map((net,i)=>{
    const offset=(i-(ordered.length-1)/2)*pitch;
    return [net,stops.map((p,j)=>({x:p.x+offset*normals[j].x,y:p.y+offset*normals[j].y}))];
  }));
}

export function boardSpec(model, group, options={}) {
  const pins = pinMap(model), boxes = corridors(group,pins);
  const stops=checkpoints(group,pins);
  const offsets=lanes(group,pins,stops,options.pitch);
  const ids = new Map(group.nets.map((name,i) => [name, i+1]));
  const lines = [
    ['board',grid(model.width)+1,grid(model.height)+1,5,2],
    ['via_caps',model.limits.max_byte_vias,model.limits.max_acc_vias-(options.reserveVias??0)],
    ['open_r2',model.action.open_r2],
  ];
  for (const chip of model.chips) {
    lines.push(['neck', ...bounds(chip).map(grid)]);
    for (const p of pads(chip)) {
      lines.push(['fixed',0,ids.get(p.net) ?? -1,p.x,p.y,p.x,p.y,p.diameter/2]);
    }
  }
  for (const [key,r] of Object.entries(model.routes)) {
    if (key === group.key || group.members?.includes(key)) continue;
    for (const {points} of r.paths) {
      for (let i=1; i<points.length; ++i) {
        const [x,y,z] = points[i-1], [u,v,t] = points[i];
        lines.push(['fixed',z===t ? z : -1,-1,x,y,u,v,z===t ? 0.07 : 0.2]);
      }
    }
  }
  for (const [name,id] of ids) {
    const hub=options.hubs?.get(name);
    const endpoints = hub ? [pins[name][0],hub] : pins[name];
    const data=group.byteNets ? group.byteNets.includes(name) : group.kind==='byte';
    lines.push(['net',id,name,+pair(name),+data,endpoints.length,
      ...endpoints.flatMap(p => [grid(p.x),grid(p.y),0])]);
    lines.push(['receivers',id,endpoints.length-1]);
    if (stops.length && !options.soft) {
      const gates=offsets.get(name) ?? stops;
      lines.push(['guide_path',id,grid(options.radius ?? group.width/2),group.layer,gates.length,
        ...gates.flatMap(p=>[grid(clamp(p.x,.5,model.width-.5)),grid(clamp(p.y,.5,model.height-.5))])]);
    }
    if (options.batch && !options.soft) {
      const individual=options.batch.find(g=>g.nets.includes(name));
      if (individual.path.length>1) {
        const gates=checkpoints(individual,pins);
        lines.push(['guide_path',id,grid(individual.width/2),individual.layer,gates.length,
          ...gates.flatMap(p=>[grid(p.x),grid(p.y)])]);
      }
    }
    if ((!group.path.length || options.soft) && endpoints.length>2) {
      const [,a,b]=endpoints;
      lines.push(['hub',name,grid((a.x+b.x)/2),grid((a.y+b.y)/2),0]);
    }
    if (group.layer>=0 && !boxes.length) {
      lines.push(['corridor',name,0,0,grid(model.width),grid(model.height),group.layer,12]);
    }
    for (const box of boxes) {
      lines.push(['corridor',name,...box.map(grid),group.layer,guidePenalty(group)]);
    }
  }
  for (const g of options.batch ?? []) {
    const boxes=corridors(g,pins);
    for (const n of g.nets) {
      for (const box of boxes) lines.push(['corridor',n,...box.map(grid),g.layer,options.penalty]);
    }
  }
  for (const {net,points} of options.fixed ?? []) {
    const hub=options.hubs?.get(net);
    for (let i=1;i<points.length;i++) {
      const [x,y,z]=points[i-1],[u,v,t]=points[i];
      const own=hub && hub.x===x && hub.y===y && z!==t;
      lines.push(['fixed',z===t?z:-1,own?ids.get(net):-1,x,y,u,v,z===t?.07:.2]);
    }
  }
  return lines.map(row => row.join(' ')).join('\n')+'\n';
}

function parseRoutes(text,dx,dy) {
  if (!text.trim()) return [];
  return text.trim().split('\n').map(row => {
    const [net,...values] = row.trim().split(/\s+/);
    if (values.length % 3 || values.length < 6) throw Error('Incomplete route');
    const points = [];
    for (let i=0; i<values.length; i+=3) {
      points.push([snap(Number(values[i])/10+dx),snap(Number(values[i+1])/10+dy),Number(values[i+2])]);
    }
    return {net,points};
  });
}

// Verify the compressed branches reach every IC pad before displaying copper.
export function measure(model, group, paths) {
  const pins = pinMap(model), lengths = {}, layerLength = [0,0];
  let vias = 0, length = 0, hits = 0, connected = 0;
  for (const net of group.nets) {
    const graph = new Map();
    const link = (a,b) => {
      if (!graph.has(a)) graph.set(a,new Set());
      graph.get(a).add(b);
    };
    lengths[net] = 0;
    for (const path of paths.filter(p => p.net === net)) {
      for (let i=1; i<path.points.length; ++i) {
        const a = path.points[i-1], b = path.points[i];
        link(a.join(),b.join());
        link(b.join(),a.join());
        if (a[2] !== b[2]) { ++vias; continue; }
        const mm = Math.hypot(a[0]-b[0],a[1]-b[1]);
        length += mm;
        lengths[net] += mm;
        layerLength[a[2]] += mm;
      }
    }
    const endpoints = pins[net].map(p => [p.x,p.y,0].join());
    const reached = new Set([endpoints[0]]);
    for (const key of reached) for (const target of graph.get(key) ?? []) reached.add(target);
    hits += endpoints.slice(1).filter(p => reached.has(p)).length;
    if (endpoints.every(p => reached.has(p))) ++connected;
    lengths[net] = Math.round(lengths[net]*10000)/10000;
  }
  return {nets:connected, sinks:hits, length:snap(length), vias, layerLength:layerLength.map(snap),
          lengths,bus:connected===group.nets.length ? busPaths(model,group,paths,pins) : null,
          timing:connected===group.nets.length ? checkLengths(model,group,paths) : []};
}

// Measure the closest approach to each drawn checkpoint on each net.
// This is independent of any widening used during routing.
export function guideStats(model,group,paths) {
  const stops=checkpoints(group,pinMap(model));
  if (!stops.length) return null;
  let worst=0, hits=0;
  const perNet={};
  for (const name of group.nets) {
    const segments=paths.filter(p=>p.net===name).flatMap(p=>{
      const pts=p.points.map(([x,y])=>({x,y}));
      return pts.slice(1).map((b,i)=>[pts[i],b]);
    });
    let error=0;
    for (const p of stops) {
      let best=Infinity;
      for (const [a,b] of segments) best=Math.min(best,distance(p,project(p,a,b)));
      if (best<=group.width/2+1e-6) hits++;
      error=Math.max(error,best);
    }
    worst=Math.max(worst,error);
    perNet[name]=snap(error);
  }
  return {checkpoints:stops.length,hits,total:stops.length*group.nets.length,
    maxOffset:snap(worst),perNet};
}

function attempts(group) {
  const count=group.nets.length;
  if (!group.path.length) return [{}, {seed:7,flex:true}];
  const minWidth=Math.ceil((.26*(count-1)+.4)*10)/10;
  const width=Math.max(group.width,minWidth);
  const options=[];
  if (count>2 && group.width<=minWidth+.3) {
    options.push({width,pitch:.26,radius:.6,iters:32});
  }
  options.push({width,iters:24});
  if (!options[0].pitch && count>2) {
    options.push({width,pitch:.26,radius:.6,iters:32});
  }
  options.push({width:Math.max(width+1.5,4.5),iters:32});
  options.push({width:Math.max(width+2.5,5.5),seed:13,flex:true,iters:25});
  options.push({width,soft:true,flex:true,iters:32});
  options.push({direct:true,flex:true});
  return options;
}

export async function runNative(model,group,options,factory,dx=0,dy=0) {
  const a=model.action;
  let last='';
  const wasm=await factory({printErr(line) {last=line;}});
  const input=options.input ?? boardSpec(model,group,options);
  wasm.FS.writeFile('input.txt',input);
  const args=['--board','input.txt','--out','out.txt','--mode','t_topology',
    '--seed',options.seed ?? a.native_seed,'--spread',a.spread_cost,'--via-cost',a.via_cost,
    '--distance-weight-pct',options.weightPct ?? (group.path.length ? 165 : 0),
    '--ortho-bias',a.ortho_layer_bias,'--style','compact','--iters',options.iters ?? 42,'--clean-passes',2,
    '--exact-data-vias',options.exact ?? (group.kind==='byte' && !options.flex ? a.exact_data_vias : 0)];
  const status=wasm.callMain(args.map(String));
  if (status>1) throw Error(last || 'Router failed');
  if (status!==0) return null;
  return parseRoutes(wasm.FS.readFile('out.txt',{encoding:'utf8'}),dx,dy);
}

// A fixed middle section separates two independent windows. Conflict
// negotiation never needs a grid covering the empty area inside the stroke.
export async function routeLocal(model,group,factory,progress=()=>{},debug=()=>{}) {
  const pins=pinMap(model);
  if (group.path.length<2 || group.nets.some(n=>pins[n].length!==2)) return null;
  const length=group.path.reduce((n,p,i)=>i ? n+distance(p,group.path[i-1]) : 0,0);
  const long=length>90;
  const configs=long ? [
    {gap:60,spacing:32,flare:5,weight:.5}, {gap:55,spacing:30,flare:5,flip:1}, {gap:55,spacing:35,flare:4},
  ] : [
    {gap:50,flare:5,reach:46}, {gap:50,flare:5}, {gap:48,spacing:30,flare:5}, {gap:40,flare:4}, {gap:26,flare:3},
  ];
  for (const config of configs) {
    const ribbon=planRibbon(model,group,config);
    if (!ribbon) continue;
    const {tracks}=ribbon;
    const middle=Array.from(tracks,([net,{layer,points}])=>({
      net,points:points.map(p=>[p.x/10,p.y/10,layer]),
    }));
    const problem=conflict(model,group,middle);
    if (problem) {debug(problem);continue;}
    const regions=[0,1].map(side=>terminalRegion(model,group,tracks,side));
    const [a,b]=regions;
    if (a.right>b.left && b.right>a.left && a.bottom>b.top && b.bottom>a.top) continue;
    const paths=middle.slice();
    const grids=[];
    let success=true;
    for (const [i,region] of regions.entries()) {
      const {left,top,right,bottom}=region;
      const cells=(grid(right-left)+1)*(grid(bottom-top)+1);
      if (cells>600000) {success=false;break;}
      const firstCounts=i ? stats(paths).viaCounts : null;
      const input=terminalSpec(model,group,tracks,region);
      grids.push(cells);
      progress((region===b?'Receiver escapes':'Controller escapes')+' · '+group.nets.length+' nets');
      let ends=null;
      if (firstCounts && group.kind==='byte') {
        const budget=Object.fromEntries(group.nets.map(n=>[n,model.action.exact_data_vias-firstCounts[n]]));
        const balanced=terminalSpec(model,group,tracks,region,{budget});
        for (const [seed,weightPct] of [[7,155],[13,190],[1,130]]) {
          ends=await runNative(model,group,{input:balanced,exact:0,iters:85,seed,weightPct},factory,left,top);
          if (ends) break;
        }
      }
      for (const [seed,weightPct] of [[7,155],[1,185],[13,135]]) {
        if (ends) break;
        ends=await runNative(model,group,{input,exact:0,iters:55,seed,weightPct},factory,left,top);
        if (ends) break;
      }
      if (!ends) {success=false;break;}
      paths.push(...ends);
    }
    if (!success) continue;
    const error=conflict(model,group,paths);
    if (error) {debug(error);continue;}
    progress('Matching byte lengths');
    const bank=tuneBank(model,group,paths);
    const matched=tuneBytes(model,group,bank);
    const measures=measure(model,group,matched);
    if (measures.nets!==group.nets.length) continue;
    const guide=guideStats(model,group,matched);
    const notes=[];
    if (guide.hits<guide.total) notes.push((100*guide.hits/guide.total).toFixed(1)+'% of checkpoints in guide');
    if (group.nets.some(n=>measures.lengths[n]>model.limits.max_dq_mm)) notes.push('DQ length limit exceeded');
    return {ok:true,paths:matched,...measures,guide,grids,algorithm:'local',tries:1,adjustment:notes.join(' · ')};
  }
  return null;
}

export async function solve(source,key,factory,progress=()=>{}) {
  const keys=Array.isArray(key) ? key : [key];
  const members=source.groups.filter(g=>keys.includes(g.key));
  const enforced=members.filter(g=>g.differential && g.kind!=='bus');
  if (!enforced.length) return solveCore(source,keys,factory,progress);
  const started=performance.now();
  const group=bundleGroup(members);
  const work=structuredClone(source);
  for (const k of keys) delete work.routes[k];
  const paired=[];
  const notes=[];
  for (const g of enforced) {
    progress('Routing differential pair · '+g.name);
    let pair=differentialPair(work,g,paired);
    if (!pair && g.path.length) {
      pair=differentialPair(work,{...g,path:[]},paired);
      if (pair) notes.push(g.name+' pair bypassed guide');
    }
    if (!pair) return {ok:false,paths:[],message:'No clear differential pair · '+g.name};
    if (g.split && !pair.split) notes.push('Clock routed as a chain');
    paired.push(...pair.paths);
  }
  const reserved=new Set(paired.map(p=>p.net));
  work.routes.paired={paths:paired};
  for (const g of work.groups) g.nets=g.nets.filter(n=>!reserved.has(n));
  const remaining=work.groups.filter(g=>keys.includes(g.key) && g.nets.length).map(g=>g.key);
  const other=remaining.length ? await solveCore(work,remaining,factory,progress) : {ok:true,paths:[],tries:1};
  if (!other.ok) return other;
  const paths=[...other.paths,...paired];
  if (conflict(source,group,paths)) return {ok:false,paths:[],message:'Pair clearance conflict'};
  const tuned=tuneCommands(source,group,tuneBytes(source,group,paths));
  const metrics=measure(source,group,tuned);
  const ok=metrics.nets===group.nets.length && metrics.timing.every(t=>!t.enforced ||
    (t.pairOK && t.coupledPct>=source.limits.min_coupled_pct));
  if (!ok) return {ok:false,paths:[],message:'Differential check failed'};
  if (other.adjustment) notes.push(other.adjustment);
  return {...other,...metrics,paths:tuned,algorithm:'coupled',adjustment:notes.join(' · '),
    guide:guideStats(source,group,tuned),seconds:(performance.now()-started)/1000};
}

async function solveCore(source,key,factory,progress=()=>{}) {
  const started=performance.now();
  const keys=Array.isArray(key) ? key : [key];
  const members=model=>model.groups.filter(g=>keys.includes(g.key));
  if (!keys.length || members(source).length!==keys.length) throw Error('Unknown group');
  const original=bundleGroup(members(source));
  if (original.path.length>1 && original.nets.length>=12) {
    const routed=await routeLocal(source,original,factory,progress);
    if (routed) return {...routed,seconds:(performance.now()-started)/1000};
  }
  const {model,restore,compressed}=localBoard(source,keys);
  const local=bundleGroup(members(model));
  let tries=0;
  for (const option of attempts(local)) {
    const g={...local,width:option.width ?? local.width};
    if (option.direct) {g.path=[];g.layer=-1;}
    ++tries;
    const phase=option.direct?'Finding a clear path':option.soft?'Relaxing checkpoints':
      g.width>local.width?'Trying '+g.width.toFixed(1)+' mm':'Routing';
    progress(phase+' · '+g.name);
    const raw=await runNative(model,g,option,factory);
    if (!raw) continue;
    let paths=restore(raw);
    if (conflict(source,original,paths)) continue;
    if (original.kind==='byte') {
      paths=tuneBytes(source,original,paths);
      if (compressed && checkLengths(source,original,paths).some(t=>!t.matchedLengths)) {
        const guide=guideStats(source,original,paths);
        paths=tuneSpan(source,original,paths,candidate=>
          checkLengths(source,original,candidate).every(t=>t.matchedLengths) &&
          (!guide || guideStats(source,original,candidate).hits>=guide.hits));
      }
    }
    paths=tuneCommands(source,original,paths);
    const metrics=measure(source,original,paths);
    if (metrics.nets!==original.nets.length) continue;
    const guide=guideStats(source,original,paths);
    const notes=[];
    if (option.direct) notes.push('Guide bypassed');
    else if (option.soft) notes.push('Guide partially followed');
    else if (guide) {
      if (g.width>original.width+.01) notes.push('Guide widened to '+g.width.toFixed(1)+' mm');
      if (guide.hits<guide.total) notes.push((100*guide.hits/guide.total).toFixed(1)+'% of checkpoints in guide');
    }
    if (option.flex && g.kind==='byte' && metrics.vias!==g.nets.length*model.action.exact_data_vias)
      notes.push('Unequal via budget');
    return {ok:true,paths,...metrics,guide,tries,grids:[(grid(model.width)+1)*(grid(model.height)+1)],
            algorithm:compressed?'compact':'grid',adjustment:notes.join(' · '),
            seconds:(performance.now()-started)/1000};
  }
  return {ok:false,paths:[],tries,seconds:(performance.now()-started)/1000,
          message:'No clear path around existing copper'};
}

function finishJoint(source,groups,paths,progress,started,notes,tries,algorithm='joint') {
  const keys=groups.map(g=>g.key);
  const group=bundleGroup(groups);
  if (conflict(source,group,paths)) return null;
  progress('Checking all signal groups');
  paths=tuneCommands(source,group,tuneBytes(source,group,paths));
  if (conflict(source,group,paths)) return null;
  const results={};
  for (const g of groups) {
    const part=paths.filter(p=>g.nets.includes(p.net));
    const metrics=measure(source,g,part);
    if (metrics.nets!==g.nets.length || metrics.timing.some(t=>t.enforced &&
      (!t.pairOK || t.coupledPct<source.limits.min_coupled_pct))) return null;
    const guide=guideStats(source,g,part);
    const adjustment=[notes.get(g.key),guide && guide.hits<guide.total ?
      (100*guide.hits/guide.total).toFixed(1)+'% of checkpoints in guide' : ''].filter(Boolean).join(' · ');
    results[g.key]={...metrics,ok:true,paths:part,guide,adjustment,
      members:keys,algorithm,tries,seconds:(performance.now()-started)/1000};
  }
  return results;
}

// A regular row uses a shared trunk on B.Cu. Reserve only the junction
// vias for the feeder nets and subtract the two fixed transitions from the
// source-to-receiver budget. Fixed sub-grid chamfers must survive translation.
async function solveRow(source,groups,factory,progress,started) {
  const keys=groups.map(g=>g.key);
  const {model,restore,dx,dy,compressed}=localBoard(source,keys);
  if (compressed) return null;
  const active=model.groups.filter(g=>keys.includes(g.key));
  progress('Planning shared memory tracks');
  const tree=await rowTree(model,active,factory);
  if (!tree) return null;
  const feeders=active.filter(g=>g.kind!=='clock');
  const combined={...bundleGroup(feeders),path:[],layer:-1};
  const batch=[];
  for (const id of new Set(feeders.map(g=>g.shared || g.key))) {
    batch.push(bundleGroup(feeders.filter(g=>(g.shared || g.key)===id)));
  }
  progress('Routing controller escapes and data');
  const raw=await runNative(model,combined,{...tree,batch,penalty:4,weightPct:165,iters:44},factory);
  if (!raw) return null;
  const add=(n,d)=>Math.round((n+d)*1e6)/1e6;
  const fixed=tree.fixed.map(({net,points})=>({net,
    points:points.map(([x,y,z])=>[add(x,dx),add(y,dy),z]),
  }));
  return finishJoint(source,groups,fixed.concat(restore(raw)),progress,started,new Map(),1,'row');
}

// Different guides compete for the same escape channels. Negotiate their
// copper together and keep the per-net corridor costs separate. Explicit
// bends remain ordered checkpoints in a multi-guide search.
async function solveJoint(source,bundles,factory,progress) {
  const started=performance.now();
  const groups=[...bundles.values()].flat();
  const keys=groups.map(g=>g.key);
  const group=bundleGroup(groups);
  if (groups.some(g=>g.kind==='clock' && g.refs.length>=4) && groups.some(g=>g.kind==='bus')) {
    const row=await solveRow(source,groups,factory,progress,started);
    if (row) return row;
  }
  const work=structuredClone(source);
  const fixed=[];
  const notes=new Map();
  for (const key of keys) delete work.routes[key];
  for (const g of groups.filter(g=>g.differential)) {
    const pair=differentialPair(work,g,fixed);
    if (!pair) return null;
    if (g.split && !pair.split) notes.set(g.key,'Clock routed as a chain');
    fixed.push(...pair.paths);
  }
  const used=new Set(fixed.map(p=>p.net));
  if (fixed.length) work.routes.paired={paths:fixed};
  const {model,restore}=localBoard(work,keys);
  const batch=[];
  for (const list of bundles.values()) {
    const subset=list.map(g=>model.groups.find(x=>x.key===g.key));
    const guide=bundleGroup(subset);
    const nets=guide.nets.filter(n=>!used.has(n));
    if (nets.length) batch.push({...guide,nets});
  }
  const combined={...group,path:[],layer:-1,nets:group.nets.filter(n=>!used.has(n))};
  const settings=[{weightPct:165,penalty:4,iters:52},{weightPct:145,penalty:3,iters:52,seed:7,exact:0}];
  for (const [i,option] of settings.entries()) {
    progress('Routing '+groups.length+' groups together');
    let paths=fixed;
    if (combined.nets.length) {
      const raw=await runNative(model,combined,{...option,batch,soft:!!i},factory);
      if (!raw) continue;
      paths=paths.concat(restore(raw));
    }
    const results=finishJoint(source,groups,paths,progress,started,notes,i+1);
    if (results) return results;
  }
  return null;
}

export async function solveAll(source,factory,progress=()=>{},keys=null) {
  const started=performance.now();
  const model=structuredClone(source);
  const selected=model.groups.filter(g=>keys ? keys.includes(g.key) : g.path.length);
  const bundles=new Map();
  for (const g of selected) {
    const id=g.shared || g.key;
    if (!bundles.has(id)) bundles.set(id,[]);
    bundles.get(id).push(g);
  }
  if (bundles.size>1) {
    const joint=await solveJoint(model,bundles,factory,progress);
    if (joint) {
      Object.assign(model.routes,joint);
      return {routes:model.routes,completed:selected.length,total:selected.length,failed:[],
              seconds:(performance.now()-started)/1000};
    }
  }
  const failed=[];
  let i=0;
  for (const groups of bundles.values()) {
    ++i;
    const members=groups.map(g=>g.key);
    const result=await solve(model,members,factory,msg=>progress(i+' / '+bundles.size+' · '+msg));
    if (!result.ok) {
      failed.push(...groups.map(g=>g.name));
      continue;
    }
    for (const g of groups) {
      const paths=result.paths.filter(p=>g.nets.includes(p.net));
      model.routes[g.key]={...result,paths,...measure(model,g,paths),guide:guideStats(model,g,paths),members};
    }
  }
  return {routes:model.routes,completed:selected.length-failed.length,total:selected.length,failed,
          seconds:(performance.now()-started)/1000};
}
