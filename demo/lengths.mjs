import { pinMap } from './board.mjs';

export function wireLength(points) {
  let mm=0;
  for (let i=1;i<points.length;i++) {
    const [x,y]=points[i-1], [u,v]=points[i];
    mm+=Math.hypot(u-x,v-y);
  }
  return mm;
}

export function stats(paths) {
  const lengths={},viaCounts={};
  for (const {net,points} of paths) {
    lengths[net]=(lengths[net] ?? 0)+wireLength(points);
    viaCounts[net]=(viaCounts[net] ?? 0)+points.slice(1).filter((p,i)=>p[2]!==points[i][2]).length;
  }
  return {lengths,viaCounts};
}

// Branches are split at electrical junctions by the native writer. A clock
// comparison uses the source-to-receiver length, never the whole tree.
export function receiverPaths(paths,name,pins,trace=false) {
  const graph=new Map();
  const add=(a,b,d,via,segment)=>{
    if (!graph.has(a)) graph.set(a,[]);
    graph.get(a).push([b,d,via,segment]);
  };
  for (const {net,points} of paths) {
    if (net!==name) continue;
    for (let i=1;i<points.length;i++) {
      const a=points[i-1],b=points[i],d=wireLength([a,b]);
      const via=Number(a[2]!==b[2]);
      add(a.join(),b.join(),d,via,a);
      add(b.join(),a.join(),d,via,a);
    }
  }
  const [source,...receivers]=pins[name].map(p=>[p.x,p.y,0].join());
  const queue=[source],cost=new Map([[source,0]]),vias=new Map([[source,0]]);
  const parent=new Map();
  for (let i=0;i<queue.length;i++) {
    const a=queue[i];
    for (const [b,d,via,segment] of graph.get(a) ?? []) {
      const length=cost.get(a)+d;
      const count=vias.get(a)+via;
      const old=cost.get(b) ?? Infinity;
      if (length<old-1e-8 || (Math.abs(length-old)<1e-8 && count<vias.get(b))) {
        cost.set(b,length);
        vias.set(b,count);
        if (trace) parent.set(b,{a,segment});
        queue.push(b);
      }
    }
  }
  return receivers.map((k,i)=>{
    const path={ref:pins[name][i+1].ref,mm:cost.get(k) ?? Infinity,vias:vias.get(k) ?? Infinity};
    if (trace) {
      path.segments=new Set();
      for (let node=k;parent.has(node);node=parent.get(node).a) {
        path.segments.add(parent.get(node).segment);
      }
    }
    return path;
  });
}

export function receiverLengths(paths,name,pins) {
  return receiverPaths(paths,name,pins).map(p=>p.mm);
}

export function busPaths(model,group,paths,pins) {
  const keys=group.members ?? [group.key];
  const nets=model.groups.filter(g=>keys.includes(g.key) && g.kind==='bus').flatMap(g=>g.nets);
  if (!nets.length) return null;
  const {max_acc_vias,max_acc_mm,acc_ck_mm}=model.limits;
  const receivers=nets.flatMap(net=>receiverPaths(paths,net,pins).map(p=>({
    ...p,net,reset:model.resets.includes(net),
  })));
  const longest=Math.max(...receivers.map(p=>p.mm));
  return {receivers,longest,limit:acc_ck_mm,lengthOK:longest<=max_acc_mm,
          viaOK:receivers.every(p=>p.vias<=max_acc_vias)};
}

// Compare after combining the groups so changing or removing CK immediately
// invalidates any old command measurements in the inspector.
export function commandStats(routes,selected=Object.values(routes)) {
  const clock=routes.clock?.timing.find(t=>t.key==='clock');
  const reference=new Map(clock?.reference.map(p=>[p.ref,p.mm]));
  const buses=selected.flatMap(r=>r.bus ? [r.bus] : []);
  let matched=0,total=0,unmeasured=0,worst=null;
  for (const bus of buses) for (const path of bus.receivers) {
    if (path.reset) continue;
    if (!reference.has(path.ref)) {unmeasured++;continue;}
    const skew=Math.abs(path.mm-reference.get(path.ref));
    total++;
    if (skew<=bus.limit+1e-8) matched++;
    if (!worst || skew>worst.skew) worst={...path,skew};
  }
  return {buses,matched,total,unmeasured,worst};
}

function signalSegments(paths,name) {
  return paths.filter(p=>p.net===name).flatMap(({points})=>points.slice(1).flatMap((b,i)=>{
    const a=points[i],v=delta(b,a),length=Math.hypot(...v);
    if (a[2]!==b[2] || length<1e-6) return [];
    return [{a,b,d:v.map(n=>n/length),length}];
  }));
}
const dot=(a,b)=>a[0]*b[0]+a[1]*b[1];
const delta=(a,b)=>[a[0]-b[0],a[1]-b[1]];
const norm=d=>[-d[1],d[0]];

// Intersect the projected intervals of nearby parallel rails. A split or
// overlapping edge on the opposite rail must not count the same copper twice.
export function coupling(paths,pos,neg) {
  function covered(A,B) {
    let total=0,paired=0;
    for (const {a,d,length} of A) {
      total+=length;
      const ranges=[];
      for (const other of B) {
        if (a[2]!==other.a[2] || Math.abs(dot(d,other.d))<.999999) continue;
        const distance=Math.abs(dot(norm(d),delta(other.a,a)));
        if (distance<.235 || distance>.365) continue;
        const x=dot(d,delta(other.a,a)),y=dot(d,delta(other.b,a));
        const lo=Math.max(0,Math.min(x,y)),hi=Math.min(length,Math.max(x,y));
        if (hi>lo) ranges.push([lo,hi]);
      }
      let end=0;
      for (const [lo,hi] of ranges.sort((a,b)=>a[0]-b[0])) {
        paired+=Math.max(0,hi-Math.max(lo,end));
        end=Math.max(end,hi);
      }
    }
    return total ? 100*paired/total : 0;
  }
  const a=signalSegments(paths,pos),b=signalSegments(paths,neg);
  return Math.min(covered(a,b),covered(b,a));
}

export function checkLengths(model,group,paths) {
  const {lengths,viaCounts}=stats(paths);
  const limits=model.limits;
  const pins=pinMap(model);
  const reports=[];
  for (const g of model.groups) {
    const keys=group.members ?? [group.key];
    if (!keys.includes(g.key) || g.kind==='bus') continue;
    const pos=g.nets.find(n=>n.endsWith('_P')),neg=g.nets.find(n=>n.endsWith('_N'));
    if (!pos || !neg || !(pos in lengths) || !(neg in lengths)) continue;
    const a=receiverPaths(paths,pos,pins),b=receiverPaths(paths,neg,pins);
    const pairSkew=Math.max(...a.map((p,i)=>Math.abs(p.mm-b[i].mm)));
    const reference=a.map((p,i)=>({ref:p.ref,mm:(p.mm+b[i].mm)/2}));
    const dqs=reference[0].mm;
    const data=g.nets.filter(n=>n!==pos && n!==neg);
    const offsets=Object.fromEntries(data.map(n=>[n,lengths[n]-dqs]));
    const errors=Object.values(offsets).map(Math.abs);
    const maxSkew=Math.max(0,...errors);
    const longest=Math.max(...data.map(n=>lengths[n]),...a.concat(b).map(p=>p.mm));
    const matched=errors.filter(d=>d<=limits.dq_dqs_mm+1e-8).length;
    const pairOK=pairSkew<=limits.pair_mm+1e-8;
    const equalVias=new Set(g.nets.map(n=>viaCounts[n])).size===1;
    const viaOK=g.kind==='clock' ? a.every((p,i)=>p.vias===b[i].vias && p.vias<=limits.max_acc_vias) :
      (!limits.equal_byte_vias || equalVias) && g.nets.every(n=>viaCounts[n]<=limits.max_byte_vias);
    const lengthOK=longest<=(g.kind==='clock' ? limits.max_acc_mm : limits.max_dq_mm);
    reports.push({key:g.key,reference,coupledPct:coupling(paths,pos,neg),enforced:g.differential,pairSkew,pairOK,matched,total:data.length,maxSkew,
      longest,lengthOK,viaOK,offsets,matchedLengths:matched===data.length && pairOK});
  }
  return reports;
}
