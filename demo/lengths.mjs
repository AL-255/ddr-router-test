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
export function receiverLengths(paths,name,pins) {
  const graph=new Map();
  const add=(a,b,d)=>{
    if (!graph.has(a)) graph.set(a,[]);
    graph.get(a).push([b,d]);
  };
  for (const {net,points} of paths) {
    if (net!==name) continue;
    for (let i=1;i<points.length;i++) {
      const a=points[i-1],b=points[i],d=wireLength([a,b]);
      add(a.join(),b.join(),d);
      add(b.join(),a.join(),d);
    }
  }
  const [source,...receivers]=pins[name].map(p=>[p.x,p.y,0].join());
  const queue=[source],cost=new Map([[source,0]]);
  for (let i=0;i<queue.length;i++) {
    const a=queue[i];
    for (const [b,d] of graph.get(a) ?? []) {
      const length=cost.get(a)+d;
      if (length<(cost.get(b) ?? Infinity)-1e-8) {
        cost.set(b,length);
        queue.push(b);
      }
    }
  }
  return receivers.map(k=>cost.get(k) ?? Infinity);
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
    const a=receiverLengths(paths,pos,pins),b=receiverLengths(paths,neg,pins);
    const pairSkew=Math.max(...a.map((n,i)=>Math.abs(n-b[i])));
    const dqs=(a[0]+b[0])/2;
    const data=g.nets.filter(n=>n!==pos && n!==neg);
    const offsets=Object.fromEntries(data.map(n=>[n,lengths[n]-dqs]));
    const errors=Object.values(offsets).map(Math.abs);
    const maxSkew=Math.max(0,...errors);
    const longest=Math.max(...data.map(n=>lengths[n]),...a,...b);
    const matched=errors.filter(d=>d<=limits.dq_dqs_mm+1e-8).length;
    const pairOK=pairSkew<=limits.pair_mm+1e-8;
    const equalVias=new Set(g.nets.map(n=>viaCounts[n])).size===1;
    const viaOK=g.kind==='clock' ? equalVias :
      (!limits.equal_byte_vias || equalVias) && g.nets.every(n=>viaCounts[n]<=limits.max_byte_vias);
    const lengthOK=longest<=(g.kind==='clock' ? limits.max_acc_mm : limits.max_dq_mm);
    reports.push({key:g.key,coupledPct:coupling(paths,pos,neg),enforced:g.differential,pairSkew,pairOK,matched,total:data.length,maxSkew,
      longest,lengthOK,viaOK,offsets,matchedLengths:matched===data.length && pairOK});
  }
  return reports;
}
