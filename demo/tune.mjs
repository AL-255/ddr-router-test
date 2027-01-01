import { segment, gap, required, obstacles, conflict } from './clearance.mjs';
import { stats, wireLength, checkLengths } from './lengths.mjs';

const round=x=>Math.round(x*1000)/1000;
const nearby=(a,b,r)=>a.x1+r>=b.x0 && a.x0-r<=b.x1 && a.y1+r>=b.y0 && a.y0-r<=b.y1;
const same=(p,q)=>p[0]===q[0] && p[1]===q[1] && p[2]===q[2];

function clear(model,points,net,items) {
  for (let i=1;i<points.length;i++) {
    const a=segment(net,points[i-1],points[i]);
    if (a.x0<.5 || a.y0<.5 || a.x1>model.width-.5 || a.y1>model.height-.5) return false;
    for (const b of items) {
      if (b.layer>=0 && b.layer!==a.layer) continue;
      const r=required(a,b);
      if (!nearby(a,b,r)) continue;
      if (gap(a,b)<r-1e-6) return false;
    }
  }
  return true;
}

// Add an octilinear, chamfered U inside the available part of a straight.
// Entry and exit retain the old heading, so the original junctions survive.
function detour(a,b,start,end,height,bevel,side) {
  const dx=Math.sign(b[0]-a[0]),dy=Math.sign(b[1]-a[1]);
  const p=(x,y)=>[round(a[0]+dx*x-side*dy*y),round(a[1]+dy*x+side*dx*y),a[2]];
  const k=bevel;
  return [p(start,0),p(start+k,k),p(start+k,height-k),p(start+2*k,height),
          p(end-2*k,height),p(end-k,height-k),p(end-k,k),p(end,0)]
    .filter((q,i,list)=>!i || !same(list[i-1],q));
}

export function lengthen(model,group,paths,net,needed,tol,only=null,small=false) {
  let added=0;
  const choices=[];
  for (const path of paths) if (path.net===net && (!only || path===only)) {
    for (let i=1;i<path.points.length;i++) {
      const a=path.points[i-1],b=path.points[i];
      if (a[2]!==b[2]) continue;
      const len=Math.max(Math.abs(b[0]-a[0]),Math.abs(b[1]-a[1]));
      if (len>=(small ? .65 : .9)) choices.push({path,a,b,len});
    }
  }
  choices.sort((a,b)=>b.len-a.len);
  const parts=obstacles(model,group,paths);
  for (const {path,a,b,len} of choices) {
    const i=path.points.indexOf(a);
    if (i<0 || path.points[i+1]!==b) continue;
    const base=segment(net,a,b);
    const scale=a[0]!==b[0] && a[1]!==b[1] ? Math.SQRT2 : 1;
    const missing=needed-added;
    if (missing<=tol) break;
    const hits=parts.filter(p=>nearby(base,p,6) &&
      (p.net!==net || p.kind!=='pad' && !(p.x===a[0] && p.y===a[1] && p.u===b[0] && p.v===b[1])));
    const bevel=small ? .08/scale : missing<1 || len<1.5 ? .1 : .2;
    const width=small ? .46/scale : 4*bevel+(len>1.6 ? .45 : .25);
    const margin=small ? .16/scale : .2;
    const space=len-width-2*margin;
    if (space<0) continue;
    const maxAmp=Math.min(4.8/scale,(missing/scale+(8-4*Math.SQRT2)*bevel)/2);
    const count=small ? Math.min(72,Math.ceil(space/.1)) : Math.min(18,Math.ceil(space/.4));
    let best=null;
    for (let j=0;j<=count;j++) {
      const x=margin+space*(count ? ((j+Math.floor(count/2))%(count+1))/count : 0);
      for (const sign of [1,-1]) {
        const candidate=h=>detour(a,b,x,x+width,h,bevel,sign);
        let low=2*bevel,high=maxAmp;
        if (high<low || (best && best.h>=high-.005)) continue;
        if (clear(model,candidate(high),net,hits)) low=high;
        else {
          if (!clear(model,candidate(low),net,hits)) continue;
          for (let t=0;t<6;t++) {
            const mid=(low+high)/2;
            if (clear(model,candidate(mid),net,hits)) low=mid;
            else high=mid;
          }
        }
        if (!best || low>best.h) best={pts:candidate(low),h:low};
      }
      if (best && best.h>=maxAmp-.005) break;
    }
    if (!best) continue;
    const gain=wireLength(best.pts)-width*scale;
    if (gain<.025 || gain>missing+tol) continue;
    added+=gain;
    path.points.splice(i+1,0,...best.pts);
    for (let k=1;k<best.pts.length;k++) parts.push(segment(net,best.pts[k-1],best.pts[k]));
  }
  return added;
}

function tunePass(model,group,input,small) {
  const paths=structuredClone(input);
  const members=group.members ?? [group.key];
  const lanes=model.groups.filter(g=>g.kind==='byte' && members.includes(g.key));
  const {lengths}=stats(paths);
  for (const g of lanes) {
    const pair=g.nets.filter(n=>/_([PN])$/.test(n));
    if (pair.length!==2) continue;
    const data=g.nets.filter(n=>!pair.includes(n));
    const target=Math.max(...pair.map(n=>lengths[n]),Math.max(...data.map(n=>lengths[n]))-1.3);
    for (const n of g.differential ? [] : pair) {
      const deficit=target-lengths[n];
      if (deficit>.07) lengths[n]+=lengthen(model,group,paths,n,deficit,.07,null,small);
    }
    const mean=(lengths[pair[0]]+lengths[pair[1]])/2;
    for (const n of data.sort((a,b)=>lengths[a]-lengths[b])) {
      if (mean-lengths[n]>model.limits.dq_dqs_mm-.1)
        lengths[n]+=lengthen(model,group,paths,n,mean-lengths[n]-.7,.25,null,small);
    }
  }
  const before=checkLengths(model,group,input);
  const after=checkLengths(model,group,paths);
  if (after.some((t,i)=>!t.pairOK && before[i].pairOK)) return input;
  return quality(after)>quality(before) && !conflict(model,group,paths) ? paths : input;
}

const quality=timing=>timing.reduce((n,t)=>
  n+t.matched+3*Number(t.pairOK)-.02*t.maxSkew-.04*t.pairSkew,0);

export function tuneBytes(model,group,input) {
  const coarse=tunePass(model,group,input,false);
  const baseline=checkLengths(model,group,coarse);
  if (baseline.every(t=>t.matchedLengths)) return coarse;
  // Restart from the untuned geometry. A wide tooth can block the only
  // available tuning pocket on the adjacent DQ in a dense escape.
  let fine=input;
  for (let i=0;i<4;i++) {
    const next=tunePass(model,group,fine,true);
    if (next===fine) break;
    fine=next;
    if (checkLengths(model,group,fine).every(t=>t.matchedLengths)) return fine;
  }
  const result=checkLengths(model,group,fine);
  if (result.some((t,i)=>!t.pairOK && baseline[i].pairOK)) return coarse;
  return quality(result)>quality(baseline) ? fine : coarse;
}
