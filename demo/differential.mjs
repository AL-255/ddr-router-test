import { pads, guidePoints, pinMap } from './board.mjs';
import { conflict, gap, segment } from './clearance.mjs';
import { wireLength, coupling } from './lengths.mjs';
import { lengthen } from './tune.mjs';
import { spine } from './ribbon.mjs';

const shift=(p,d,t)=>[p[0]+t*d[0],p[1]+t*d[1]];
const delta=(a,b)=>[a[0]-b[0],a[1]-b[1]];
const norm=v=>[-v[1],v[0]];
const dot=(a,b)=>a[0]*b[0]+a[1]*b[1];
const mag=v=>Math.hypot(...v);
const unit=v=>v.map(n=>n/mag(v));
const round=x=>Math.round(x*1e6)/1e6;
const at=(v,z=1)=>[round(v[0]),round(v[1]),z];
const center=(a,b)=>[(a[0]+b[0])/2,(a[1]+b[1])/2];

function signalSegments(paths,name) {
  return paths.filter(p=>p.net===name).flatMap(({points})=>points.slice(1).flatMap((b,i)=>{
    const a=points[i];
    if (a[2]!==b[2] || mag(delta(a,b))<1e-6) return [];
    return [{a,b,d:unit(delta(b,a)),length:mag(delta(b,a))}];
  }));
}

function portals(p,n,sign) {
  const a=[p.x,p.y],b=[n.x,n.y],v=delta(a,b);
  const pitch=round(mag(v));
  if (pitch<.7 || pitch>1.2 || Math.abs(v[0]*v[1])>.0001) return [];
  const d=[sign*Math.sign(v[1]),-sign*Math.sign(v[0])];
  const h=pitch/2;
  return [[h,h],[h,-h],[-h,h],[-h,-h]].map(off=>{
    const vias=[shift(a,off,1),shift(b,off,1)];
    return {d,vias,c:center(...vias),pads:[a,b],flare:.35+h-.15};
  });
}

function collapse(pts) {
  const result=[];
  for (const p of pts) {
    if (result.length && mag(delta(p,result.at(-1)))<1e-6) continue;
    if (result.length>1) {
      const a=unit(delta(result.at(-1),result.at(-2))),b=unit(delta(p,result.at(-1)));
      if (dot(a,b)<-.1) return null;
      if (dot(a,b)>.99) result.pop();
    }
    result.push(p);
  }
  return result;
}

export function corners(a,b,stops,allowReturn=false) {
  const [x,y]=shift(a.c,a.d,1.35),[u,v]=shift(b.c,b.d,-1.35);
  const start=[x,y],finish=[u,v];
  const turns=(l,r)=>[[l[0],r[1]],[r[0],l[1]]];
  const choices=[];
  if (stops.length) {
    for (const first of turns(start,stops[0])) for (const last of turns(stops.at(-1),finish))
      choices.push([first,...stops,last]);
  } else {
    for (const p of turns(start,finish)) choices.push([p]);
    for (const t of [.5,.25,.75]) {
      const m=x+(u-x)*t,k=y+(v-y)*t;
      choices.push([[m,y],[m,v]],[[x,k],[u,k]]);
    }
  }
  if (allowReturn && !stops.length && dot(a.d,b.d)>0 && dot(delta(finish,start),a.d)<0) {
    for (const t of [.5,.25,.75]) {
      const m=x+(u-x)*t,k=y+(v-y)*t;
      choices.push(a.d[0] ? [start,[x,k],[u,k],finish] : [start,[m,y],[m,v],finish]);
    }
  }
  const out=[];
  for (const route of choices) {
    const path=collapse([a.c,start,...route,finish,b.c]);
    if (!path || path.length<2) continue;
    let ok=true;
    for (let i=1;i<path.length;i++) {
      const d=delta(path[i],path[i-1]);
      if (Math.abs(d[0]*d[1])>1e-6 || mag(d)<1.1) ok=false;
    }
    if (ok) out.push(path);
  }
  return out;
}

export function offsetRail(path,a,b,index,sign) {
  const offset=(index ? -1 : 1)*sign*.15;
  const points=[a.vias[index],shift(a.vias[index],a.d,a.run?.[index]??.35),shift(shift(a.c,a.d,a.flare),norm(a.d),offset)];
  for (let i=1;i<path.length-1;i++) {
    const u=unit(delta(path[i],path[i-1])),v=unit(delta(path[i+1],path[i]));
    const p=shift(shift(path[i],norm(u),offset),norm(v),offset);
    const bevel=.45-(2-Math.SQRT2)*offset*dot(norm(u),v);
    points.push(shift(p,u,-bevel),shift(p,v,bevel));
  }
  points.push(shift(shift(b.c,b.d,-b.flare),norm(b.d),offset),shift(b.vias[index],b.d,-(b.run?.[index]??.35)),b.vias[index]);
  return points.map(p=>at(p));
}

export function selfCross(paths,clearance=.09) {
  for (const net of new Set(paths.map(p=>p.net))) {
    const segments=signalSegments(paths,net);
    for (let i=0;i<segments.length;i++) {
      const {a,b}=segments[i];
      for (let j=i+1;j<segments.length;j++) {
        const u=segments[j].a,v=segments[j].b;
        if (a[2]!==u[2] || [a,b].some(p=>[u,v].some(q=>mag(delta(p,q))<1e-6))) continue;
        if (gap(segment(net,a,b),segment(net,u,v))<clearance) return true;
      }
    }
  }
  return false;
}

// At a T junction each via is offset along both axes. This gives the
// incoming pair and the two outgoing pairs room to fan out independently.
function teePort(c,vias,d,entering) {
  const run=vias.map(p=>.49+(entering ? 1 : -1)*dot(delta(p,c),d));
  return {c,vias,d,run,flare:.64};
}

function frontEscapes(board,group,names,p,n,dir) {
  const edge=Math.max(...pads(board.chips[0]).map(q=>dot(dir,[q.x,q.y])))+.05;
  const sign=Math.sign(dot(norm(dir),[p.x-n.x,p.y-n.y]));
  if (!sign) return [];
  const out=[];
  for (const port of portals(p,n,sign)) {
    const extra=Math.max(0,edge-dot(port.c,dir));
    const lead=port.vias.map(a=>shift(a,dir,extra));
    const tails=names.map((net,i)=>({
      net,points:[port.pads[i],port.vias[i],...(extra?[lead[i]]:[])].map(a=>at(a,0)),
    }));
    if (conflict(board,group,tails)) continue;
    out.push({sign,tails,port:{...port,vias:lead,c:center(...lead)}});
  }
  return out;
}

function matchHop(board,group,names,existing,rails,initial) {
  const paths=existing.concat(rails);
  let skew=initial+wireLength(rails[0].points)-wireLength(rails[1].points);
  if (Math.abs(skew)>.08) {
    const i=skew<0?0:1;
    const gain=lengthen(board,group,paths,names[i],Math.abs(skew),.035,rails[i]);
    skew+=i ? -gain : gain;
  }
  if (Math.abs(skew)>board.limits.pair_mm || selfCross(paths) || conflict(board,group,paths)) return null;
  return {paths,skew};
}

// Use a front-layer stem and two independently matched back-layer arms.
// Align the split to the memory row, including after a quarter turn.
export function clockTree(board,group,extra=[]) {
  const names=['_P','_N'].map(s=>group.nets.find(n=>n.endsWith(s)));
  const pins=pinMap(board);
  const [p,n]=names.map(k=>pins[k]);
  if (!p || !n || p.length!==3 || n.length!==3 || group.layer===1) return null;
  const c=p.map((a,i)=>center([a.x,a.y],[n[i].x,n[i].y]));
  const v=delta(c[2],c[1]);
  if (mag(v)<10 || Math.abs(v[0]*v[1])>.001) return null;
  const axis=unit(v),mid=center(c[1],c[2]);
  const dir=norm(axis).map(x=>x*Math.sign(dot(norm(axis),delta(mid,c[0]))));
  if (!mag(dir)) return null;
  if (extra.length) board={...board,routes:{...board.routes,paired:{paths:extra}}};
  const entries=frontEscapes(board,group,names,p[0],n[0],dir);
  if (!entries.length) return null;
  const {path}=guidePoints(group,pins);
  const stops=path.length<2 ? path.map(q=>[q.x,q.y]) : spine(path,.6).map(q=>[q.x/10,q.y/10]);
  for (const advance of [8.7,8,7,5,0,-4.4]) {
    const offset=stops.length ? dot(axis,delta(stops.at(-1),mid)) : 0;
    const hub=shift(shift(mid,dir,advance),axis,offset);
    for (const {port,tails,sign} of entries) {
      const side=Math.sign(dot(dir,[p[1].x-n[1].x,p[1].y-n[1].y]));
      if (!side) continue;
      const vias=[1,-1].map(s=>shift(shift(hub,dir,s*side*.3),norm(dir),s*sign*.3));
      const end=teePort(hub,vias,dir,true);
      const cross=names.map((net,i)=>({net,points:[at(vias[i],0),at(vias[i])]}));
      const lines=corners(port,end,stops);
      for (const line of lines) {
        const stem=names.map((net,i)=>({net,points:offsetRail(line,port,end,i,sign).map(q=>at(q,0))}));
        const base=matchHop(board,group,names,tails.concat(cross),stem,0);
        if (!base) continue;
        let paths=base.paths;
        for (const j of [1,2]) {
          const d=axis.map(x=>x*(j===1?-1:1));
          const begin=teePort(hub,vias,d,false);
          const pol=Math.sign(dot(norm(d),delta(vias[0],vias[1])));
          let best=null;
          for (const dest of portals(p[j],n[j],pol)) {
            if (dot(d,dest.d)<.99) continue;
            const escape=names.map((net,i)=>({net,points:[at(dest.pads[i],0),at(dest.vias[i],0),at(dest.vias[i])]}));
            for (const route of corners(begin,dest,[])) {
              const rails=names.map((net,i)=>({net,points:offsetRail(route,begin,dest,i,pol)}));
              const arm=matchHop(board,group,names,paths.concat(escape),rails,base.skew);
              if (!arm) continue;
              const length=rails.reduce((s,r)=>s+wireLength(r.points),0);
              if (!best || length<best.length) best={paths:arm.paths,length};
            }
          }
          if (!best) {paths=null;break;}
          paths=best.paths;
        }
        if (!paths) continue;
        const percent=coupling(paths,...names);
        if (percent>=board.limits.min_coupled_pct) return {paths,percent};
      }
    }
  }
  return null;
}

// Bound the number of candidate chains per receiver. Each state retains
// its accumulated skew so a local correction also matches the full path.
function chainPair(board,group,names,positive,negative,stops) {
  const ids=positive.slice(1).map((_,i)=>i+1);
  const tails=portal=>names.map((net,i)=>({
    net,points:[at(portal.pads[i],0),at(portal.vias[i],0),at(portal.vias[i])],
  }));
  let best=null;
  for (const sign of [1,-1]) {
    const choices=positive.map((p,i)=>portals(p,negative[i],sign)
      .filter(q=>!conflict(board,group,tails(q))));
    for (const order of [ids,ids.slice().reverse()]) {
      let states=choices[0].map(portal=>({portal,paths:tails(portal),skew:0,cost:0}));
      for (const [j,id] of order.entries()) {
        const next=[];
        for (const old of states) for (const portal of choices[id]) {
          const ends=[...old.paths,...tails(portal)];
          for (const line of corners(old.portal,portal,j ? [] : stops,true)) {
            const rails=names.map((net,i)=>({net,points:offsetRail(line,old.portal,portal,i,sign)}));
            let skew=old.skew+wireLength(rails[0].points)-wireLength(rails[1].points);
            const i=skew<0?0:1;
            if (Math.abs(skew)>.08) {
              const gain=lengthen(board,group,[...rails,...ends],names[i],Math.abs(skew),.035,rails[i]);
              skew+=i ? -gain : gain;
            }
            if (Math.abs(skew)>board.limits.pair_mm) continue;
            const paths=ends.concat(rails);
            if (selfCross(paths) || conflict(board,group,paths)) continue;
            const cost=old.cost+wireLength(rails[0].points)+wireLength(rails[1].points);
            next.push({portal,paths,skew,cost});
          }
        }
        if (!next.length) {states=[];break;}
        next.sort((a,b)=>a.cost-b.cost);
        states=next.filter((v,i)=>next.findIndex(u=>u.portal===v.portal)===i);
      }
      for (const {paths,cost} of states) {
        const percent=coupling(paths,...names);
        if (percent<board.limits.min_coupled_pct) continue;
        const score=cost-.1*percent;
        if (!best || score<best.score) best={paths,score,percent};
      }
    }
  }
  return best;
}

export function differentialPair(model,group,extra=[]) {
  if (group.split && group.kind==='clock') {
    const tree=clockTree(model,group,extra);
    if (tree) return {...tree,split:true};
  }
  const names=['_P','_N'].map(s=>group.nets.find(n=>n.endsWith(s)));
  if (!names.every(Boolean)) return null;
  const pins=pinMap(model);
  const positive=pins[names[0]],negative=pins[names[1]];
  const {path}=guidePoints(group,pins);
  const stops=path.length<2 ? path.map(p=>[p.x,p.y]) :
    spine(path,.6).map(p=>[p.x/10,p.y/10]);
  const orders=positive.length===3 ? [[0,1,2],[0,2,1]] : [[0,1]];
  const board=extra.length ? {...model,routes:{...model.routes,paired:{paths:extra}}} : model;
  if (positive.length>3) return chainPair(board,group,names,positive,negative,stops);
  let best=null;
  for (const sign of [1,-1]) {
    const choices=positive.map((p,i)=>portals(p,negative[i],sign));
    for (const order of orders) {
      const candidates=[[]];
      for (const i of order) {
        const prev=candidates.splice(0);
        for (const combo of prev) for (const portal of choices[i]) candidates.push([...combo,portal]);
      }
      for (const chain of candidates) {
        const tails=chain.flatMap(({pads,vias})=>names.map((net,i)=>({
          net,points:[at(pads[i],0),at(vias[i],0),at(vias[i])],
        })));
        if (conflict(board,group,tails)) continue;
        const hops=chain.slice(1).map((b,j)=>corners(chain[j],b,j===0 ? stops : []));
        if (hops.some(h=>!h.length)) continue;
        for (const first of hops[0]) for (const second of hops[1] ?? [null]) {
          const paths=tails.slice();
          let valid=true;
          for (const [j,centerline] of [first,second].filter(Boolean).entries()) {
            const rails=names.map((net,i)=>({net,points:offsetRail(centerline,chain[j],chain[j+1],i,sign)}));
            const lengths=rails.map(r=>wireLength(r.points));
            const skew=Math.abs(lengths[0]-lengths[1]);
            const shorter=lengths[0]<lengths[1]?0:1;
            if (skew>.08) {
              const extra=lengthen(board,group,[...rails,...paths],names[shorter],skew,.035,rails[shorter]);
              if (Math.abs(skew-extra)>model.limits.pair_mm/2) {valid=false;break;}
            }
            paths.push(...rails);
          }
          if (!valid || selfCross(paths) || conflict(board,group,paths)) continue;
          const percent=coupling(paths,...names);
          if (percent<model.limits.min_coupled_pct) continue;
          const score=paths.reduce((sum,p)=>sum+wireLength(p.points),0)-.1*percent;
          if (!best || score<best.score) best={paths,score,percent};
        }
      }
    }
  }
  return best;
}
