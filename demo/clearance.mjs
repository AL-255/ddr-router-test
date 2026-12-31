import { pads } from './board.mjs';

export function segment(net,a,b,kind='trace',r=0) {
  const [x,y,z]=a,[u,v,t]=b;
  return {net,x,y,u,v,kind,r,layer:z===t ? z : -1,
          x0:Math.min(x,u),x1:Math.max(x,u),y0:Math.min(y,v),y1:Math.max(y,v)};
}

export function gap(a,b) {
  const cross=(s,x,y)=>(s.u-s.x)*(y-s.y)-(s.v-s.y)*(x-s.x);
  if (cross(a,b.x,b.y)*cross(a,b.u,b.v)<0 && cross(b,a.x,a.y)*cross(b,a.u,a.v)<0) return 0;
  function d(s,x,y) {
    const dx=s.u-s.x,dy=s.v-s.y,px=x-s.x,py=y-s.y;
    const t=Math.max(0,Math.min(1,(px*dx+py*dy)/(dx*dx+dy*dy||1)));
    return (px-dx*t)**2+(py-dy*t)**2;
  }
  return Math.sqrt(Math.min(d(a,b.x,b.y),d(a,b.u,b.v),d(b,a.x,a.y),d(b,a.u,a.v)));
}

export function required(a,b) {
  if (b.kind==='pad') return b.r+(a.kind==='via' ? .304 : .134);
  if (a.kind==='pad') return a.r+(b.kind==='via' ? .304 : .134);
  if (a.kind==='via' && b.kind==='via') return .5;
  if (a.kind==='via' || b.kind==='via') return Math.sqrt(.12);
  return .2;
}

// Independent geometric check across search windows. Match the native
// router's grid clearances, including the fanout region under each BGA.
export function obstacles(model,group,paths) {
  const parts=[];
  const add=(paths,fixed)=>{
    for (const {net,points} of paths) {
      for (let i=1;i<points.length;i++) {
        const a=points[i-1],b=points[i];
        const via=a[2]!==b[2];
        const seg=segment(net,a,b,via?'via':'trace');
        seg.fixed=fixed;
        parts.push(seg);
      }
    }
  };
  add(paths,false);
  for (const [key,r] of Object.entries(model.routes)) {
    if (!(group.members ?? [group.key]).includes(key)) add(r.paths,true);
  }
  for (const chip of model.chips) for (const p of pads(chip)) {
    const a=[p.x,p.y,0];
    const pad=segment(p.net,a,a,'pad',p.diameter/2);
    pad.fixed=true;
    parts.push(pad);
  }
  return parts;
}

export function conflict(model,group,paths) {
  const parts=obstacles(model,group,paths);
  parts.sort((a,b)=>a.x0-b.x0);
  for (let i=0;i<parts.length;i++) {
    const a=parts[i];
    if (!a.fixed && (a.x0<.5 || a.y0<.5 || a.x1>model.width-.5 || a.y1>model.height-.5))
      return {reason:'Board edge',a};
    for (let j=i+1;j<parts.length;j++) {
      const b=parts[j];
      if (b.x0>a.x1+.65) break;
      if ((a.fixed && b.fixed) || a.net===b.net || (a.layer!==b.layer && a.layer>=0 && b.layer>=0) ||
          a.y0>b.y1+.65 || b.y0>a.y1+.65) continue;
      const limit=required(a,b);
      if (b.x0>=a.x1+limit || a.y0>=b.y1+limit || b.y0>=a.y1+limit) continue;
      const clearance=gap(a,b);
      if (clearance+1e-6<limit) return {reason:'Clearance',a,b,clearance,limit};
    }
  }
  return null;
}
