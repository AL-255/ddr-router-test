import { bounds, occupied, snap, translate } from './board.mjs';

// Shorten empty coordinate intervals for the raster solver. No pad or
// package is scaled. Inverse mapping inserts straight runs at the cuts,
// preserving the native 45-degree angles on either side.
function compactAxis(extent,spans) {
  spans.sort((a,b)=>a[0]-b[0]);
  const cuts=[];
  let last=0,shift=0;
  for (const [l,h] of [...spans,[extent,extent]]) {
    const left=Math.max(0,Math.floor(l)),right=Math.min(extent,Math.ceil(h));
    const empty=left-last;
    if (empty>16) {
      const remove=Math.floor(empty-16);
      if (remove) {
        cuts.push({lo:last+8,hi:last+8+remove,cut:last+8-shift,remove});
        shift+=remove;
      }
    }
    last=Math.max(last,right);
  }
  const encode=n=>{
    let v=n;
    for (const {lo,hi,remove} of cuts) {
      if (n<=lo) break;
      v-=n>=hi ? remove : n-lo;
    }
    return Math.round(v*1e6)/1e6;
  };
  const undo=(path,axis)=>{
    let pts=path;
    for (let j=cuts.length-1;j>=0;j--) {
      const {cut,remove}=cuts[j];
      const move=p=>p.map((v,i)=>i===axis ? snap(v+remove) : v);
      const out=[];
      for (let i=0;i<pts.length;i++) {
        const p=pts[i],right=p[axis]>cut;
        if (i && (pts[i-1][axis]>cut)!==right) {
          const a=pts[i-1],t=(cut-a[axis])/(p[axis]-a[axis]);
          const b=[snap(a[0]+(p[0]-a[0])*t),snap(a[1]+(p[1]-a[1])*t),a[2]];
          out.push(...(right ? [b,move(b)] : [move(b),b]));
        }
        out.push(right ? move(p) : p);
      }
      pts=out.filter((p,i)=>!i || p.some((n,j)=>n!==out[i-1][j]));
    }
    return pts;
  };
  return {cuts,encode,undo,extent:snap(extent-shift)};
}

export function localBoard(source,keys,{direct=false}={}) {
  const model=structuredClone(source);
  const active=model.groups.filter(g=>keys.includes(g.key));
  const nets=new Set(active.flatMap(g=>g.nets));
  const chips=model.chips.filter(c=>c.pads.some(p=>nets.has(p[4])));
  // A guide is a preference. Its entire displayed width need not be allocated.
  const scopes=direct ? [] : active.map(g=>({...g,width:Math.min(8,g.width)}));
  const [x,y,u,v]=occupied({chips},scopes,false);
  const dx=Math.max(0,Math.floor(x-5)),dy=Math.max(0,Math.floor(y-5));
  const right=Math.min(model.width,Math.ceil(u+5)),bottom=Math.min(model.height,Math.ceil(v+5));
  model.chips=model.chips.filter(c=>{
    const [l,t,r,b]=bounds(c);
    return r>=dx-1 && b>=dy-1 && l<=right+1 && t<=bottom+1;
  });
  translate(model,-dx,-dy);
  const obstacles=model.chips.map(bounds);
  const intervals=axis=>obstacles.map(b=>[b[axis]-2,b[axis+2]+2]);
  const X=compactAxis(snap(right-dx),intervals(0));
  const Y=compactAxis(snap(bottom-dy),intervals(1));
  model.width=X.extent;
  model.height=Y.extent;
  const compressed=!!(X.cuts.length+Y.cuts.length);
  const position=p=>{p.x=X.encode(p.x);p.y=Y.encode(p.y);};
  if (compressed) {
    model.chips.forEach(position);
    for (const group of active) group.path.forEach(position);
    for (const route of Object.values(model.routes)) {
      for (const path of route.paths) for (const p of path.points) {
        p[0]=X.encode(p[0]);p[1]=Y.encode(p[1]);
      }
    }
  }
  const restore=paths=>paths.map(({net,points})=>({net,
    points:Y.undo(X.undo(points,0),1).map(([a,b,z])=>[snap(a+dx),snap(b+dy),z]),
  }));
  return {model,dx,dy,compressed,restore};
}
