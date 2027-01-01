import { bounds, clipLine, occupied, snap, translate } from './board.mjs';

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

// Preserve full-resolution guide turns in the fallback grid. Prioritize
// points deepest inside a collapsed interval. A freehand stroke with many
// vertices must not expand the grid to the size of the board.
function guidedAxis(extent,spans,groups,axis) {
  let map=compactAxis(extent,spans);
  if (!map.cuts.length) return map;
  const anchors=groups.flatMap(g=>g.path.map(p=>p[axis]));
  for (let i=0;i<4 && map.extent<90;i++) {
    let best,depth=-1;
    for (const n of anchors) for (const {lo,hi} of map.cuts) {
      const score=Math.min(n-lo,hi-n);
      if (score>=0 && score>depth) {best=n;depth=score;}
    }
    if (best===undefined) break;
    spans.push([best-2,best+2]);
    map=compactAxis(extent,spans);
  }
  return map;
}

// Split existing traces where the coordinate transform changes slope.
// Connecting just the transformed endpoints can move an obstacle onto
// a pad or miss a long diagonal entering the window.
function fixedPaths(routes,window,X,Y) {
  const result={};
  for (const [key,route] of Object.entries(routes)) {
    const paths=[];
    for (const {net,points} of route.paths) for (let i=1;i<points.length;i++) {
      const [a,b,z]=points[i-1],[c,d,t]=points[i];
      const part=clipLine(a,b,c,d,window);
      if (!part) continue;
      const [x,y,u,v]=part;
      const stops=new Set([0,1]);
      for (const [p,q,map] of [[x,u,X],[y,v,Y]]) {
        if (p===q) continue;
        for (const {lo,hi} of map.cuts) for (const k of [lo,hi]) {
          const f=(k-p)/(q-p);
          if (f>0 && f<1) stops.add(f);
        }
      }
      paths.push({net,points:[...stops].sort((l,r)=>l-r).map(f=>
        [X.encode(x+f*(u-x)),Y.encode(y+f*(v-y)),f===1?t:z])});
    }
    if (paths.length) result[key]={paths};
  }
  return result;
}

export function localBoard(source,keys,{direct=false}={}) {
  const model=structuredClone({...source,routes:{}});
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
  const X=guidedAxis(snap(right-dx),intervals(0),direct?[]:active,'x');
  const Y=guidedAxis(snap(bottom-dy),intervals(1),direct?[]:active,'y');
  const worldAxis=(map,offset)=>({
    cuts:map.cuts.map(({lo,hi})=>({lo:lo+offset,hi:hi+offset})),
    encode:n=>map.encode(n-offset),
  });
  const routes=Object.fromEntries(Object.entries(source.routes).filter(([k])=>!keys.includes(k)));
  model.routes=fixedPaths(routes,[dx-1,dy-1,right+1,bottom+1],worldAxis(X,dx),worldAxis(Y,dy));
  model.width=X.extent;
  model.height=Y.extent;
  const compressed=!!(X.cuts.length+Y.cuts.length);
  const position=p=>{p.x=X.encode(p.x);p.y=Y.encode(p.y);};
  if (compressed) {
    model.chips.forEach(position);
    for (const group of active) group.path.forEach(position);
  }
  const restore=paths=>paths.map(({net,points})=>({net,
    points:Y.undo(X.undo(points,0),1).map(([a,b,z])=>[snap(a+dx),snap(b+dy),z]),
  }));
  return {model,dx,dy,compressed,restore};
}
