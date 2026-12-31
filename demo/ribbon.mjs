import { bounds, guidePoints, pinMap, simplify } from './board.mjs';

const grid=v=>Math.round(v*10);
const dot=(p,d)=>p.x*d.x+p.y*d.y;
const normal=d=>({x:-d.y,y:d.x});
const step=(p,d,r)=>({x:p.x+d.x*r,y:p.y+d.y*r});
const diff=(a,b)=>({x:a.x-b.x,y:a.y-b.y});
const axis=(a,b)=>{
  const d=diff(b,a);
  return Math.abs(d.x)>Math.abs(d.y) ? {x:Math.sign(d.x),y:0} : {x:0,y:Math.sign(d.y)};
};
const point=(x,y)=>({x,y});

// Fit the principal runs of a freehand stroke. Opposite successive directions
// need a transverse run at the turning point, even on a rounded hairpin.
export function spine(path,tolerance) {
  const simple=simplify(path,tolerance);
  const runs=[];
  for (let i=1;i<simple.length;i++) {
    const a=simple[i-1],b=simple[i],d=axis(a,b);
    if (!d.x && !d.y) continue;
    const last=runs.at(-1);
    if (last && dot(last.d,d)>0) {last.b=b;continue;}
    if (last && dot(last.d,d)<0) {
      const n=normal(d);
      const turn=dot(diff(b,last.a),n)>=0 ? n : step(point(0,0),n,-1);
      runs.push({a,b:a,d:turn});
    }
    runs.push({a,b,d});
  }
  for (const r of runs) {
    r.anchor=point(grid((r.a.x+r.b.x)/2),grid((r.a.y+r.b.y)/2));
  }
  const corners=[];
  for (let i=1;i<runs.length;i++) {
    const a=runs[i-1],b=runs[i];
    corners.push(a.d.x ? point(b.anchor.x,a.anchor.y) : point(a.anchor.x,b.anchor.y));
  }
  if (!runs.length) return [];
  const {a,d,anchor}=runs[0],end=runs.at(-1);
  const start=d.x ? point(grid(a.x),anchor.y) : point(anchor.x,grid(a.y));
  const finish=end.d.x ? point(grid(end.b.x),end.anchor.y) : point(end.anchor.x,grid(end.b.y));
  return [start,...corners,finish];
}

function trim(points,model,gap) {
  for (let side=0;side<2;side++) {
    const a=points[0],b=points[1],d=axis(a,b);
    for (const c of model.chips) {
      const [x,y,u,v]=bounds(c).map(grid);
      const corners=[point(x,y),point(u,v)];
      const to=corners.map(p=>dot(diff(p,a),d));
      const across=corners.map(p=>dot(diff(p,a),normal(d)));
      if (Math.min(...across)>gap || Math.max(...across)<-gap || Math.min(...to)>0) continue;
      const advance=Math.max(...to)+gap;
      if (advance>0) points[0]=step(a,d,advance);
    }
    if (dot(diff(b,points[0]),d)<2) return false;
    points.reverse();
  }
  return true;
}

// Make room for the tuning region between two opposing turns, keeping the
// endpoints and headings at the chip escape windows unchanged.
function widen(points,model,group,reach) {
  const rows=Math.ceil(group.nets.length/2);
  const target=Math.round(rows*4.1);
  const reserve=Math.ceil(rows*1.25)+6;
  const edge=reserve+5;
  const amount=Math.min(reach,Math.floor(group.width*2.6));
  const limits=[grid(model.width)-edge,grid(model.height)-edge];
  for (let i=1;i<points.length-2;i++) {
    const [a,b,c,d]=points.slice(i-1,i+3),u=axis(a,b),v=axis(c,d);
    if (dot(u,v)!==-1) continue;
    const upper=u.x ? limits[0] : limits[1];
    const p=u.x ? b.x : b.y;
    const m=Math.max(0,Math.min(amount,u.x+u.y>0 ? upper-p : p-edge));
    points[i]=step(b,u,m);
    points[i+1]=step(c,u,m);
  }
  for (let i=1;i<points.length-2;i++) {
    const [a,b,c,d]=points.slice(i-1,i+3),u=axis(a,b),v=axis(c,d);
    if (dot(u,v)!==-1) continue;
    const dir=axis(b,c);
    let need=target-dot(diff(c,b),dir);
    if (need<=0) continue;
    const spaceLeft=i>=2 ? dot(diff(a,points[i-2]),dir)-reserve : 0;
    const spaceRight=i+3<points.length ? dot(diff(points[i+3],d),dir)-reserve : 0;
    const left=Math.max(0,Math.min(need/2|0,amount,spaceLeft));
    const right=Math.max(0,Math.min(need-left,amount,spaceRight));
    for (const k of [i-1,i]) points[k]=step(points[k],dir,-left);
    for (const k of [i+1,i+2]) points[k]=step(points[k],dir,right);
  }
}

// Offset both incident axes at each corner. Chamfering the resulting
// intersection by an offset-dependent amount keeps the diagonals apart.
function rail(points,offset,half) {
  const dirs=points.slice(1).map((b,i)=>axis(points[i],b));
  const out=[step(points[0],normal(dirs[0]),offset)];
  for (let i=1;i<points.length-1;i++) {
    const u=dirs[i-1],v=dirs[i];
    const p=step(step(points[i],normal(u),offset),normal(v),offset);
    const turn=dot(normal(u),v);
    if (!turn) return null;
    const bevel=Math.max(1,Math.round(.586*(half+2-turn*offset)));
    const first=step(p,u,-bevel),second=step(p,v,bevel);
    if (dot(diff(first,out.at(-1)),u)<0) return null;
    out.push(first,second);
  }
  const last=step(points.at(-1),normal(dirs.at(-1)),offset);
  if (dot(diff(last,out.at(-1)),dirs.at(-1))<0) return null;
  out.push(last);
  return out;
}

const directions=[point(1,0),point(1,1),point(0,1),point(-1,1),point(-1,0),point(-1,-1),point(0,-1),point(1,-1)];
const direction=(a,b)=>(Math.round(Math.atan2(b.y-a.y,b.x-a.x)*4/Math.PI)+8)%8;
const span=(a,b)=>Math.max(Math.abs(a.x-b.x),Math.abs(a.y-b.y));

// Follow long oblique runs on an octilinear lattice. Each segment is long
// enough to accommodate both adjacent offset-line intersections.
function follow(path,points,spacing) {
  const start=points[0],end=points.at(-1);
  let h=direction(start,points[1]);
  const target=direction(points.at(-2),end);
  const stops=path.map(p=>point(grid(p.x),grid(p.y)));
  const out=[start];
  const runLength=stops.slice(1).reduce((n,p,i)=>n+span(p,stops[i]),0);
  spacing=Math.max(spacing,Math.ceil(runLength/600));
  let p=step(start,directions[h],spacing),cursor=1;
  while (cursor<stops.length && dot(diff(stops[cursor],p),directions[h])<0) cursor++;
  out.push(p);
  for(let i=0;i<runLength/spacing+12;i++) {
    if (cursor>=stops.length || (cursor>stops.length/2 && span(p,end)<spacing*1.7)) break;
    while (cursor<stops.length-1 && span(stops[cursor],p)<spacing) cursor++;
    const a=stops[cursor-1],b=stops[cursor];
    let lo=0,hi=1;
    for (let j=0;j<9;j++) {
      const t=(lo+hi)/2;
      if (span(step(a,diff(b,a),t),p)<spacing) lo=t;
      else hi=t;
    }
    const q=step(a,diff(b,a),hi);
    if (cursor>stops.length/2 && dot(diff(q,end),directions[target])>0) break;
    const turn=(direction(p,q)-h+12)%8-4;
    if (Math.abs(turn)>=3) {
      if (++cursor>=stops.length) break;
      continue;
    }
    const next=(h+Math.sign(turn)+8)%8;
    if (next===h) out.pop();
    h=next;
    p=step(p,directions[h],spacing);
    out.push(p);
  }
  const endDir=directions[target];
  if (dot(directions[h],endDir)<1 || span(p,end)>2*spacing) return null;
  if (h===target) out.pop();
  const stepLeft=Math.max(spacing,dot(diff(end,p),endDir));
  out.push(step(p,endDir,stepLeft));
  return out;
}

function diagonalRail(points,offset,index,pitch) {
  const dirs=points.slice(1).map((b,i)=>directions[direction(points[i],b)]);
  const out=[step(points[0],normal(dirs[0]),offset)];
  const intercept=d=>d.x && d.y ? Math.round(index*pitch*Math.SQRT2) : offset;
  for(let i=1;i<points.length-1;i++) {
    const n=normal(dirs[i-1]),m=normal(dirs[i]);
    const det=n.x*m.y-m.x*n.y;
    if (Math.abs(det)!==1) return null;
    const u=intercept(dirs[i-1]),v=intercept(dirs[i]);
    const p={x:points[i].x+(u*m.y-v*n.y)/det,y:points[i].y+(v*n.x-u*m.x)/det};
    if (dot(diff(p,out.at(-1)),dirs[i-1])<0) return null;
    out.push(p);
  }
  out.push(step(points.at(-1),normal(dirs.at(-1)),offset));
  return out;
}

function fan(points,offset,index,span,spacing) {
  const end=points[0],d=axis(points[1],end);
  const delta=Math.round(index*spacing)-offset;
  const start=Math.round(span-Math.abs(index));
  const bend=step(end,d,start);
  const flare=step(step(bend,d,Math.abs(delta)),normal(d),-Math.sign(index)*Math.abs(delta));
  return [flare,bend,...points].filter((p,i,list)=>!i || p.x!==list[i-1].x || p.y!==list[i-1].y);
}

export function planRibbon(model,group,{pitch=2.5,tolerance=1.7,gap=50,flip=0,weight=1,split=true,flare=0,spacing=0,reach=0}={}) {
  const pins=pinMap(model);
  const {path}=guidePoints(group,pins);
  if (path.length<2) return null;
  let points=spine(path,tolerance);
  if (points.length<2 || !trim(points,model,gap)) return null;
  if (reach) widen(points,model,group,reach);
  if (spacing) {
    points=follow(path,points,spacing);
    if (!points) return null;
  }
  const entry=normal(axis(points[0],points[1])),exit=normal(axis(points.at(-2),points.at(-1)));
  const rank=name=>dot(pins[name][0],entry)+weight*dot(pins[name][1],exit);
  const names=group.nets.slice().sort((a,b)=>rank(a)-rank(b));
  const tracks=new Map();
  const layerCount=split ? 2 : 1;
  for (let i=0;i<layerCount;i++) {
    const layer=split ? (i+flip)%2 : group.layer<0 ? 1 : group.layer;
    const members=names.filter((_,j)=>j%layerCount===i);
    const half=(members.length-1)*pitch/2;
    for (const [j,net] of members.entries()) {
      const offset=Math.round(j*pitch-half);
      let pts=spacing ? diagonalRail(points,offset,j-(members.length-1)/2,pitch) : rail(points,offset,half);
      if (pts && flare) {
        const span=(members.length-1)/2;
        pts=fan(pts,offset,j-span,span,flare);
        pts=fan(pts.reverse(),-offset,span-j,span,flare).reverse();
      }
      if (!pts || pts.some(p=>p.x<5 || p.y<5 || p.x>grid(model.width)-5 || p.y>grid(model.height)-5)) return null;
      tracks.set(net,{layer,points:pts});
    }
  }
  return {tracks,points};
}
