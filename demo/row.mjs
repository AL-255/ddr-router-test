// Short repeated memory buses have two different congestion problems.
// Search one interval for the receiver fanout, then negotiate the feeders
// and point-to-point nets together with those tracks as fixed obstacles.
import { bundleGroup, guidePoints, pinMap, snap } from './board.mjs';
import { conflict } from './clearance.mjs';
import { corners, offsetRail, selfCross } from './differential.mjs';
import { receiverPaths } from './lengths.mjs';
import { lengthen } from './tune.mjs';

const grid=x=>Math.round(x*10);
const round=x=>Math.round(x*1e6)/1e6;

// Work in a right-handed frame with the controller below the row. Rotating
// the board or changing the package reference names preserves the problem.
function rowFrame(model,refs,driver) {
  const chips=refs.map(ref=>model.chips.find(c=>c.ref===ref));
  if (chips.length<4 || chips.length%2 || chips.some(c=>!c)) return null;
  const center=axis=>snap(chips.reduce((sum,c)=>sum+c[axis],0)/chips.length);
  const cx=center('x'),cy=center('y');
  const vertical=chips.every(c=>c.x===cx);
  if (!vertical && !chips.every(c=>c.y===cy)) return null;
  const a=vertical ? 0 : Math.sign(driver.y-cy);
  const b=vertical ? -Math.sign(driver.x-cx) : 0;
  const local=({x,y})=>[snap(a*(x-cx)+b*(y-cy)),snap(a*(y-cy)-b*(x-cx))];
  const world=([x,y,z])=>[round(cx+a*x-b*y),round(cy+a*y+b*x),z];
  const centers=chips.map(c=>grid(local(c)[0])).sort((u,v)=>u-v);
  const period=centers[1]-centers[0];
  if (period<20 || period>512 || centers.some((x,i)=>x!==centers[0]+i*period)) return null;
  return {local,world,centers,period};
}

async function replicate(bus,clock,pins,frame,factory) {
  const {local,centers,period}=frame;
  const nets=bus.concat(clock.slice().reverse());
  if (nets.length>64) return null;
  const pads=[];
  for (const net of nets) {
    const row=pins[net].slice(1).map(local).sort((a,b)=>a[0]-b[0]);
    if (row.length!==centers.length) return null;
    const x=grid(row[0][0])-centers[0],y=grid(row[0][1]);
    if (row.some(([u,v],i)=>grid(u)!==centers[i]+x || grid(v)!==y)) return null;
    pads.push([x,y]);
  }
  const half=(pads.at(-1)[1]-pads.at(-2)[1])/2;
  if (!Number.isInteger(half) || half<4 || half>8 ||
      pads.some(([x,y])=>Math.abs(x)+half>period/2 || Math.abs(y)>512)) return null;
  const header=[nets.length,period,half,4,-half,Math.min(40,Math.floor(period/4)),125];
  const wasm=await factory();
  wasm.FS.writeFile('row.txt',[header,...pads].map(r=>r.join(' ')).join('\n'));
  if (wasm.callMain(['--row','row.txt','--out','tracks.txt'])) return null;
  const lines=wasm.FS.readFile('tracks.txt',{encoding:'utf8'}).trim().split('\n');
  const tracks=lines.map(row=>row.split(' ').map(Number));
  const phase=centers[0]+tracks.find(([i])=>nets[i]===clock[1])[1];
  const paths=[],rails=new Map();
  for (const [id,x,y,...samples] of tracks) {
    const [px,py]=pads[id],net=nets[id];
    const at=u=>samples[((u-phase)%period+period)%period];
    for (const cx of centers) {
      paths.push({net,points:[[(cx+px)/10,py/10,0],[(cx+x)/10,y/10,0],[(cx+x)/10,y/10,1]]});
    }
    const points=[];
    for (let u=centers[0]+x;u<=centers.at(-1)+x;u++) {
      const v=at(u);
      if (centers.includes(u-x) || v-at(u-1)!==at(u+1)-v) points.push([u/10,v/10,1]);
    }
    paths.push({net,points});
    rails.set(net,points);
  }
  return {paths,rails};
}

function junction(rail,x,radius=0) {
  const i=rail.findIndex(p=>p[0]>x+radius);
  if (i<=0 || rail[i-1][0]>=x-radius || rail[i-1][1]!==rail[i][1]) return null;
  return {i,y:rail[i][1]};
}

// Cross the row on the front, with enough room to spread the two parallel
// traces to 0.5 mm at the junction and to 0.6 mm at the return vias.
function attachClock({rails,paths},names,sources,stops,x) {
  const [p,n]=sources;
  const pitch=snap(p[1]-n[1]);
  if (p[0]!==n[0] || pitch<.8 || pitch>1.2) return null;
  const h=pitch/2,y=Math.max(...Array.from(rails.values(),line=>line[junction(line,x)?.i]?.[1] ?? -Infinity));
  const exit=snap(y+3.2);
  const a={c:[p[0]+h,n[1]],d:[1,0],flare:h+.2,vias:sources.map(([u,v])=>[u+h,v-h])};
  const b={c:[x,exit],d:[0,-1],flare:.6,run:[.45,.45],vias:[[x+.3,exit],[x-.3,exit]]};
  const error=path=>Math.abs(path[1][0]-stops[0][0]);
  const line=corners(a,b,stops).sort((p,q)=>error(p)-error(q))[0];
  if (!line) return null;
  const stems=[];
  for (const [i,net] of names.entries()) {
    const rail=rails.get(net),at=junction(rail,x,.45);
    if (!at) return null;
    const s=i?-1:1,shift=i?-.05:.15,fy=round(at.y+shift);
    const via=(u,v,z=1)=>[round(x+u),round(v),z];
    const front=(u,v)=>via(u,v,0);
    const spread=.25+Math.abs(shift);
    rail.splice(at.i,0,via(-spread,at.y),via(-.25,fy),via(0,fy),via(.25,fy),via(spread,at.y));
    const escape=i ? [front(-.5,fy+.5),front(-.5,fy+.95),front(-.15,fy+1.3)]
                   : [front(0,fy+.15),front(.15,fy+.3)];
    const stem={net,points:[via(0,fy),front(0,fy),...escape,front(.15*s,exit-.6),
      front(.3*s,exit-.45),front(.3*s,exit),via(.3*s,exit)]};
    stems.push(stem);
    paths.push(stem,{net,points:[[...sources[i],0],[...a.vias[i],0],...offsetRail(line,a,b,i,1)]});
  }
  return stems;
}

export async function rowTree(model,groups,factory) {
  const clock=groups.find(g=>g.kind==='clock');
  const commands=groups.filter(g=>g.kind==='bus');
  if (!clock || clock.refs.length<4 || !clock.path.length || !commands.length ||
      model.limits.max_acc_vias<4 || groups.some(g=>g.kind==='byte' && g.differential)) return null;
  const names=['_P','_N'].map(s=>clock.nets.find(n=>n.endsWith(s)));
  const pins=pinMap(model);
  if (names.some(n=>!pins[n])) return null;
  const frame=rowFrame(model,clock.refs,pins[names[0]][0]);
  if (!frame) return null;
  const {local,world}=frame;
  const sources=names.map(n=>local(pins[n][0]));
  const stops=guidePoints(clock,pins).path.map(local);
  const x=stops.at(-1)[0];
  const bus=commands.flatMap(g=>g.nets);
  const tree=await replicate(bus,names,pins,frame,factory);
  if (!tree) return null;

  // Rank the controller escapes along the row, giving a slight preference
  // to nearer balls. Reserve a 1.6 mm opening around the clock transition.
  const score=net=>{
    const [u,v]=local(pins[net][0]);
    return u-.12*v;
  };
  const hubs=new Map();
  const guide=commands.flatMap(g=>g.path.slice(-1).map(local));
  const mid=guide.reduce((sum,p)=>sum+p[0],0)/(guide.length || 1);
  const start=snap(mid-(bus.length-1)*.2-.9);
  for (const [i,net] of bus.slice().sort((a,b)=>score(a)-score(b)).entries()) {
    let u=snap(start+i*.4);
    if (u>x-.85) u=snap(u+1.6);
    const rail=tree.rails.get(net),at=junction(rail,u);
    if (!at) return null;
    rail.splice(at.i,0,[u,at.y,1]);
    tree.paths.push({net,points:[[u,at.y,1],[u,at.y,0]]});
    const [hx,hy]=world([u,at.y,0]);
    hubs.set(net,{x:hx,y:hy});
  }
  const stems=attachClock(tree,names,sources,stops,x);
  if (!stems) return null;
  const {paths}=tree;
  for (const path of paths) path.points=path.points.map(world);
  const group=bundleGroup(groups);
  const [p,n]=names.map(net=>receiverPaths(paths,net,pins)[0].mm);
  if (!Number.isFinite(p+n)) return null;
  const i=p>n ? 1 : 0;
  if (Math.abs(p-n)>.04) lengthen(model,group,paths,names[i],Math.abs(p-n),.04,stems[i]);
  if (conflict(model,group,paths) || selfCross(paths.filter(p=>names.includes(p.net)),1e-6)) return null;
  return {fixed:paths,hubs,reserveVias:2};
}
