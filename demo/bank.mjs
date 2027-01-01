import { conflict } from './clearance.mjs';
import { stats } from './lengths.mjs';

const round=n=>Math.round(n*1000)/1000;
const same=(p,q)=>p[0]===q[0] && p[1]===q[1] && p[2]===q[2];
const cornerGain=8-4*Math.SQRT2;

// Common straight runs are tuning candidates. Work in (s, t) coordinates,
// with s along the run. Every lane returns to its original centerline.
function channels(paths,layer) {
  const segments=[];
  for (const path of paths) {
    for (let i=1;i<path.points.length;i++) {
      const a=path.points[i-1],b=path.points[i];
      if (a[2]!==layer || b[2]!==layer || (a[0]!==b[0] && a[1]!==b[1])) continue;
      const axis=a[0]===b[0] ? 1 : 0;
      const low=Math.min(a[axis],b[axis]), high=Math.max(a[axis],b[axis]);
      if (high-low<6) continue;
      segments.push({path,a,b,i,lo:low,hi:high,axis,t:a[1-axis],layer});
    }
  }
  const groups=[];
  for (const s of segments) {
    const candidates=segments.filter(p=>p.axis===s.axis && p.t>=s.t &&
      Math.min(s.hi,p.hi)-Math.max(s.lo,p.lo)>=5).sort((a,b)=>a.t-b.t);
    const members=[];
    let lo=s.lo,hi=s.hi;
    for (const p of candidates) {
      if (members.length && p.t-members.at(-1).t>.65) break;
      if (members.some(q=>q.path.net===p.path.net)) break;
      lo=Math.max(lo,p.lo);
      hi=Math.min(hi,p.hi);
      if (hi-lo<5) break;
      members.push(p);
    }
    if (members.length>=3) {
      const count=members.length;
      lo=Math.max(...members.map(m=>m.lo))+.35;
      hi=Math.min(...members.map(m=>m.hi))-.35;
      groups.push({lo,hi,members,value:count*count*(hi-lo)});
    }
  }
  return groups.sort((a,b)=>b.value-a.value);
}

function zone(run,pitch,bias,need) {
  const {members,lo,hi}=run;
  const span=members.at(-1).t-members[0].t;
  const pitches=members.map(r=>need ? Math.min(pitch,.23+.06+need[r.path.net]*.034) : pitch);
  const extra=pitches.slice(0,-1).reduce((s,t)=>s+t,0)-span;
  let offset=members[0].t-bias*extra;
  const rows=members.map((s,i)=>{
    const y=offset;
    offset+=pitches[i];
    const d=y-s.t;
    const lag=.1*(d<0 ? i : members.length-1-i);
    return {...s,d,y,pitch:pitches[i],start:lo+lag,finish:hi-lag};
  });
  const room=Math.max(...rows.map(r=>r.start-lo+Math.abs(r.d)))+.3;
  if (hi-lo<2*room+1) return null;
  return {pitch,rows,lo:lo+room,hi:hi-room};
}

function insertWave(bank,row,deficit) {
  const {axis,layer,t,d,y,start,finish,a,b}=row;
  const point=(x,h)=>axis ? [round(h),round(x),layer] : [round(x),round(h),layer];
  const out=[point(start,t),point(start+Math.abs(d),y)];
  // A tooth with four 45 degree chamfers adds 2H - (8-4sqrt(2))b.
  const bevel=.065, period=.68, height=row.pitch-.201;
  const maximum=2*height-cornerGain*bevel;
  const count=Math.min(128,Math.floor((bank.hi-bank.lo)/period),Math.ceil(deficit/maximum));
  if (count>0 && deficit>=.1 && height>=2*bevel) {
    const h=Math.max(2*bevel,Math.min(height,(deficit/count+cornerGain*bevel)/2));
    const lead=bank.lo+(bank.hi-bank.lo-count*period)/2;
    for (let i=0;i<count;i++) {
      const x=lead+i*period;
      out.push(point(x,y),point(x+bevel,y+bevel),point(x+bevel,y+h-bevel),
        point(x+2*bevel,y+h),point(x+.46-2*bevel,y+h),point(x+.46-bevel,y+h-bevel),
        point(x+.46-bevel,y+bevel),point(x+.46,y));
    }
  }
  out.push(point(finish-Math.abs(d),y),point(finish,t));
  const points=out.filter((p,i)=>!i || !same(p,out[i-1]));
  return a[axis]>b[axis] ? points.reverse() : points;
}

// A restored empty span can contain both legs of a loop, possibly on
// different layers. Fan them out together, then tune each net only once.
// The tuning window and tooth count are independent of the span length.
export function tuneSpan(model,group,input,accept) {
  const lanes=model.groups.filter(g=>(group.members ?? [group.key]).includes(g.key) && g.kind==='byte');
  if (!lanes.length || lanes.some(g=>g.differential)) return input;
  const segments=[];
  for (const [index,path] of input.entries()) {
    for (let i=1;i<path.points.length;i++) {
      const a=path.points[i-1],b=path.points[i];
      if (a[2]!==b[2] || (a[0]!==b[0] && a[1]!==b[1])) continue;
      const axis=a[0]===b[0]?1:0;
      const lo=Math.min(a[axis],b[axis]),hi=Math.max(a[axis],b[axis]);
      if (hi-lo>=40) segments.push({path,index,i,a,b,lo,hi,axis,layer:a[2],t:a[1-axis]});
    }
  }
  if (!segments.length) return input;
  const longest=segments.reduce((a,b)=>a.hi-a.lo>b.hi-b.lo?a:b);
  const middle=(longest.lo+longest.hi)/2;
  const span=segments.filter(s=>s.axis===longest.axis && s.lo<=middle-20 && s.hi>=middle+20);
  const available=new Set(span.map(s=>s.path.net));
  if (!lanes.every(g=>g.nets.every(n=>available.has(n)))) return input;
  const half=Math.min(50,...span.map(s=>Math.min(middle-s.lo,s.hi-middle)-1));
  const {lengths}=stats(input);
  for (const pitch of [.48,.62,.82]) {
    const rows=[];
    for (const layer of [0,1]) {
      const sorted=span.filter(s=>s.layer===layer).sort((a,b)=>a.t-b.t);
      let extra=0;
      const offsets=sorted.map((s,i)=>{
        if (i) extra+=Math.max(0,pitch-(s.t-sorted[i-1].t));
        return extra;
      });
      for (const [i,s] of sorted.entries()) {
        const d=offsets[i]-extra/2;
        const lag=.12*(d<0 ? i : sorted.length-1-i);
        rows.push({...s,d,y:s.t+d,pitch,start:middle-half+lag,finish:middle+half-lag});
      }
    }
    const room=Math.max(...rows.map(r=>r.start+Math.abs(r.d)-middle+half))+.5;
    if (room>=half) continue;
    const bank={lo:middle-half+room,hi:middle+half-room};
    const stretched={...lengths},needs={};
    for (const row of rows) stretched[row.path.net]+=Math.abs(row.d)*(2*Math.SQRT2-2);
    for (const g of lanes) {
      const target=Math.max(...g.nets.map(n=>stretched[n]));
      for (const n of g.nets) needs[n]=target-stretched[n];
    }
    const paths=structuredClone(input);
    for (const row of rows.sort((a,b)=>b.i-a.i)) {
      const net=row.path.net;
      paths[row.index].points.splice(row.i,0,...insertWave(bank,row,needs[net]??0));
      needs[net]=0;
    }
    if (!conflict(model,group,paths) && accept(paths)) return paths;
  }
  return input;
}

export function tuneBank(model,group,input,debug=()=>{}) {
  const {lengths}=stats(input);
  const choices=[0,1].map(z=>channels(input,z).slice(0,6));
  if (!choices.some(c=>c.length)) return input;
  const lanes=model.groups.filter(g=>(group.members ?? [group.key]).includes(g.key) && g.kind==='byte');
  const reference={};
  for (const lane of lanes) {
    const target=Math.max(...lane.nets.map(n=>lengths[n]-(n.includes('DQS') ? 0 : 1.5)));
    for (const n of lane.nets) reference[n]=Math.max(0,target-lengths[n]-(n.includes('DQS') ? 0 : 1.5));
  }
  for (const pitch of [.78,.65,.55,.47,.41,.39,.37]) {
    for (const bias of [.5,.68,.8,.9,.97,.3,.1]) {
      const paths=structuredClone(input);
      const banks=choices.map(arr=>arr.length ? zone(arr[0],pitch,bias,pitch<.78?reference:null) : null).filter(Boolean);
      if (!banks.length) continue;
      const stretched={...lengths};
      for (const bank of banks) for (const row of bank.rows)
        stretched[row.path.net]+=Math.abs(row.d)*(2*Math.SQRT2-2);
      const needs={};
      for (const lane of lanes) {
        const target=Math.max(...lane.nets.map(n=>stretched[n]-(n.includes('DQS') ? 0 : 1.1)));
        for (const n of lane.nets) needs[n]=Math.max(0,target-stretched[n]-(n.includes('DQS') ? 0 : 1.1));
      }
      for (const bank of banks) for (const row of bank.rows) {
        const path=paths[input.indexOf(row.path)];
        path.points.splice(row.i,0,...insertWave(bank,row,needs[row.path.net]));
      }
      const error=conflict(model,group,paths);
      debug({pitch,bias,error,rows:banks.map(b=>b.rows.length)});
      if (!error) return paths;
    }
  }
  return input;
}
