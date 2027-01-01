import {bounds, clipLine, pads, pinMap, snap} from './board.mjs';

const grid=x=>Math.round(x*10);

export function terminalRegion(model,group,tracks,side,padding=4) {
  const pins=pinMap(model);
  const terminals=[];
  for (const name of group.nets) {
    const rail=tracks.get(name);
    const anchor=side ? rail.points.at(-1) : rail.points[0];
    for (const p of side ? pins[name].slice(1) : pins[name].slice(0,1)) {
      terminals.push({name,p,x:anchor.x/10,y:anchor.y/10,z:rail.layer});
    }
  }
  const lo=(a,b)=>Math.max(0,snap(Math.min(...terminals.map(t=>Math.min(t[a],t.p[a])))-padding));
  const hi=(a,b)=>Math.min(b,snap(Math.max(...terminals.map(t=>Math.max(t[a],t.p[a])))+padding));
  return {left:lo('x'),top:lo('y'),right:hi('x',model.width),bottom:hi('y',model.height),terminals};
}

export function terminalSpec(model,group,tracks,region,{cap=2,budget}={}) {
  const {left,top,right,bottom,terminals}=region;
  const ids=new Map(terminals.map((t,i)=>[t.name,i+1]));
  const x=v=>snap(v-left),y=v=>snap(v-top);
  const lines=[['board',grid(right-left)+1,grid(bottom-top)+1,5,2],
    ['via_caps',cap,cap],['open_r2',model.action.open_r2]];
  const window=[left-1,top-1,right+1,bottom+1];
  const fixed=(z,id,a,b,u,v,r)=>{
    const line=clipLine(a,b,u,v,window);
    if (!line) return;
    lines.push(['fixed',z,id,...line.map((n,i)=>Math.round((n-(i%2 ? top : left))*1e6)/1e6),r]);
  };
  for (const c of model.chips) {
    const [l,t,r,b]=bounds(c);
    if (r<left-1 || l>right+1 || b<top-1 || t>bottom+1) continue;
    lines.push(['neck',grid(x(l)),grid(y(t)),grid(x(r)),grid(y(b))]);
    for (const p of pads(c)) fixed(0,ids.get(p.net) ?? -1,p.x,p.y,p.x,p.y,p.diameter/2);
  }
  for (const [key,route] of Object.entries(model.routes)) {
    if ((group.members ?? [group.key]).includes(key)) continue;
    for (const {points} of route.paths) {
      for (let i=1;i<points.length;i++) {
        const [a,b,z]=points[i-1],[u,v,h]=points[i];
        fixed(z===h ? z : -1,-1,a,b,u,v,z===h ? .07 : .2);
      }
    }
  }
  for (const [name,rail] of tracks) {
    for (let j=1;j<rail.points.length;j++) {
      const a=rail.points[j-1],b=rail.points[j];
      fixed(rail.layer,ids.get(name),a.x/10,a.y/10,b.x/10,b.y/10,.04);
    }
  }
  for (const t of terminals) {
    const {name,p}=t;
    lines.push(['net',ids.get(name),name,0,1,2,grid(x(p.x)),grid(y(p.y)),0,grid(x(t.x)),grid(y(t.y)),t.z]);
    if (budget) lines.push(['escape_vias',ids.get(name),budget[name]]);
  }
  return lines.map(row=>row.join(' ')).join('\n')+'\n';
}
